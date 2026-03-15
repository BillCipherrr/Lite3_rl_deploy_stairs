/**
 * @file lite3_test_policy_runner_onnx.hpp
 * @brief PIE combined-model ONNX deployment: pie_policy_combined.onnx
 * @author Bo (Percy) Peng
 * @version 3.0
 * @date 2026-03-13
 *
 * @copyright Copyright (c) 2025  DeepRobotics
 *
 * Architecture (each inference step at 50Hz):
 *   1. Assemble current_obs (45 dims)
 *   2. Shift proprio_history buffer, insert current_obs
 *   3. Run pie_policy_combined ONNX (single inference):
 *        Input:  policy_obs(1,45), proprio_history(1,10,45),
 *                depth_history(1,2,1,64,64), gru_hidden(1,128)
 *        Output: actions(1,12), gru_hidden_out(1,128)
 *   4. Update gru_hidden for next step
 */



#pragma once


#include "policy_runner_base.hpp"
#include <onnxruntime_cxx_api.h>

#include <Eigen/Dense>
#include <string>
#include <vector>
#include <array>
#include <iostream>
#include <chrono>
#include <cassert>
#include <cstring>
#include <algorithm>
#include <numeric>

#include "parameters/control_parameters.h"

using namespace types;

class Lite3TestPolicyRunnerONNX : public PolicyRunnerBase {
private:
    // ===== ONNX 環境 =====
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    Ort::MemoryInfo memory_info_;

    // ===== Combined Model ONNX Session =====
    std::string combined_model_path_;
    Ort::Session combined_session_;
    std::vector<const char*> combined_input_names_;
    std::vector<const char*> combined_output_names_;

    // ===== PIE Proprio History Buffer (Shift Register) =====
    // 一維連續記憶體: PIE_PROPRIO_HIST_LEN × OBS_DIM = 10 × 45 = 450 floats
    std::vector<float> proprio_history_buffer_;

    // ===== PIE GRU Hidden State =====
    // 持久化: 每步推論後更新，初始為零
    std::vector<float> gru_hidden_;

    // ===== PIE Depth History Buffer =====
    // layout: [frame_0(1x64x64), frame_1(1x64x64)], frame_0 最舊, frame_1 最新
    std::vector<float> depth_history_buffer_;
    std::vector<float> depth_frame_zero_;

    // ===== Pre-allocated ONNX input shapes =====
    const std::array<int64_t, 2> policy_obs_shape_{1, OBS_DIM};
    const std::array<int64_t, 3> proprio_hist_shape_{1, PIE_PROPRIO_HIST_LEN, OBS_DIM};
    const std::array<int64_t, 5> depth_shape_{1, PIE_DEPTH_H2, PIE_DEPTH_C, PIE_DEPTH_H, PIE_DEPTH_W};
    const std::array<int64_t, 2> gru_hidden_shape_{1, PIE_GRU_HIDDEN_DIM};

    // ===== Observation / Action =====
    const int obs_dim_ = OBS_DIM;
    const int act_dim_ = ACTION_DIM;

    VecXf current_obs_;
    VecXf joint_pos_rl = VecXf(act_dim_);
    VecXf joint_vel_rl = VecXf(act_dim_);

    VecXf last_action, tmp_action, action;
    VecXf projected_gravity;

    VecXf dof_pos_default_robot, dof_pos_default_policy;
    VecXf kp_, kd_;
    Vec3f max_cmd_vel_, gravity_direction = Vec3f(0., 0., -1.);

    std::vector<int> robot2policy_idx, policy2robot_idx;

    float omega_scale_ = 0.25;
    float dof_vel_scale_ = 0.05;

    std::vector<std::string> robot_order = {
        "FL_HipX_joint", "FL_HipY_joint", "FL_Knee_joint",
        "FR_HipX_joint", "FR_HipY_joint", "FR_Knee_joint",
        "HL_HipX_joint", "HL_HipY_joint", "HL_Knee_joint",
        "HR_HipX_joint", "HR_HipY_joint", "HR_Knee_joint"};

    std::vector<std::string> policy_order = {
        "FL_HipX_joint", "FL_HipY_joint", "FL_Knee_joint",
        "FR_HipX_joint", "FR_HipY_joint", "FR_Knee_joint",
        "HL_HipX_joint", "HL_HipY_joint", "HL_Knee_joint",
        "HR_HipX_joint", "HR_HipY_joint", "HR_Knee_joint"};

    std::vector<float> action_scale_robot = {0.125, 0.25, 0.25,
                                             0.125, 0.25, 0.25,
                                             0.125, 0.25, 0.25,
                                             0.125, 0.25, 0.25};

    RobotAction ra;

public:
    Lite3TestPolicyRunnerONNX(std::string policy_name) : PolicyRunnerBase(policy_name),
        env_(ORT_LOGGING_LEVEL_WARNING, "ONNXPolicy"),
        session_options_(),
        memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
        combined_session_(nullptr),
        // Pre-allocate all buffers (zero-initialized, no runtime allocation)
        proprio_history_buffer_(PIE_PROPRIO_HIST_LEN * OBS_DIM, 0.0f),
        gru_hidden_(PIE_GRU_HIDDEN_DIM, 0.0f),
        depth_history_buffer_(PIE_DEPTH_H2 * PIE_DEPTH_C * PIE_DEPTH_H * PIE_DEPTH_W, 0.0f),
        depth_frame_zero_(PIE_DEPTH_H * PIE_DEPTH_W, 0.0f)
        {

        // ===== 模型路徑 =====
        std::string base_path = GetAbsPath() + "/../policy/ppo/";
        combined_model_path_ = base_path + "pie_policy_combined.onnx";

        session_options_.SetIntraOpNumThreads(1);
        session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        // ===== 載入 Combined Model ONNX =====
        std::cout << "[ONNX INIT] Loading Combined Model: " << combined_model_path_ << std::endl;
        combined_session_ = Ort::Session(env_, combined_model_path_.c_str(), session_options_);
        std::cout << "[ONNX INIT] Combined Model loaded.\n";

        combined_input_names_  = {"policy_obs", "proprio_history", "depth_history", "gru_hidden"};
        combined_output_names_ = {"actions", "gru_hidden_out"};

        // ===== 初始化機器人參數 =====
        dof_pos_default_policy.setZero(12);
        dof_pos_default_policy <<  0.0000, -0.8000, 1.6000,
                   0.0000, -0.8000, 1.6000,
                   0.0000, -0.8000, 1.6000,
                   0.0000, -0.8000, 1.6000;

        dof_pos_default_robot.setZero(12);
        dof_pos_default_robot <<  0.0000, -0.8000, 1.6000,
                  0.0000, -0.8000, 1.6000,
                  0.0000, -0.8000, 1.6000,
                  0.0000, -0.8000, 1.6000;

        kp_ = 30.*VecXf::Ones(12);
        kd_ = 1. *VecXf::Ones(12);
        max_cmd_vel_ << 0.8, 0.8, 0.8;

        tmp_action = VecXf(act_dim_);
        ra.goal_joint_pos = VecXf::Zero(act_dim_);
        ra.goal_joint_vel = VecXf::Zero(act_dim_);
        ra.tau_ff = VecXf::Zero(act_dim_);
        ra.kp = kp_;
        ra.kd = kd_;

        robot2policy_idx = generate_permutation(robot_order, policy_order);
        policy2robot_idx = generate_permutation(policy_order, robot_order);
        for (int i = 0; i < act_dim_; ++i){
            std::cout << "robot2policy_idx[" << i << "]: " << robot2policy_idx[i] << std::endl;
            std::cout << "policy2robot_idx[" << i << "]: " << policy2robot_idx[i] << std::endl;
        }

        // ===== 靜態維度驗證 =====
        assert(proprio_history_buffer_.size() == static_cast<size_t>(PIE_PROPRIO_HIST_LEN * OBS_DIM));
        assert(gru_hidden_.size() == static_cast<size_t>(PIE_GRU_HIDDEN_DIM));
        std::cout << "[ONNX INIT] Proprio History: " << PIE_PROPRIO_HIST_LEN
                  << " steps × " << OBS_DIM << " dims = " << PIE_PROPRIO_HIST_LEN * OBS_DIM << std::endl;
        std::cout << "[ONNX INIT] GRU Hidden: " << PIE_GRU_HIDDEN_DIM << std::endl;

        // ===== 測試推論管線 =====
        std::vector<float> dummy_obs(OBS_DIM, 0.0f);
        for (int i = 0; i < 2; ++i) {
            std::vector<Ort::Value> inputs;
            inputs.emplace_back(Ort::Value::CreateTensor<float>(
                memory_info_, dummy_obs.data(), dummy_obs.size(),
                policy_obs_shape_.data(), policy_obs_shape_.size()));
            inputs.emplace_back(Ort::Value::CreateTensor<float>(
                memory_info_, proprio_history_buffer_.data(), proprio_history_buffer_.size(),
                proprio_hist_shape_.data(), proprio_hist_shape_.size()));
            inputs.emplace_back(Ort::Value::CreateTensor<float>(
                memory_info_, depth_history_buffer_.data(), depth_history_buffer_.size(),
                depth_shape_.data(), depth_shape_.size()));
            inputs.emplace_back(Ort::Value::CreateTensor<float>(
                memory_info_, gru_hidden_.data(), gru_hidden_.size(),
                gru_hidden_shape_.data(), gru_hidden_shape_.size()));

            auto outputs = combined_session_.Run(Ort::RunOptions{nullptr},
                combined_input_names_.data(), inputs.data(), inputs.size(),
                combined_output_names_.data(), combined_output_names_.size());
            std::cout << policy_name_ << " Combined Model test success (iter " << i << ")" << std::endl;
        }

        // 更新 decimation 為 10（達到 50Hz）
        decimation_ = 10;
    }

    ~Lite3TestPolicyRunnerONNX() {}

    std::vector<int> generate_permutation(
        const std::vector<std::string>& from,
        const std::vector<std::string>& to,
        int default_index = 0)
    {
        std::unordered_map<std::string, int> idx_map;
        for (int i = 0; i < (int)from.size(); ++i) {
            idx_map[from[i]] = i;
        }

        std::vector<int> perm;
        for (const auto& name : to) {
            auto it = idx_map.find(name);
            if (it != idx_map.end()) {
                perm.push_back(it->second);
            } else {
                perm.push_back(default_index);
            }
        }

        return perm;
    }

    void DisplayPolicyInfo() override {
        std::cout << "=== PIE Combined Model ONNX ===" << "\n";
        std::cout << "Policy: " << policy_name_ << "\n";
        std::cout << "Model:  " << combined_model_path_ << "\n";
        std::cout << "obs_dim: " << OBS_DIM << ", action_dim: " << ACTION_DIM << "\n";
        std::cout << "proprio_history: " << PIE_PROPRIO_HIST_LEN << " × " << OBS_DIM
                  << ", GRU: " << PIE_GRU_HIDDEN_DIM
                  << ", depth: " << PIE_DEPTH_H2 << "×" << PIE_DEPTH_C
                  << "×" << PIE_DEPTH_H << "×" << PIE_DEPTH_W << "\n";
    }

    void OnEnter() override {
        run_cnt_ = 0;
        current_obs_.setZero(obs_dim_);
        last_action.setZero(act_dim_);

        // 重置所有 PIE 狀態
        std::fill(proprio_history_buffer_.begin(), proprio_history_buffer_.end(), 0.0f);
        std::fill(gru_hidden_.begin(), gru_hidden_.end(), 0.0f);
        std::fill(depth_history_buffer_.begin(), depth_history_buffer_.end(), 0.0f);

        std::cout << "[ONNX ENTER] PIE combined model reset: " << policy_name_ << std::endl;
    }

    RobotAction GetRobotAction(const RobotBasicState& ro) override {
        // ============================================================
        // Step 1: 組裝當前單步觀測 (OBS_DIM = 45 dims)
        // ============================================================
        Vec3f base_omega = ro.base_omega * omega_scale_;
        Vec3f projected_gravity = ro.base_rot_mat.inverse() * gravity_direction;
        Vec3f cmd_vel = ro.cmd_vel_normlized.cwiseProduct(max_cmd_vel_);

        for (int i = 0; i < act_dim_; ++i) {
            joint_pos_rl(i) = ro.joint_pos(robot2policy_idx[i]);
            joint_vel_rl(i) = ro.joint_vel(robot2policy_idx[i]) * dof_vel_scale_;
        }
        joint_pos_rl -= dof_pos_default_policy;

        current_obs_.setZero(obs_dim_);
        current_obs_ << base_omega,
                        projected_gravity,
                        cmd_vel,
                        joint_pos_rl,
                        joint_vel_rl,
                        last_action;

        assert(current_obs_.size() == OBS_DIM);

#ifdef DEBUG_POLICY
        auto t_start = std::chrono::high_resolution_clock::now();
#endif

        // ============================================================
        // Step 2: Shift Register — 更新 proprio_history buffer
        //   layout: [step_0(45), step_1(45), ..., step_9(45)]
        //   step_0 最舊，step_9 最新
        // ============================================================
        std::memmove(proprio_history_buffer_.data(),
                     proprio_history_buffer_.data() + OBS_DIM,
                     static_cast<size_t>((PIE_PROPRIO_HIST_LEN - 1) * OBS_DIM) * sizeof(float));
        std::copy(current_obs_.data(), current_obs_.data() + OBS_DIM,
                  proprio_history_buffer_.data() + (PIE_PROPRIO_HIST_LEN - 1) * OBS_DIM);

        // ============================================================
        // Step 2.5: 更新 depth_history buffer
        //   單幀 depth: (1,64,64) flatten 為 4096
        // ============================================================
        constexpr int kDepthFrameElem = PIE_DEPTH_H * PIE_DEPTH_W;

        std::memmove(depth_history_buffer_.data(),
                     depth_history_buffer_.data() + kDepthFrameElem,
                     static_cast<size_t>((PIE_DEPTH_H2 - 1) * kDepthFrameElem) * sizeof(float));
        float* latest_depth_ptr = depth_history_buffer_.data() + (PIE_DEPTH_H2 - 1) * kDepthFrameElem;
        if (ro.depth_image.size() == kDepthFrameElem) {
            std::transform(ro.depth_image.data(), ro.depth_image.data() + kDepthFrameElem,
                           latest_depth_ptr,
                           [](float value) { return std::clamp(value, -1.0f, 1.0f); });
        } else {
            std::copy(depth_frame_zero_.data(), depth_frame_zero_.data() + kDepthFrameElem,
                      latest_depth_ptr);
        }

        // ============================================================
        // Step 3: Run pie_policy_combined ONNX (single inference)
        //   Inputs:  policy_obs(1,45), proprio_history(1,10,45),
        //            depth_history(1,2,1,64,64), gru_hidden(1,128)
        //   Outputs: actions(1,12), gru_hidden_out(1,128)
        // ============================================================
        std::vector<Ort::Value> inputs;
        inputs.reserve(4);
        inputs.emplace_back(Ort::Value::CreateTensor<float>(
            memory_info_, current_obs_.data(), OBS_DIM,
            policy_obs_shape_.data(), policy_obs_shape_.size()));
        inputs.emplace_back(Ort::Value::CreateTensor<float>(
            memory_info_, proprio_history_buffer_.data(), proprio_history_buffer_.size(),
            proprio_hist_shape_.data(), proprio_hist_shape_.size()));
        inputs.emplace_back(Ort::Value::CreateTensor<float>(
            memory_info_, depth_history_buffer_.data(), depth_history_buffer_.size(),
            depth_shape_.data(), depth_shape_.size()));
        inputs.emplace_back(Ort::Value::CreateTensor<float>(
            memory_info_, gru_hidden_.data(), gru_hidden_.size(),
            gru_hidden_shape_.data(), gru_hidden_shape_.size()));

        auto outputs = combined_session_.Run(Ort::RunOptions{nullptr},
            combined_input_names_.data(), inputs.data(), inputs.size(),
            combined_output_names_.data(), combined_output_names_.size());

        // ============================================================
        // Step 4: 更新 GRU Hidden State
        // ============================================================
        const float* gru_out_data = outputs[1].GetTensorData<float>();
        std::copy(gru_out_data, gru_out_data + PIE_GRU_HIDDEN_DIM, gru_hidden_.data());

#ifdef DEBUG_POLICY
        auto t_end = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        std::cout << "[DEBUG_POLICY] Combined inference: " << elapsed_ms << " ms" << std::endl;
        if (elapsed_ms > 2.0) {
            std::cerr << "[WARNING] Inference exceeded 2.0 ms deadline!" << std::endl;
        }
#endif

        // ============================================================
        // Step 5: 提取動作輸出並轉換
        // ============================================================
        float* action_data = outputs[0].GetTensorMutableData<float>();
        Eigen::Map<Eigen::MatrixXf> act(action_data, act_dim_, 1);
        action = VecXf(act);
        last_action = action;

        for (int i = 0; i < act_dim_; ++i) {
            tmp_action(i) = action(policy2robot_idx[i]);
            tmp_action(i) *= action_scale_robot[i];
        }
        tmp_action += dof_pos_default_robot;

        // === 前幾步輸出調試資訊 ===
        if (run_cnt_ < 5) {
            const int depth_size = ro.depth_image.size();
            float depth_min = 0.0f, depth_max = 0.0f, depth_mean = 0.0f;
            float hist_latest_min = 0.0f, hist_latest_max = 0.0f, hist_latest_mean = 0.0f;

            if (depth_size == kDepthFrameElem) {
                const auto [depth_min_it, depth_max_it] = std::minmax_element(ro.depth_image.data(), ro.depth_image.data() + ro.depth_image.size());
                depth_min = *depth_min_it;
                depth_max = *depth_max_it;
                depth_mean = std::accumulate(ro.depth_image.data(), ro.depth_image.data() + ro.depth_image.size(), 0.0f)
                             / static_cast<float>(ro.depth_image.size());
            }

            const float* latest_depth_ptr_dbg = depth_history_buffer_.data() + (PIE_DEPTH_H2 - 1) * kDepthFrameElem;
            const auto [hist_min_it, hist_max_it] = std::minmax_element(latest_depth_ptr_dbg, latest_depth_ptr_dbg + kDepthFrameElem);
            hist_latest_min = *hist_min_it;
            hist_latest_max = *hist_max_it;
            hist_latest_mean = std::accumulate(latest_depth_ptr_dbg, latest_depth_ptr_dbg + kDepthFrameElem, 0.0f)
                               / static_cast<float>(kDepthFrameElem);

            std::cout << "\n========== [DEBUG] run_cnt_: " << run_cnt_ << " ==========" << std::endl;
            std::cout << "[OBS] base_omega (scaled): " << base_omega.transpose() << std::endl;
            std::cout << "[OBS] projected_gravity: " << projected_gravity.transpose() << std::endl;
            std::cout << "[OBS] cmd_vel: " << cmd_vel.transpose() << std::endl;
            std::cout << "[OBS] joint_pos_rl (first 6): " << joint_pos_rl.head(6).transpose() << std::endl;
            std::cout << "[OBS] joint_vel_rl (first 6): " << joint_vel_rl.head(6).transpose() << std::endl;
            std::cout << "[OBS] last_action (first 6): " << last_action.head(6).transpose() << std::endl;
            std::cout << "[DEPTH] ro.depth_image size: " << depth_size
                      << ", min/max/mean: " << depth_min << " / " << depth_max << " / " << depth_mean << std::endl;
            std::cout << "[DEPTH] latest depth_history frame min/max/mean: "
                      << hist_latest_min << " / " << hist_latest_max << " / " << hist_latest_mean << std::endl;
            std::cout << "[ACTION] raw output (first 6): " << action.head(6).transpose() << std::endl;
            std::cout << "[ACTION] goal_joint_pos (first 6): " << tmp_action.head(6).transpose() << std::endl;
        }

        ra.goal_joint_pos = tmp_action;
        ra.goal_joint_vel = VecXf::Zero(act_dim_);
        ra.tau_ff = VecXf::Zero(act_dim_);
        ra.kp = kp_;
        ra.kd = kd_;
        ++run_cnt_;

        return ra;
    }
};

