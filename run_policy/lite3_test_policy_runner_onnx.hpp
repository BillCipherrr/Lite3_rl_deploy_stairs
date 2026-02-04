/**
 * @file lite3_test_policy_runner_onnx.hpp
 * @brief 
 * @author Bo (Percy) Peng
 * @version 1.0
 * @date 2025-08-10
 * 
 * @copyright Copyright (c) 2025  DeepRobotics
 * 
 */



#pragma once


#include "policy_runner_base.hpp"
#include <onnxruntime_cxx_api.h>

#include <Eigen/Dense>
#include <string>
#include <vector>
#include <array>
#include <iostream>

using namespace types;

class Lite3TestPolicyRunnerONNX : public PolicyRunnerBase {
private:
    std::string model_path_;

    Ort::Env env_;
    Ort::SessionOptions session_options_;
    Ort::Session session_;
    Ort::MemoryInfo memory_info_;

    
    std::vector<const char*> input_names_;
    std::vector<const char*> output_names_;

    // ===== 歷史觀測配置 =====
    static constexpr int kHistoryLength = 20;                    // 歷史長度
    static constexpr int kHistoryObsDim = 45 * kHistoryLength;   // 900 維
    static constexpr bool kUseHistoryObs = true;                 // 切換開關

    // 歷史觀測緩衝區（環形緩衝區）
    std::array<VecXf, kHistoryLength> obs_history_buffer_;
    int history_write_idx_ = 0;
    bool history_initialized_ = false;

    // 展平後的歷史觀測（用於 ONNX 輸入）
    VecXf flattened_history_obs_;

    // 根據是否使用歷史觀測決定輸入維度
    const int obs_dim_ = 45;                                              // 單幀維度（保持不變）
    const int input_dim_ = kUseHistoryObs ? kHistoryObsDim : obs_dim_;    // ONNX 輸入維度
    const int act_dim_ = 12;
    const int motor_num = 12;

    VecXf current_obs_;
    VecXf joint_pos_rl = VecXf(act_dim_);// in rl squenece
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
    
    // ===== 歷史緩衝區管理方法 =====
    
    /**
     * @brief 初始化歷史緩衝區（Repeat-First 策略）
     * @param current_obs 當前單幀觀測（45維）
     */
    void InitializeHistoryBuffer(const VecXf& current_obs) {
        for (int i = 0; i < kHistoryLength; ++i) {
            obs_history_buffer_[i] = current_obs;
        }
        history_write_idx_ = 0;
        history_initialized_ = true;
        std::cout << "[HISTORY] Buffer initialized with Repeat-First strategy" << std::endl;
    }

    /**
     * @brief 更新歷史緩衝區
     * @param current_obs 當前單幀觀測（45維）
     */
    void UpdateHistoryBuffer(const VecXf& current_obs) {
        if (!history_initialized_) {
            InitializeHistoryBuffer(current_obs);
        }
        
        // 寫入當前觀測到環形緩衝區
        obs_history_buffer_[history_write_idx_] = current_obs;
        history_write_idx_ = (history_write_idx_ + 1) % kHistoryLength;
    }

    /**
     * @brief 將環形緩衝區展平為連續陣列
     * 
     * 訓練端格式（按觀測項目分組）：
     *   [base_ang_vel × 20][gravity × 20][cmd × 20][joint_pos × 20][joint_vel × 20][actions × 20]
     *   = [60][60][60][240][240][240] = 900
     * 
     * 單幀觀測結構（45維）：
     *   [0-2]: base_ang_vel (3)
     *   [3-5]: projected_gravity (3)
     *   [6-8]: velocity_commands (3)
     *   [9-20]: joint_pos (12)
     *   [21-32]: joint_vel (12)
     *   [33-44]: actions (12)
     */
    void FlattenHistoryBuffer() {
        // 觀測項目在單幀中的起始索引和維度
        const int obs_starts[] = {0, 3, 6, 9, 21, 33};   // 各項目起始索引
        const int obs_dims[] = {3, 3, 3, 12, 12, 12};    // 各項目維度
        const int num_obs_terms = 6;
        
        int flat_idx = 0;
        
        // 按觀測項目分組展平
        for (int term = 0; term < num_obs_terms; ++term) {
            int start = obs_starts[term];
            int dim = obs_dims[term];
            
            // 對每個觀測項目，按時間順序（最舊到最新）展平
            int read_idx = history_write_idx_;  // 最舊的觀測位置
            for (int t = 0; t < kHistoryLength; ++t) {
                for (int d = 0; d < dim; ++d) {
                    flattened_history_obs_(flat_idx++) = obs_history_buffer_[read_idx](start + d);
                }
                read_idx = (read_idx + 1) % kHistoryLength;
            }
        }
    }

    /**
     * @brief 重置歷史緩衝區
     */
    void ResetHistoryBuffer() {
        history_initialized_ = false;
        history_write_idx_ = 0;
        flattened_history_obs_.setZero();
    }

public:
    Lite3TestPolicyRunnerONNX(std::string policy_name) : PolicyRunnerBase(policy_name),
        env_(ORT_LOGGING_LEVEL_WARNING, "ONNXPolicy"),
        session_options_(),
        memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
        session_(nullptr)
        {
        
        
        // .onnx model需要单独生成
        model_path_ = GetAbsPath() + "/../policy/ppo/policy.onnx";        
        
        // 调试信息
        std::cout << "[ONNX INIT] Loading model: " << model_path_ << std::endl;

        session_options_.SetIntraOpNumThreads(1);
        session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        session_ = Ort::Session(env_, model_path_.c_str(), session_options_);
        std::cout << "[ONNX INIT] Model loaded successfully.\n"; 
        

        input_names_ = {"obs"};
        output_names_ = {"actions"};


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

        // 初始化歷史緩衝區
        if constexpr (kUseHistoryObs) {
            flattened_history_obs_.setZero(kHistoryObsDim);
            for (int i = 0; i < kHistoryLength; ++i) {
                obs_history_buffer_[i].setZero(obs_dim_);
            }
            std::cout << "[ONNX INIT] History observation enabled: " 
                      << kHistoryLength << " steps, " << kHistoryObsDim << " dims" << std::endl;
        }

        // Test the model
        for (int i = 0; i < 2; ++i) {
            VecXf dummy_input = VecXf::Ones(input_dim_);  // 使用 input_dim_
            std::array<int64_t, 2> input_shape{1, input_dim_};

            Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
                memory_info_, dummy_input.data(), input_dim_, input_shape.data(), input_shape.size());

            auto reaction = session_.Run(Ort::RunOptions{nullptr},
                                               input_names_.data(), &input_tensor, 1,
                                               output_names_.data(), 1);
            std::cout << policy_name_ << " ONNX policy network test success" << std::endl;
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
        for (int i = 0; i < from.size(); ++i) {
            idx_map[from[i]] = i;
        }

        std::vector<int> perm;
        for (const auto& name : to) {
            auto it = idx_map.find(name);
            if (it != idx_map.end()) {
                perm.push_back(it->second);
            } else {
                perm.push_back(default_index);  // 如果找不到，就填默认值
            }
        }

        return perm;
    }

    void DisplayPolicyInfo() override {
        std::cout << "ONNX policy: " << policy_name_ << "\n";
        std::cout << "path: " << model_path_ << "\n";
        std::cout << "obs_dim: " << obs_dim_ << ", action_dim: " << act_dim_ << "\n";
        if constexpr (kUseHistoryObs) {
            std::cout << "history_length: " << kHistoryLength 
                      << ", input_dim: " << kHistoryObsDim << "\n";
        }
    }

    void OnEnter() override {
        run_cnt_ = 0;
        current_obs_.setZero(obs_dim_);
        last_action.setZero(act_dim_);  // 重置 last_action
        
        // 重置歷史緩衝區
        if constexpr (kUseHistoryObs) {
            ResetHistoryBuffer();
        }
        
        std::cout << "[ONNX ENTER] PolicyRunner entered: " << policy_name_ << std::endl;
    }

    RobotAction GetRobotAction(const RobotBasicState& ro) override {
        // === 組裝當前單幀觀測（45維）===
        Vec3f base_omega = ro.base_omega * omega_scale_;
        Vec3f projected_gravity = ro.base_rot_mat.inverse() * gravity_direction;
        Vec3f cmd_vel = ro.cmd_vel_normlized.cwiseProduct(max_cmd_vel_);

        for (int i = 0; i < act_dim_; ++i){
            joint_pos_rl(i) = ro.joint_pos(robot2policy_idx[i]);
            joint_vel_rl(i) = ro.joint_vel(robot2policy_idx[i]) * dof_vel_scale_;
        }
        joint_pos_rl -= dof_pos_default_policy;

        // === DEBUG: 保存用於觀測的 last_action（更新前）===
        VecXf prev_action = last_action;

        current_obs_.setZero(obs_dim_);
        current_obs_ << base_omega,
                        projected_gravity,
                        cmd_vel,
                        joint_pos_rl,
                        joint_vel_rl,
                        last_action;

        // === 準備 ONNX 輸入 ===
        VecXf* input_obs_ptr;
        int64_t input_size;
        
        if constexpr (kUseHistoryObs) {
            // 更新歷史緩衝區並展平
            UpdateHistoryBuffer(current_obs_);
            FlattenHistoryBuffer();
            input_obs_ptr = &flattened_history_obs_;
            input_size = kHistoryObsDim;
        } else {
            input_obs_ptr = &current_obs_;
            input_size = obs_dim_;
        }

        std::array<int64_t, 2> input_shape{1, input_size};

        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info_, 
            input_obs_ptr->data(), input_obs_ptr->size(), 
            input_shape.data(), input_shape.size());
        
        std::vector<Ort::Value> inputs;
        inputs.emplace_back(std::move(input_tensor));  // 避免拷贝构造

        auto output_tensors = session_.Run(Ort::RunOptions{nullptr},
                                           input_names_.data(), 
                                           inputs.data(), 1,
                                           output_names_.data(), 1);

        float* action_data = output_tensors[0].GetTensorMutableData<float>();
        Eigen::Map<Eigen::MatrixXf> act(action_data, act_dim_, 1);
        action = VecXf(act);
        last_action = action;
        
        // === 轉換動作到機器人順序 ===
        for (int i = 0; i < act_dim_; ++i){
            tmp_action(i) = action(policy2robot_idx[i]);
            tmp_action(i) *= action_scale_robot[i];
        }
        tmp_action += dof_pos_default_robot;

        // === DEBUG: 前幾次輸出調試資訊 ===
        if (run_cnt_ < 5) {
            std::cout << "\n========== [DEBUG] run_cnt_: " << run_cnt_ << " ==========" << std::endl;
            std::cout << "[OBS] base_omega (scaled): " << base_omega.transpose() << std::endl;
            std::cout << "[OBS] projected_gravity: " << projected_gravity.transpose() << std::endl;
            std::cout << "[OBS] cmd_vel: " << cmd_vel.transpose() << std::endl;
            std::cout << "[OBS] joint_pos_rl (first 6): " << joint_pos_rl.head(6).transpose() << std::endl;
            std::cout << "[OBS] joint_vel_rl (first 6): " << joint_vel_rl.head(6).transpose() << std::endl;
            std::cout << "[OBS] prev_action used in obs (first 6): " << prev_action.head(6).transpose() << std::endl;
            std::cout << "[ACTION] raw action output (first 6): " << action.head(6).transpose() << std::endl;
            std::cout << "[ACTION] goal_joint_pos (first 6): " << tmp_action.head(6).transpose() << std::endl;
            std::cout << "[ACTION] action min/max: " << action.minCoeff() << " / " << action.maxCoeff() << std::endl;
            if constexpr (kUseHistoryObs) {
                std::cout << "[HISTORY] flattened_obs min/max: " 
                          << flattened_history_obs_.minCoeff() << " / " 
                          << flattened_history_obs_.maxCoeff() << std::endl;
            }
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

