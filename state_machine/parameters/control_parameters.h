/**
 * @file control_parameters.h
 * @brief basic control parameters
 * @author mazunwang
 * @version 1.0
 * @date 2024-05-29
 * 
 * @copyright Copyright (c) 2024  DeepRobotics
 * 
 */
#pragma once

#include "common_types.h"
#include "custom_types.h"

using namespace types;

// ===== PIE Combined Model 部署常數 =====
static constexpr int OBS_DIM               = 45;    ///< 單步觀測維度 (base_ang_vel:3 + gravity:3 + cmd:3 + joint_pos:12 + joint_vel:12 + actions:12)
static constexpr int ACTION_DIM            = 12;    ///< 動作空間維度 (12 個關節)
static constexpr int PIE_PROPRIO_HIST_LEN  = 10;    ///< proprio_history 歷史步數 (H1)
static constexpr int PIE_GRU_HIDDEN_DIM    = 128;   ///< GRU 隱藏狀態維度
static constexpr int PIE_DEPTH_H2          = 2;     ///< depth_history 幀數
static constexpr int PIE_DEPTH_C           = 1;     ///< 深度通道數
static constexpr int PIE_DEPTH_H           = 64;    ///< 深度影像高度
static constexpr int PIE_DEPTH_W           = 64;    ///< 深度影像寬度

class ControlParameters
{
private:
    void GenerateLite3Parameters();

public:
    ControlParameters(RobotType robot_type){
        if(robot_type==RobotType::Lite3) GenerateLite3Parameters();
        else{
            std::cerr << "Not Deafult Robot" << std::endl;
        }
    }
    ~ControlParameters(){}

    /**
     * @brief robot link length
     */
    float body_len_x_, body_len_y_;
    float hip_len_, thigh_len_, shank_len_;

    /**
     * @brief stand height configure
     */
    float pre_height_, stand_height_; 

    /**
     * @brief one leg joint PD gain
     */
    Vec3f swing_leg_kp_, swing_leg_kd_;

    /**
     * @brief joint position limitation
     */
    Vec3f fl_joint_lower_, fl_joint_upper_;

    /**
     * @brief joint velocity limitation
     */
    Vec3f joint_vel_limit_;

    /**
     * @brief joint torque limitation
     */
    Vec3f torque_limit_;
    
    /**
     * @brief stand up duration
     */
    float stand_duration_ = 1.5;

    /**
     * @brief policy path
     */
    std::string common_policy_path_;
    Vec3f common_policy_p_gain_, common_policy_d_gain_;

    // std::string speed_policy_path_;
    // Vec3f speed_policy_p_gain_, speed_policy_d_gain_;

    // std::string tumbler_policy_path_;
    // Vec3f tumbler_policy_p_gain_, tumbler_policy_d_gain_;
};
