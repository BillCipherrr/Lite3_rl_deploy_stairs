# 歷史觀測 ONNX 部署開發指南

> **文件版本**：v1.0  
> **建立日期**：2025-02-05  
> **狀態**：開發指南

---

## 1. 概述

### 1.1 目標

將使用歷史觀測（900 維輸入）訓練的 ONNX 策略模型部署至 Lite3 機器人，替代原有的 45 維單幀觀測架構。

### 1.2 架構變更摘要

| 項目 | 原始架構 | 歷史觀測架構 |
|------|----------|--------------|
| 觀測維度 | 45 | 900 (45 × 20) |
| 歷史長度 | 0 | 20 時間步 |
| 時間窗口 | 0ms | 400ms (20ms × 20) |
| ONNX 輸入形狀 | `(1, 45)` | `(1, 900)` |
| Policy 頻率 | ~42Hz | 50Hz |
| decimation | 12 | 10 |

### 1.3 訓練端架構參考

```
+----------------------------------------------------------+
| Active Observation Terms in Group: 'policy' (shape: (900,)) |
+-----------+--------------------------------+-------------+
|   Index   | Name                           |    Shape    |
+-----------+--------------------------------+-------------+
|     0     | base_ang_vel                   |    (60,)    |
|     1     | projected_gravity              |    (60,)    |
|     2     | velocity_commands              |    (60,)    |
|     3     | joint_pos                      |    (240,)   |
|     4     | joint_vel                      |    (240,)   |
|     5     | actions                        |    (240,)   |
+-----------+--------------------------------+-------------+
```

每個觀測項目 = 單幀維度 × 20 歷史長度

---

## 2. 需要修改的檔案

| 檔案 | 修改內容 |
|------|----------|
| `run_policy/lite3_test_policy_runner_onnx.hpp` | 主要修改：新增歷史緩衝區管理、更新推理邏輯 |

---

## 3. 詳細修改說明

### 3.1 修改 `lite3_test_policy_runner_onnx.hpp`

#### 3.1.1 新增歷史觀測相關常數與成員變數

在類別的 `private` 區域新增：

```cpp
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
```

#### 3.1.2 更新維度常數

```cpp
// 根據是否使用歷史觀測決定輸入維度
const int obs_dim_ = 45;                                              // 單幀維度（保持不變）
const int input_dim_ = kUseHistoryObs ? kHistoryObsDim : obs_dim_;    // ONNX 輸入維度
```

#### 3.1.3 新增歷史緩衝區管理方法

```cpp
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
```

#### 3.1.4 修改建構函式

在建構函式中初始化歷史相關成員：

```cpp
// 初始化歷史緩衝區
if constexpr (kUseHistoryObs) {
    flattened_history_obs_.setZero(kHistoryObsDim);
    for (int i = 0; i < kHistoryLength; ++i) {
        obs_history_buffer_[i].setZero(obs_dim_);
    }
    std::cout << "[ONNX INIT] History observation enabled: " 
              << kHistoryLength << " steps, " << kHistoryObsDim << " dims" << std::endl;
}

// 更新 decimation 為 10（達到 50Hz）
decimation_ = 10;
```

同時更新模型測試部分：

```cpp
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
```

#### 3.1.5 修改 `OnEnter()` 方法

```cpp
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
```

#### 3.1.6 修改 `GetRobotAction()` 方法

```cpp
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
    inputs.emplace_back(std::move(input_tensor));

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
    
    ra.goal_joint_pos = tmp_action;
    ra.goal_joint_vel = VecXf::Zero(act_dim_);
    ra.tau_ff = VecXf::Zero(act_dim_);
    ra.kp = kp_;
    ra.kd = kd_;
    ++run_cnt_;

    return ra;
}
```

#### 3.1.7 更新 `DisplayPolicyInfo()` 方法

```cpp
void DisplayPolicyInfo() override {
    std::cout << "ONNX policy: " << policy_name_ << "\n";
    std::cout << "path: " << model_path_ << "\n";
    std::cout << "obs_dim: " << obs_dim_ << ", action_dim: " << act_dim_ << "\n";
    if constexpr (kUseHistoryObs) {
        std::cout << "history_length: " << kHistoryLength 
                  << ", input_dim: " << kHistoryObsDim << "\n";
    }
}
```

---

## 4. 歷史緩衝區工作原理

### 4.1 環形緩衝區結構

```
obs_history_buffer_[20]:
  索引:    0      1      2    ...    18     19
        [obs] [obs] [obs]  ...  [obs]  [obs]
          ↑
    history_write_idx_ (指向下一個寫入位置，也是最舊的觀測)
```

### 4.2 更新流程

1. **首次進入**（`history_initialized_ = false`）：
   - 使用 Repeat-First 策略：將當前觀測複製到所有 20 個位置
   - 設置 `history_write_idx_ = 0`

2. **後續更新**：
   - 將當前觀測寫入 `obs_history_buffer_[history_write_idx_]`
   - `history_write_idx_ = (history_write_idx_ + 1) % 20`

3. **展平時讀取順序**（按觀測項目分組）：
   - 對每個觀測項目（base_ang_vel, gravity, cmd, pos, vel, action）
   - 從 `history_write_idx_` 開始讀取（最舊）
   - 依序讀取該項目的 20 個時間步
   - 結果：`[項目1×20][項目2×20]...[項目6×20]`

### 4.3 展平結果結構（900維）

> **重要**：展平格式必須與訓練端一致（按觀測項目分組，而非按時間步分組）

```
flattened_history_obs_[900] = [
    // base_ang_vel: 索引 0-59 (3維 × 20步)
    ang_vel_t-19[3], ang_vel_t-18[3], ..., ang_vel_t[3],
    
    // projected_gravity: 索引 60-119 (3維 × 20步)
    gravity_t-19[3], gravity_t-18[3], ..., gravity_t[3],
    
    // velocity_commands: 索引 120-179 (3維 × 20步)
    cmd_t-19[3], cmd_t-18[3], ..., cmd_t[3],
    
    // joint_pos: 索引 180-419 (12維 × 20步)
    pos_t-19[12], pos_t-18[12], ..., pos_t[12],
    
    // joint_vel: 索引 420-659 (12維 × 20步)
    vel_t-19[12], vel_t-18[12], ..., vel_t[12],
    
    // actions: 索引 660-899 (12維 × 20步)
    action_t-19[12], action_t-18[12], ..., action_t[12]
]
```

---

## 5. 切換新舊架構

透過修改 `kUseHistoryObs` 常數來切換：

```cpp
// 使用歷史觀測（900維）
static constexpr bool kUseHistoryObs = true;

// 使用原始觀測（45維）
static constexpr bool kUseHistoryObs = false;
```

**注意**：切換後需要：
1. 重新編譯
2. 使用對應的 ONNX 模型（45維或900維）

---

## 6. 編譯與部署

### 6.1 編譯指令

```bash
cd /home/user1/Lite3_rl_deploy_stairs
mkdir -p build && cd build

# x86 平台（模擬測試）
cmake .. -DBUILD_PLATFORM=x86 -DBUILD_SIM=ON
make -j$(nproc)

# ARM 平台（實機部署）
cmake .. -DBUILD_PLATFORM=arm -DBUILD_SIM=OFF
make -j$(nproc)
```

### 6.2 部署 ONNX 模型

確保新的 `policy.onnx` 已放置於：
```
policy/ppo/policy.onnx
```

---

## 7. 驗證清單

| 檢查項目 | 驗證方法 | 預期結果 |
|----------|----------|----------|
| ONNX 輸入維度 | 啟動時查看日誌 | `input_dim: 900` |
| 歷史緩衝區初始化 | 首次進入時日誌 | `Buffer initialized with Repeat-First` |
| Policy 頻率 | 計算 `decimation_ = 10` | 50Hz |
| 推理延遲 | 查看 `policy_cost_time_` | < 20ms |

---

## 8. 時序對照

### 8.1 訓練端

| 參數 | 值 |
|------|-----|
| sim.dt | 5ms |
| decimation | 4 |
| Policy 週期 | 20ms (50Hz) |
| history_length | 20 |
| 時間窗口 | 400ms |

### 8.2 部署端

| 參數 | 值 |
|------|-----|
| 控制迴圈 | ~500Hz (2ms) |
| decimation | 10 |
| Policy 週期 | 20ms (50Hz) |
| history_length | 20 |
| 時間窗口 | 400ms |

---

## 9. 常見問題

### Q1: 機器人行為異常怎麼辦？

1. 確認 ONNX 模型輸入維度為 900
2. 確認觀測順序與訓練一致
3. 確認 scale 參數一致（`omega_scale_ = 0.25`, `dof_vel_scale_ = 0.05`）
4. 檢查 `decimation_` 是否為 10
5. **確認展平格式**：必須按觀測項目分組，而非按時間步分組

### Q2: 如何調試歷史緩衝區？

在 `GetRobotAction()` 中加入調試輸出：

```cpp
// === DEBUG: 前幾次輸出調試資訊 ===
if (run_cnt_ < 5) {
    std::cout << "\n========== [DEBUG] run_cnt_: " << run_cnt_ << " ==========" << std::endl;
    std::cout << "[OBS] base_omega (scaled): " << base_omega.transpose() << std::endl;
    std::cout << "[OBS] projected_gravity: " << projected_gravity.transpose() << std::endl;
    std::cout << "[OBS] cmd_vel: " << cmd_vel.transpose() << std::endl;
    std::cout << "[OBS] joint_pos_rl (first 6): " << joint_pos_rl.head(6).transpose() << std::endl;
    std::cout << "[OBS] joint_vel_rl (first 6): " << joint_vel_rl.head(6).transpose() << std::endl;
    std::cout << "[ACTION] raw action output (first 6): " << action.head(6).transpose() << std::endl;
    std::cout << "[ACTION] goal_joint_pos (first 6): " << tmp_action.head(6).transpose() << std::endl;
    std::cout << "[ACTION] action min/max: " << action.minCoeff() << " / " << action.maxCoeff() << std::endl;
    if constexpr (kUseHistoryObs) {
        std::cout << "[HISTORY] flattened_obs min/max: " 
                  << flattened_history_obs_.minCoeff() << " / " 
                  << flattened_history_obs_.maxCoeff() << std::endl;
    }
}
```

### Q3: 回退到原始架構

1. 設置 `kUseHistoryObs = false`
2. 替換 `policy.onnx` 為 45 維版本
3. 設置 `decimation_ = 12`
4. 重新編譯

### Q4: 馬達暴走問題排查

**常見原因**：
1. **展平格式錯誤**：最常見問題，確保按觀測項目分組而非按時間步分組
2. **Action 輸出異常**：正常範圍約 -1 到 1，若超過 ±3 表示輸入有問題
3. **ONNX 模型維度不匹配**：確認模型輸入維度為 900

**快速診斷**：
- 檢查 `[ACTION] action min/max` 是否在合理範圍（約 -1 到 1）
- 若 action 值過大或發散，通常是觀測展平格式錯誤

---

## 10. 參考資源

- [history_observation_design.md](history_observation_design.md) - 歷史觀測設計文件
- [lite3_test_policy_runner_onnx.hpp](../run_policy/lite3_test_policy_runner_onnx.hpp) - 策略執行器
- [ONNX Runtime C++ API](../third_party/onnxruntime/)

---

## 11. 修訂紀錄

| 日期 | 版本 | 修改內容 |
|------|------|----------|
| 2025-02-05 | v1.0 | 初版建立 |
| 2025-02-05 | v1.1 | 修正 `FlattenHistoryBuffer()` 展平邏輯：從按時間步分組改為按觀測項目分組，以匹配訓練端格式 |

