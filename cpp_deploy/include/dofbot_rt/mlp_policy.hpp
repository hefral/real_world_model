#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "dofbot_rt/constants.hpp"

namespace dofbot_rt {

enum class ActivationType : uint32_t {
  kNone = 0,
  kElu = 1,
  kRelu = 2,
  kTanh = 3,
};

struct MlpLayer {
  uint32_t in_dim = 0;
  uint32_t out_dim = 0;
  ActivationType act = ActivationType::kNone;
  float alpha = 1.0f;
  std::vector<float> weight;  // Row-major [out_dim, in_dim]
  std::vector<float> bias;    // [out_dim]
};

// Zero-allocation real-time C++17 MLP + EmpiricalNormalization inference engine.
// Loads binary weights exported by tools/export_policy_bin.py from policy.onnx.
class MlpPolicy {
 public:
  bool load(const std::string& bin_path, std::string* err_msg = nullptr);
  bool is_loaded() const { return loaded_; }

  uint32_t obs_dim() const { return obs_dim_; }
  uint32_t act_dim() const { return act_dim_; }

  // Zero-allocation forward pass: obs[96] -> raw_action[6]
  void infer(const ObsVec& obs, Vec6f& out_action) const;

 private:
  bool loaded_ = false;
  uint32_t obs_dim_ = 0;
  uint32_t act_dim_ = 0;
  std::vector<float> obs_mean_;
  std::vector<float> obs_inv_std_;  // Precomputed 1.0f / std for fast multiplication
  std::vector<MlpLayer> layers_;

  // Reusable scratch buffers (zero heap allocation during infer)
  mutable std::vector<float> buf_a_;
  mutable std::vector<float> buf_b_;
};

}  // namespace dofbot_rt
