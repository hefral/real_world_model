#include "dofbot_rt/mlp_policy.hpp"

#include <cmath>
#include <cstring>
#include <fstream>

namespace dofbot_rt {

namespace {
constexpr char kMagic[8] = {'D', 'F', 'B', 'P', 'O', 'L', '0', '1'};
}  // namespace

bool MlpPolicy::load(const std::string& bin_path, std::string* err_msg) {
  loaded_ = false;
  std::ifstream fin(bin_path, std::ios::binary);
  if (!fin.is_open()) {
    if (err_msg) *err_msg = "Failed to open policy binary: " + bin_path;
    return false;
  }

  char magic[8];
  fin.read(magic, 8);
  if (!fin || std::memcmp(magic, kMagic, 8) != 0) {
    if (err_msg) *err_msg = "Invalid policy binary magic header";
    return false;
  }

  uint32_t num_layers = 0;
  fin.read(reinterpret_cast<char*>(&obs_dim_), sizeof(uint32_t));
  fin.read(reinterpret_cast<char*>(&act_dim_), sizeof(uint32_t));
  fin.read(reinterpret_cast<char*>(&num_layers), sizeof(uint32_t));
  if (!fin || obs_dim_ != static_cast<uint32_t>(kObsDim) ||
      act_dim_ != static_cast<uint32_t>(kActDim) || num_layers == 0 || num_layers > 16) {
    if (err_msg) *err_msg = "Unexpected policy dimensions or layer count";
    return false;
  }

  obs_mean_.resize(obs_dim_);
  std::vector<float> obs_std(obs_dim_);
  fin.read(reinterpret_cast<char*>(obs_mean_.data()), obs_dim_ * sizeof(float));
  fin.read(reinterpret_cast<char*>(obs_std.data()), obs_dim_ * sizeof(float));
  if (!fin) {
    if (err_msg) *err_msg = "Failed reading EmpiricalNormalization parameters";
    return false;
  }
  obs_inv_std_.resize(obs_dim_);
  for (uint32_t i = 0; i < obs_dim_; ++i) {
    obs_inv_std_[i] = 1.0f / obs_std[i];
  }

  layers_.clear();
  layers_.resize(num_layers);
  uint32_t max_dim = obs_dim_;

  for (uint32_t l = 0; l < num_layers; ++l) {
    MlpLayer& layer = layers_[l];
    uint32_t act_raw = 0;
    fin.read(reinterpret_cast<char*>(&layer.in_dim), sizeof(uint32_t));
    fin.read(reinterpret_cast<char*>(&layer.out_dim), sizeof(uint32_t));
    fin.read(reinterpret_cast<char*>(&act_raw), sizeof(uint32_t));
    fin.read(reinterpret_cast<char*>(&layer.alpha), sizeof(float));
    if (!fin || layer.in_dim == 0 || layer.out_dim == 0) {
      if (err_msg) *err_msg = "Corrupted layer header";
      return false;
    }
    layer.act = static_cast<ActivationType>(act_raw);
    layer.weight.resize(static_cast<size_t>(layer.out_dim) * layer.in_dim);
    layer.bias.resize(layer.out_dim);
    fin.read(reinterpret_cast<char*>(layer.weight.data()), layer.weight.size() * sizeof(float));
    fin.read(reinterpret_cast<char*>(layer.bias.data()), layer.bias.size() * sizeof(float));
    if (!fin) {
      if (err_msg) *err_msg = "Truncated layer weights";
      return false;
    }
    if (layer.out_dim > max_dim) max_dim = layer.out_dim;
  }

  // Preallocate ping-pong scratch buffers for zero heap allocation during realtime loop
  buf_a_.assign(max_dim, 0.0f);
  buf_b_.assign(max_dim, 0.0f);

  loaded_ = true;
  return true;
}

void MlpPolicy::infer(const ObsVec& obs, Vec6f& out_action) const {
  // 1. EmpiricalNormalization: (obs - mean) / std
  for (uint32_t i = 0; i < obs_dim_; ++i) {
    buf_a_[i] = (obs[i] - obs_mean_[i]) * obs_inv_std_[i];
  }

  const float* cur_in = buf_a_.data();
  float* cur_out = buf_b_.data();

  // 2. Sequential Dense + Activation layers
  for (size_t l = 0; l < layers_.size(); ++l) {
    const MlpLayer& layer = layers_[l];
    const uint32_t in_d = layer.in_dim;
    const uint32_t out_d = layer.out_dim;
    const float* W = layer.weight.data();
    const float* b = layer.bias.data();

    for (uint32_t r = 0; r < out_d; ++r) {
      const float* row = W + static_cast<size_t>(r) * in_d;
      float acc = b[r];
      // Unrolled accumulation helps GCC 7.5 auto-vectorize on ARMv8 NEON & x86 AVX
      uint32_t c = 0;
      for (; c + 3 < in_d; c += 4) {
        acc += row[c] * cur_in[c] +
               row[c + 1] * cur_in[c + 1] +
               row[c + 2] * cur_in[c + 2] +
               row[c + 3] * cur_in[c + 3];
      }
      for (; c < in_d; ++c) {
        acc += row[c] * cur_in[c];
      }

      if (layer.act == ActivationType::kElu) {
        if (acc <= 0.0f) {
          acc = layer.alpha * (std::exp(acc) - 1.0f);
        }
      } else if (layer.act == ActivationType::kRelu) {
        if (acc < 0.0f) acc = 0.0f;
      } else if (layer.act == ActivationType::kTanh) {
        acc = std::tanh(acc);
      }
      cur_out[r] = acc;
    }

    // Swap buffers
    if (cur_in == buf_a_.data()) {
      cur_in = buf_b_.data();
      cur_out = buf_a_.data();
    } else {
      cur_in = buf_a_.data();
      cur_out = buf_b_.data();
    }
  }

  for (int i = 0; i < kActDim; ++i) {
    out_action[i] = cur_in[i];
  }
}

}  // namespace dofbot_rt
