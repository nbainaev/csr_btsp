#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
constexpr int hidden = 128;
constexpr int width = 78;
constexpr int actions = 4;
constexpr int cues = 10;
constexpr int goal = 54;
constexpr int horizon = 100;

template <std::size_t n>
double dot(const double* weights, const std::array<double, n>& values) {
  double sum = 0.0;
  #pragma omp simd reduction(+:sum)
  for (std::size_t i = 0; i < n; ++i) {
    sum += weights[i] * values[i];
  }
  return sum;
}

template <std::size_t n>
double normalize(std::array<double, n>& logits, double maximum) {
  double sum = 0.0;
  for (double& value : logits) {
    value = std::exp(value - maximum);
    sum += value;
  }
  for (double& value : logits) {
    value /= sum;
  }
  return std::log(sum);
}

int sample(const std::array<double, actions>& probabilities, double uniform) {
  int action = 0;
  double cumulative = probabilities[0];
  while (action < actions - 1 && uniform >= cumulative) {
    ++action;
    cumulative += probabilities[action];
  }
  return action;
}
}  // namespace

// Weights remain fixed during acting. Cues contain the first arrival following
// the last move as well as the pre-action cues. States are pre-action hidden
// vectors and do not contain the latent grid cell.
extern "C" int prototype_episode(
    int cell, const std::uint8_t* layout, const std::uint8_t* destination,
    const double* uniforms, bool random_policy, const double* feature_table,
    const double* wx, const double* wh, const double* bh, const double* wy, const double* by,
    const double* actor_w1, const double* actor_b1, const double* actor_w2, const double* actor_b2,
    double* states, std::uint8_t* observations, std::uint8_t* decisions,
    double* rewards, std::uint8_t* collisions, double* totals, double* actor_probs,
    double* predicted_cues, double* actor_logits) {
  std::array<double, hidden> h{}, next{}, middle{};
  std::array<double, width> x{};
  std::array<double, actions> policy{};
  std::array<double, cues> prediction{};
  totals[0] = 0.0;
  totals[1] = 0.0;
  observations[0] = layout[cell];
  for (int step = 0; step < horizon; ++step) {
    std::copy(h.begin(), h.end(), states + step * hidden);
    if (random_policy) {
      policy.fill(1.0 / actions);
    } else {
      for (int i = 0; i < hidden; ++i) {
        middle[i] = std::max(0.0, dot(actor_w1 + i * hidden, h) + actor_b1[i]);
      }
      for (int a = 0; a < actions; ++a) {
        policy[a] = dot(actor_w2 + a * hidden, middle) + actor_b2[a];
      }
      if (actor_logits != nullptr) {
        std::copy(policy.begin(), policy.end(), actor_logits + step * actions);
      }
      normalize(policy, *std::max_element(policy.begin(), policy.end()));
    }
    if (actor_probs != nullptr) {
      std::copy(policy.begin(), policy.end(), actor_probs + step * actions);
    }
    const int action = sample(policy, uniforms[step]);
    decisions[step] = static_cast<std::uint8_t>(action);

    const auto* row = feature_table + (observations[step] * actions + action) * width;
    std::copy_n(row, width, x.begin());
    for (int i = 0; i < hidden; ++i) {
      next[i] = std::tanh(dot(wx + i * width, x) + dot(wh + i * hidden, h) + bh[i]);
    }
    for (int i = 0; i < cues; ++i) {
      prediction[i] = dot(wy + i * hidden, next) + by[i];
    }

    const int arrival = destination[cell * actions + action];
    const bool wall = cell == arrival;
    const bool hit = arrival == goal;
    observations[step + 1] = layout[arrival];
    collisions[step] = wall;
    rewards[step] = (hit ? 1.0 : 0.0) - 0.02 - (wall ? 0.10 : 0.0);

    const auto maximum = std::max_element(prediction.begin(), prediction.end());
    const int target = observations[step + 1];
    totals[1] += maximum - prediction.begin() == target;
    const double nll_base = *maximum - prediction[target];
    totals[0] += nll_base + normalize(prediction, *maximum);
    if (predicted_cues != nullptr) {
      std::copy(prediction.begin(), prediction.end(), predicted_cues + step * cues);
    }
    h = next;
    cell = arrival;
    if (hit) {
      return step + 1;
    }
  }
  return horizon;
}
