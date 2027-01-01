#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace {
constexpr int hidden = 128;
constexpr int input = 78;
constexpr int cues = 10;
constexpr int actions = 4;
constexpr double trace_decay = 0.9;

template <std::size_t width>
double dot(const double* weights, const std::array<double, width>& values) {
  double sum = 0.0;
  #pragma omp simd reduction(+:sum)
  for (std::size_t i = 0; i < width; ++i) {
    sum += weights[i] * values[i];
  }
  return sum;
}
}  // namespace

// One episode. Observations have one more entry than actions. State and traces
// reset at entry. Return accumulated NLL and correct predictions in scores.
extern "C" void transfer_episode(
    int length, const std::uint8_t* obs, const std::uint8_t* act,
    const double* table, double* wx, double* wh, double* bh, double* wy,
    double* by, double rate, bool freeze_core, double* scores, double* predictions) {
  std::array<double, hidden> previous{}, current{}, feedback{};
  std::array<double, input> features{};
  std::array<double, cues> probs{};
  std::array<double, hidden * input> input_trace;
  std::array<double, hidden * hidden> recurrent_trace;
  if (rate > 0) {
    input_trace.fill(0.0);
    if (!freeze_core) {
      recurrent_trace.fill(0.0);
    }
  }

  double nll = 0.0;
  int correct = 0;
  for (int step = 0; step < length; ++step) {
    const auto* feature_row = table + (obs[step] * actions + act[step]) * input;
    std::copy_n(feature_row, input, features.begin());
    for (int row = 0; row < hidden; ++row) {
      current[row] = std::tanh(
          dot(wx + row * input, features) + dot(wh + row * hidden, previous) + bh[row]);
    }
    for (int cue = 0; cue < cues; ++cue) {
      probs[cue] = dot(wy + cue * hidden, current) + by[cue];
    }
    const auto best = std::max_element(probs.begin(), probs.end());
    correct += (best - probs.begin() == obs[step + 1]);
    const double maximum = *best;
    const double target_logit = probs[obs[step + 1]];
    double total = 0.0;
    for (double& value : probs) {
      value = std::exp(value - maximum);
      total += value;
    }
    nll += maximum - target_logit + std::log(total);
    for (double& value : probs) {
      value /= total;
    }
    if (predictions != nullptr) {
      std::copy(probs.begin(), probs.end(), predictions + step * cues);
    }

    if (rate > 0) {
      probs[obs[step + 1]] -= 1.0;
      // Use the pre-update output matrix for symmetric feedback.
      feedback.fill(0.0);
      for (int cue = 0; cue < cues; ++cue) {
        for (int row = 0; row < hidden; ++row) {
          feedback[row] += wy[cue * hidden + row] * probs[cue];
        }
      }
      for (int row = 0; row < hidden; ++row) {
        const double delta = feedback[row] * (1.0 - current[row] * current[row]);
        bh[row] -= rate * delta;
        for (int column = 0; column < input; ++column) {
          const auto index = row * input + column;
          auto& trace = input_trace[index];
          trace = trace_decay * trace + delta * features[column];
          wx[index] -= rate * trace;
        }
        if (!freeze_core) {
          for (int column = 0; column < hidden; ++column) {
            const auto index = row * hidden + column;
            auto& trace = recurrent_trace[index];
            trace = trace_decay * trace + delta * previous[column];
            wh[index] -= rate * trace;
          }
        }
      }
      for (int cue = 0; cue < cues; ++cue) {
        by[cue] -= rate * probs[cue];
        for (int row = 0; row < hidden; ++row) {
          wy[cue * hidden + row] -= rate * probs[cue] * current[row];
        }
      }
    }
    previous = current;
  }
  scores[0] = nll;
  scores[1] = correct;
}
