#include "pruning/maxplus_mcm.h"

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/reflection/registry.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace laypipe {
namespace pruning {

namespace {

bool HasNegativeCycle(int num_nodes,
                      const std::vector<PeriodicEdge>& edges,
                      double lambda,
                      bool zero_dist_only) {
  if (num_nodes <= 0 || edges.empty()) {
    return false;
  }
  constexpr double kTol = 1e-11;
  std::vector<double> dist(static_cast<size_t>(num_nodes), 0.0);

  for (int iter = 0; iter < num_nodes; ++iter) {
    bool updated = false;
    for (const PeriodicEdge& e : edges) {
      if (zero_dist_only && e.iter_dist != 0) {
        continue;
      }
      const double cost = zero_dist_only ? (-e.weight) : (lambda * static_cast<double>(e.iter_dist) - e.weight);
      const double cand = dist[static_cast<size_t>(e.src)] + cost;
      if (cand < dist[static_cast<size_t>(e.dst)] - kTol) {
        dist[static_cast<size_t>(e.dst)] = cand;
        updated = true;
      }
    }
    if (!updated) {
      return false;
    }
    if (iter == num_nodes - 1) {
      return true;
    }
  }
  return false;
}

}  // namespace

double MaxPlusPruner::ComputeMaxCycleRatio(int num_nodes, const std::vector<PeriodicEdge>& edges) {
  if (num_nodes <= 0 || edges.empty()) {
    return 0.0;
  }

  // 1. Check for illegal zero-iteration-distance positive-weight cycle (deadlock).
  if (HasNegativeCycle(num_nodes, edges, 0.0, /*zero_dist_only=*/true)) {
    return std::numeric_limits<double>::infinity();
  }

  // 2. Establish tight [lo, hi] bracket.
  double lo = 0.0;
  double hi = 0.0;
  for (const PeriodicEdge& e : edges) {
    if (e.weight > 0.0) {
      hi += e.weight;
    }
    if (e.src == e.dst && e.iter_dist > 0) {
      const double ratio = e.weight / static_cast<double>(e.iter_dist);
      if (ratio > lo) {
        lo = ratio;
      }
    }
  }
  if (hi <= 0.0) {
    return 0.0;
  }
  if (!HasNegativeCycle(num_nodes, edges, std::max(lo, 1e-12), /*zero_dist_only=*/false)) {
    return lo;
  }

  // Ensure hi is a strict upper bound (guaranteed by sum of positive weights >= max cycle ratio).
  while (HasNegativeCycle(num_nodes, edges, hi, /*zero_dist_only=*/false)) {
    hi *= 2.0;
    if (!std::isfinite(hi)) {
      return std::numeric_limits<double>::infinity();
    }
  }

  // 3. Exact binary search to < 1e-12 relative accuracy.
  for (int step = 0; step < 52; ++step) {
    const double mid = 0.5 * (lo + hi);
    if (HasNegativeCycle(num_nodes, edges, mid, /*zero_dist_only=*/false)) {
      lo = mid;
    } else {
      hi = mid;
    }
    if (hi - lo <= 1e-9 * std::max(1.0, hi)) {
      break;
    }
  }
  return hi;
}

std::vector<int64_t> MaxPlusPruner::EpsilonParetoPrune(
    const std::vector<double>& regime_costs_flat,
    int64_t num_cands,
    int64_t num_regimes,
    const std::vector<int64_t>& safety_tiers,
    const std::vector<int64_t>& spill_flags,
    double eps) {
  std::vector<int64_t> kept;
  if (num_cands <= 0 || num_regimes <= 0) {
    return kept;
  }
  const double scale = 1.0 - std::max(0.0, std::min(0.999999, eps));
  kept.reserve(static_cast<size_t>(num_cands));

  for (int64_t i = 0; i < num_cands; ++i) {
    bool dominated = false;
    const size_t base_i = static_cast<size_t>(i * num_regimes);
    const int64_t tier_i = safety_tiers[static_cast<size_t>(i)];
    const int64_t spill_i = spill_flags[static_cast<size_t>(i)];

    for (int64_t j = 0; j < num_cands; ++j) {
      if (j == i) {
        continue;
      }
      // Resource safety tier must be at least as safe and introduce no new spill risk.
      if (safety_tiers[static_cast<size_t>(j)] < tier_i) {
        continue;
      }
      if (spill_flags[static_cast<size_t>(j)] > spill_i) {
        continue;
      }

      const size_t base_j = static_cast<size_t>(j * num_regimes);
      bool all_better_eq = true;
      bool any_strict = false;
      for (int64_t r = 0; r < num_regimes; ++r) {
        const double ci = regime_costs_flat[base_i + static_cast<size_t>(r)];
        const double cj = regime_costs_flat[base_j + static_cast<size_t>(r)];
        const double thresh = scale * ci;
        if (cj > thresh + 1e-12) {
          all_better_eq = false;
          break;
        }
        if (cj < ci - 1e-12) {
          any_strict = true;
        }
      }
      if (all_better_eq && any_strict) {
        dominated = true;
        break;
      }
    }

    if (!dominated) {
      kept.push_back(i);
    }
  }
  return kept;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;

  refl::GlobalDef()
      .def("laypipe.pruning.max_cycle_ratio",
           [](int64_t num_nodes,
              tvm::ffi::Array<int64_t> src,
              tvm::ffi::Array<int64_t> dst,
              tvm::ffi::Array<double> weights,
              tvm::ffi::Array<int64_t> dists) -> double {
             const size_t m = src.size();
             std::vector<PeriodicEdge> edges;
             edges.reserve(m);
             for (size_t i = 0; i < m; ++i) {
               edges.push_back(PeriodicEdge{
                   static_cast<int>(src[i]),
                   static_cast<int>(dst[i]),
                   weights[i],
                   static_cast<int>(dists[i]),
               });
             }
             return MaxPlusPruner::ComputeMaxCycleRatio(static_cast<int>(num_nodes), edges);
           })
      .def("laypipe.pruning.batch_max_cycle_ratio",
           [](int64_t num_nodes,
              tvm::ffi::Array<int64_t> src,
              tvm::ffi::Array<int64_t> dst,
              tvm::ffi::Array<double> weights_flat,
              tvm::ffi::Array<int64_t> dists,
              int64_t num_regimes) -> tvm::ffi::Array<double> {
             const size_t m = src.size();
             std::vector<PeriodicEdge> edges(m);
             for (size_t i = 0; i < m; ++i) {
               edges[i].src = static_cast<int>(src[i]);
               edges[i].dst = static_cast<int>(dst[i]);
               edges[i].iter_dist = static_cast<int>(dists[i]);
             }
             tvm::ffi::Array<double> results;
             results.reserve(static_cast<size_t>(num_regimes));
             for (int64_t r = 0; r < num_regimes; ++r) {
               const size_t offset = static_cast<size_t>(r) * m;
               for (size_t i = 0; i < m; ++i) {
                 edges[i].weight = weights_flat[offset + i];
               }
               results.push_back(
                   MaxPlusPruner::ComputeMaxCycleRatio(static_cast<int>(num_nodes), edges));
             }
             return results;
           })
      .def("laypipe.pruning.epsilon_pareto_prune",
           [](tvm::ffi::Array<double> costs_flat,
              int64_t num_cands,
              int64_t num_regimes,
              tvm::ffi::Array<int64_t> safety_tiers,
              tvm::ffi::Array<int64_t> spill_flags,
              double eps) -> tvm::ffi::Array<int64_t> {
             std::vector<double> costs(costs_flat.begin(), costs_flat.end());
             std::vector<int64_t> tiers(safety_tiers.begin(), safety_tiers.end());
             std::vector<int64_t> spills(spill_flags.begin(), spill_flags.end());
             auto kept = MaxPlusPruner::EpsilonParetoPrune(
                 costs, num_cands, num_regimes, tiers, spills, eps);
             return tvm::ffi::Array<int64_t>(kept.begin(), kept.end());
           });
}

}  // namespace pruning
}  // namespace laypipe
