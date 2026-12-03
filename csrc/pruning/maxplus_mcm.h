#pragma once

#include <cstdint>
#include <vector>

namespace laypipe {
namespace pruning {

/// Hardware latency anchor parameters for multi-regime Interval Max-Plus pruning.
struct HardwareRegime {
  double tma_base_cycles = 650.0;
  double hbm_bw_gbps = 2000.0;
  double simt_cycles = 12.0;
  double wgmma_cycles = 64.0;
  double barrier_cycles = 16.0;
  double alu_cycles = 2.0;
};

/// A directed edge in a periodic schedule dependency graph G_sched(x).
struct PeriodicEdge {
  int src = 0;
  int dst = 0;
  double weight = 0.0;
  int iter_dist = 0;
};

/// Exact Max-Plus / Maximum Cycle Ratio (MCR) & conservative epsilon-Pareto pruner.
class MaxPlusPruner {
 public:
  static constexpr const char* kName = "MaxPlusPruner";

  /// Compute exact Maximum Cycle Ratio:
  ///   II* = max_{C in Cycles(G)} (sum_{e in C} weight(e)) / (sum_{e in C} iter_dist(e))
  /// Supports arbitrary non-negative integer iter_dist >= 0 (including iter_dist == 0
  /// intra-iteration RAW/order chains and iter_dist == d_e cross-iteration WAR edges).
  /// Returns +infinity if a positive-weight cycle with total iter_dist == 0 exists.
  static double ComputeMaxCycleRatio(int num_nodes, const std::vector<PeriodicEdge>& edges);

  /// Conservative multi-regime epsilon-Pareto dominance filter.
  /// Prunes candidate i ONLY IF some j != i satisfies:
  ///   1) safety_tiers[j] >= safety_tiers[i] and spill_flags[j] <= spill_flags[i], and
  ///   2) for all r in [0, num_regimes): costs[j, r] <= (1 - eps) * costs[i, r]
  ///      with strict inequality on at least one regime.
  static std::vector<int64_t> EpsilonParetoPrune(
      const std::vector<double>& regime_costs_flat,
      int64_t num_cands,
      int64_t num_regimes,
      const std::vector<int64_t>& safety_tiers,
      const std::vector<int64_t>& spill_flags,
      double eps);
};

}  // namespace pruning
}  // namespace laypipe
