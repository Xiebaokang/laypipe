#pragma once

#include "algebra/f2_matrix.h"

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace laypipe {
namespace algebra {

struct G2SReport {
  std::string selected_inst;
  int max_vec_bytes = 0;
  bool can_cp_async = false;
  bool can_tma = false;
  int tma_splits = 1;
  int swizzle_b = 0;
  int swizzle_m = 0;
  int swizzle_s = 0;
  bool breaks_subbyte = false;
  int subbyte_unpack_ops = 0;
  double downgrade_cost_cyc = 0.0;
};

struct S2RReport {
  std::string selected_inst;
  int max_vec_bytes = 0;
  int bank_conflict_way = 1;
  int free_broadcast_dim = 0;
  bool breaks_subbyte = false;
  int subbyte_unpack_ops = 0;
  std::vector<int> column_action;
  double downgrade_cost_cyc = 0.0;
};

struct G2RReport {
  std::string selected_inst;
  int max_vec_bytes = 0;
  int best_reordered_vec_bytes = 0;
  int gmem_sectors_32b = 1;
  int free_broadcast_dim = 0;
  bool breaks_subbyte = false;
  std::vector<int> column_action;
  double downgrade_cost_cyc = 0.0;
};

struct PortSpec {
  F2Matrix phi;  // SMEM_offset = Phi * (reg, lane, warp)
  int reg_cols = 0;
  int lane_cols = 5;
  int elem_bits = 16;
  bool allow_ldsm_trans = false;
};

struct SwizzleResult {
  int swizzle_b = 0;
  int swizzle_m = 0;
  int swizzle_s = 0;
  int max_bank_conflict_way = 1;
  int min_max_vec_bytes = 0;
};

/// Algebraic feasibility and cost probes matching README Section 3.2.
class CopyAbsorptionAnalyzer {
 public:
  /// Analyze Global -> Shared transform C = A_smem * A_hbm^{-1}.
  /// Row/col indices use element-unit coordinates of bit-width elem_bits.
  static G2SReport AnalyzeG2S(const F2Matrix& c_mat, int elem_bits,
                              int max_tma_splits = 8);

  /// Analyze Shared -> Register composite Phi = A_smem * M_dst.
  static S2RReport AnalyzeS2R(const F2Matrix& phi, int reg_cols, int lane_cols,
                              int elem_bits, bool allow_ldsm_trans);

  /// Synthesize a common conflict-free XOR swizzle across multiple SMEM ports.
  static SwizzleResult SynthesizeCommonSwizzle(
      const std::vector<PortSpec>& ports, int num_bits, int elem_bits,
      bool tma_restricted);

  /// Analyze Global -> Register hybrid access Phi = A_hbm(strides) o M_dst.
  /// Handles both power-of-2 and non-power-of-2 integer HBM strides (e.g. 90).
  static G2RReport AnalyzeG2RHybrid(
      const F2Matrix& m_dst, const std::vector<int64_t>& logical_strides_units,
      int reg_cols, int lane_cols, int elem_bits);
};

}  // namespace algebra
}  // namespace laypipe
