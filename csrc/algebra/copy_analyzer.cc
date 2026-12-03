#include "algebra/copy_analyzer.h"

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <vector>

namespace laypipe {
namespace algebra {

namespace {

inline int IntLog2(int v) {
  int k = 0;
  while ((1 << k) < v) ++k;
  return k;
}

inline int ElementLog2Units16B(int elem_bits) {
  // 16B = 128 bits -> units_16B = 128 / elem_bits = 2^(7 - log2(elem_bits))
  return std::max(0, 7 - IntLog2(elem_bits));
}

inline int ElementLog2Units4B(int elem_bits) {
  return std::max(0, 5 - IntLog2(elem_bits));
}

inline int ElementLog2Units1B(int elem_bits) {
  return std::max(0, 3 - IntLog2(elem_bits));
}

std::vector<int> RangeVec(int lo, int hi) {
  std::vector<int> out;
  for (int i = lo; i < hi; ++i) out.push_back(i);
  return out;
}

int CountContiguousPrefixInRegCols(const F2Matrix& phi_reg, int max_unit_bits,
                                   std::vector<int>* matched_cols) {
  matched_cols->clear();
  std::vector<bool> used(phi_reg.num_cols(), false);
  int k_max = 0;
  for (int r = 0; r < max_unit_bits && r < phi_reg.num_rows(); ++r) {
    const uint64_t target = (1ULL << r);
    int found = -1;
    for (int c = 0; c < phi_reg.num_cols(); ++c) {
      if (!used[c] && phi_reg.cols()[c] == target) {
        found = c;
        break;
      }
    }
    if (found < 0) break;
    used[found] = true;
    matched_cols->push_back(found);
    ++k_max;
  }
  for (int c = 0; c < phi_reg.num_cols(); ++c) {
    if (!used[c]) matched_cols->push_back(c);
  }
  return k_max;
}

int ExactAddressMaxVecLog2(const std::vector<int64_t>& reg_deltas,
                           int reg_cols, int elem_bits,
                           std::vector<int>* col_perm_out) {
  // Finds the largest prefix of reg columns matching geometric offsets 1, 2, 4, ...
  // Returns best reordered k_max and populates col_perm_out with optimal reg order.
  std::vector<bool> used(reg_cols, false);
  col_perm_out->clear();
  int best_k = 0;
  int64_t expected_stride = 1;
  const int max_k = ElementLog2Units16B(elem_bits);
  for (int bit = 0; bit < max_k; ++bit) {
    int found = -1;
    for (int c = 0; c < reg_cols; ++c) {
      if (!used[c] && reg_deltas[c] == expected_stride) {
        found = c;
        break;
      }
    }
    if (found < 0) break;
    used[found] = true;
    col_perm_out->push_back(found);
    ++best_k;
    expected_stride *= 2;
  }
  for (int c = 0; c < reg_cols; ++c) {
    if (!used[c]) col_perm_out->push_back(c);
  }
  return best_k;
}

}  // namespace

G2SReport CopyAbsorptionAnalyzer::AnalyzeG2S(const F2Matrix& c_mat,
                                             int elem_bits,
                                             int max_tma_splits) {
  G2SReport rep;
  const int u16 = ElementLog2Units16B(elem_bits);
  const int u4 = ElementLog2Units4B(elem_bits);
  const int u1 = ElementLog2Units1B(elem_bits);
  const int nb = c_mat.num_rows();

  // Priority 1: TMA (16B atomic block must be identity + zero cross-coupling).
  if (c_mat.IsLowerAtomicIdentity(u16)) {
    int best_b = 0;
    int best_splits = 1 << 20;
    const int s_shift = 3;
    for (int b = 0; b <= 3; ++b) {
      if (b > 0 && u16 + s_shift + b > nb) continue;
      F2Matrix sw = F2Matrix::MakeXorSwizzle(nb, b, u16, s_shift);
      // Since sw == sw^{-1}, remaining box permutation is sw * C.
      F2Matrix box = F2Matrix::Compose(sw, c_mat);
      int non_id_cols = 0;
      for (int c = u16; c < box.num_cols(); ++c) {
        if (box.cols()[c] != (1ULL << c)) {
          ++non_id_cols;
        }
      }
      int splits = (non_id_cols >= 20) ? (1 << 20) : (1 << non_id_cols);
      if (splits < best_splits) {
        best_splits = splits;
        best_b = b;
      }
    }
    if (best_splits <= max_tma_splits) {
      rep.selected_inst = "TMA";
      rep.max_vec_bytes = 16;
      rep.can_tma = true;
      rep.can_cp_async = true;
      rep.tma_splits = best_splits;
      rep.swizzle_b = best_b;
      rep.swizzle_m = (best_b > 0) ? u16 : 0;
      rep.swizzle_s = (best_b > 0) ? s_shift : 0;
      rep.downgrade_cost_cyc = static_cast<double>(best_splits - 1) * 12.0;
      return rep;
    }
  }

  // Priority 2: cp.async (16B -> 8B -> 4B), arbitrary upper permutation allowed.
  const int widths[3] = {16, 8, 4};
  for (int i = 0; i < 3; ++i) {
    int w = widths[i];
    int k_req = u4 + (2 - i);
    if (c_mat.IsLowerAtomicIdentity(k_req)) {
      rep.selected_inst = "cp.async." + std::to_string(w) + "B";
      rep.max_vec_bytes = w;
      rep.can_cp_async = true;
      rep.can_tma = false;
      rep.tma_splits = 0;
      rep.downgrade_cost_cyc = static_cast<double>(16 / w - 1) * 6.0 + 4.0;
      return rep;
    }
  }

  // Priority 3: Fallback SIMT LDG -> Reg -> STS.
  rep.selected_inst = "LDG_Reg_STS";
  rep.can_tma = false;
  rep.can_cp_async = false;
  rep.tma_splits = 0;
  rep.breaks_subbyte = (u1 > 0) && !c_mat.IsLowerAtomicIdentity(u1);
  if (rep.breaks_subbyte) {
    rep.max_vec_bytes = 0;
    rep.subbyte_unpack_ops = 16;
  } else {
    int k_elem = 0;
    while (k_elem < u4 && c_mat.IsLowerAtomicIdentity(k_elem + 1)) ++k_elem;
    rep.max_vec_bytes = std::max(1, ((1 << k_elem) * elem_bits) / 8);
    rep.subbyte_unpack_ops = 0;
  }
  rep.downgrade_cost_cyc =
      80.0 + static_cast<double>(rep.subbyte_unpack_ops) * 4.0;
  return rep;
}

S2RReport CopyAbsorptionAnalyzer::AnalyzeS2R(const F2Matrix& phi, int reg_cols,
                                             int lane_cols, int elem_bits,
                                             bool allow_ldsm_trans) {
  S2RReport rep;
  const int u16 = ElementLog2Units16B(elem_bits);
  const int u4 = ElementLog2Units4B(elem_bits);
  const int u1 = ElementLog2Units1B(elem_bits);
  const int nb = phi.num_rows();

  std::vector<int> all_rows = RangeVec(0, nb);
  F2Matrix phi_reg = phi.Submatrix(all_rows, RangeVec(0, reg_cols));
  int k_max = CountContiguousPrefixInRegCols(phi_reg, u16, &rep.column_action);

  if (u1 > 0 && k_max < u1) {
    rep.breaks_subbyte = true;
    rep.max_vec_bytes = 0;
    rep.subbyte_unpack_ops = 16;
  } else {
    rep.breaks_subbyte = false;
    rep.max_vec_bytes = std::min(16, ((1 << k_max) * elem_bits) / 8);
    if (elem_bits >= 8 && rep.max_vec_bytes == 0) {
      rep.max_vec_bytes = elem_bits / 8;
    }
    rep.subbyte_unpack_ops = 0;
  }

  // Extract lane mapping for exact SMEM bank conflict and free broadcast check.
  std::vector<int> lane_indices = RangeVec(reg_cols, reg_cols + lane_cols);
  F2Matrix phi_lane = phi.Submatrix(all_rows, lane_indices);
  rep.free_broadcast_dim = lane_cols - phi_lane.Rank();

  // Word rows start at 4B unit bit u4; bank rows are [u4, min(u4 + 5, nb)).
  std::vector<int> word_rows = RangeVec(std::min(u4, nb), nb);
  std::vector<int> bank_rows = RangeVec(std::min(u4, nb), std::min(u4 + 5, nb));
  int word_rank =
      word_rows.empty() ? 0 : phi.Submatrix(word_rows, lane_indices).Rank();
  int bank_rank =
      bank_rows.empty() ? 0 : phi.Submatrix(bank_rows, lane_indices).Rank();
  int conflict_pow = std::max(0, word_rank - bank_rank);
  rep.bank_conflict_way = (conflict_pow >= 10) ? 1024 : (1 << conflict_pow);

  // Check ldmatrix hardware intrinsic template (normal):
  // Requires >= 4B continuous per thread, zero/free broadcast bank conflict == 1,
  // and lane0,1 span the two 4B word bits [u4, u16) within 16B.
  bool ldmatrix_ok = false;
  if (!rep.breaks_subbyte && rep.max_vec_bytes >= 4 &&
      rep.bank_conflict_way == 1 && lane_cols >= 2) {
    if (u16 - u4 == 2) {
      std::vector<int> intra_word_rows =
          RangeVec(std::min(u4, nb), std::min(u16, nb));
      F2Matrix l01_sub = phi.Submatrix(
          intra_word_rows, RangeVec(reg_cols, reg_cols + 2));
      if (l01_sub.Rank() == 2) {
        ldmatrix_ok = true;
      }
    } else if (u16 == u4) {
      ldmatrix_ok = true;
    }
  }

  if (ldmatrix_ok) {
    rep.selected_inst = "ldmatrix";
    rep.downgrade_cost_cyc = 0.0;
    return rep;
  }

  // Check LDSM.T (transposed hardware matrix load): Hopper supports ONLY 16-bit!
  if (allow_ldsm_trans && elem_bits == 16 && !rep.breaks_subbyte &&
      rep.bank_conflict_way == 1 && reg_cols >= 1 && nb > u16) {
    uint64_t r0_vec = phi_reg.cols()[0];
    uint64_t high_mask = ~((1ULL << u16) - 1ULL);
    if ((r0_vec & high_mask) != 0ULL && (r0_vec & ((1ULL << u16) - 1ULL)) == 0ULL) {
      rep.selected_inst = "LDSM.T";
      rep.max_vec_bytes = 4;  // Hardware .trans delivers paired f16x2 vector!
      rep.downgrade_cost_cyc = 0.0;
      return rep;
    }
  }

  // Fallback to SIMT LDS instructions.
  if (rep.breaks_subbyte) {
    rep.selected_inst = "LDS.8+UNPACK";
    rep.downgrade_cost_cyc =
        static_cast<double>(rep.subbyte_unpack_ops) * 3.0 +
        static_cast<double>(rep.bank_conflict_way - 1) * 16.0 + 32.0;
  } else {
    int bits_w = std::max(8, rep.max_vec_bytes * 8);
    rep.selected_inst = "LDS." + std::to_string(bits_w);
    int base_penalty =
        (rep.max_vec_bytes >= 16) ? 0 : (16 / std::max(1, rep.max_vec_bytes) - 1) * 4;
    rep.downgrade_cost_cyc =
        static_cast<double>(base_penalty) +
        static_cast<double>(rep.bank_conflict_way - 1) * 12.0 + 4.0;
  }
  return rep;
}

SwizzleResult CopyAbsorptionAnalyzer::SynthesizeCommonSwizzle(
    const std::vector<PortSpec>& ports, int num_bits, int elem_bits,
    bool tma_restricted) {
  const int u16 = ElementLog2Units16B(elem_bits);
  const int u4 = ElementLog2Units4B(elem_bits);

  std::vector<int> m_candidates =
      tma_restricted ? std::vector<int>{u16} : std::vector<int>{u16, u4};
  std::vector<int> s_candidates =
      tma_restricted ? std::vector<int>{3} : std::vector<int>{3, 2, 4, 1};

  SwizzleResult best;
  best.max_bank_conflict_way = 1 << 20;
  best.min_max_vec_bytes = -1;

  auto eval_candidate = [&](int b, int m, int s) {
    if (b > 0 && (m + s + b > num_bits || s < b)) return;
    F2Matrix sw = F2Matrix::MakeXorSwizzle(num_bits, b, m, s);
    int worst_bc = 1;
    int worst_vec = 16;
    for (const PortSpec& port : ports) {
      F2Matrix swizzled_phi = F2Matrix::Compose(sw, port.phi);
      S2RReport rep = AnalyzeS2R(swizzled_phi, port.reg_cols, port.lane_cols,
                                 port.elem_bits, port.allow_ldsm_trans);
      worst_bc = std::max(worst_bc, rep.bank_conflict_way);
      worst_vec = std::min(worst_vec, rep.max_vec_bytes);
    }
    bool better = false;
    if (worst_bc < best.max_bank_conflict_way) {
      better = true;
    } else if (worst_bc == best.max_bank_conflict_way) {
      if (worst_vec > best.min_max_vec_bytes) {
        better = true;
      } else if (worst_vec == best.min_max_vec_bytes && b < best.swizzle_b) {
        better = true;
      }
    }
    if (better) {
      best.swizzle_b = b;
      best.swizzle_m = (b > 0) ? m : 0;
      best.swizzle_s = (b > 0) ? s : 0;
      best.max_bank_conflict_way = worst_bc;
      best.min_max_vec_bytes = worst_vec;
    }
  };

  eval_candidate(0, 0, 0);
  for (int b = 1; b <= 3; ++b) {
    for (int m : m_candidates) {
      for (int s : s_candidates) {
        eval_candidate(b, m, s);
      }
    }
  }
  return best;
}

G2RReport CopyAbsorptionAnalyzer::AnalyzeG2RHybrid(
    const F2Matrix& m_dst, const std::vector<int64_t>& logical_strides_units,
    int reg_cols, int lane_cols, int elem_bits) {
  if (static_cast<int>(logical_strides_units.size()) != m_dst.num_rows()) {
    throw std::invalid_argument(
        "logical_strides_units length must equal M_dst.num_rows()");
  }
  const int num_rows = m_dst.num_rows();
  const int u1 = ElementLog2Units1B(elem_bits);
  const int u16 = ElementLog2Units16B(elem_bits);

  auto col_delta_units = [&](int col) -> int64_t {
    uint64_t bits = m_dst.cols()[col];
    int64_t delta = 0;
    for (int r = 0; r < num_rows; ++r) {
      if ((bits >> r) & 1ULL) {
        delta += logical_strides_units[r];
      }
    }
    return delta;
  };

  std::vector<int64_t> reg_deltas(reg_cols, 0);
  for (int c = 0; c < reg_cols; ++c) {
    reg_deltas[c] = col_delta_units(c);
  }

  // Exact sector calculation across all 2^lane_cols lanes by evaluating true
  // integer address y_r * stride[r] at reg=0, warp=0.
  std::set<int64_t> distinct_addrs;
  std::set<int64_t> distinct_sectors;
  const uint64_t n_lanes = 1ULL << lane_cols;
  for (uint64_t lane = 0; lane < n_lanes; ++lane) {
    uint64_t y = 0ULL;
    for (int l = 0; l < lane_cols; ++l) {
      if ((lane >> l) & 1ULL) {
        y ^= m_dst.cols()[reg_cols + l];
      }
    }
    int64_t addr_units = 0;
    for (int r = 0; r < num_rows; ++r) {
      if ((y >> r) & 1ULL) {
        addr_units += logical_strides_units[r];
      }
    }
    distinct_addrs.insert(addr_units);
    int64_t addr_bytes =
        (elem_bits < 8) ? ((addr_units * elem_bits) / 8)
                        : (addr_units * (elem_bits / 8));
    distinct_sectors.insert(addr_bytes / 32);
  }

  G2RReport rep;
  rep.gmem_sectors_32b = static_cast<int>(distinct_sectors.size());

  int addr_rank_bits = 0;
  while ((1ULL << addr_rank_bits) < distinct_addrs.size()) {
    ++addr_rank_bits;
  }
  rep.free_broadcast_dim = std::max(0, lane_cols - addr_rank_bits);

  // Current reg-order leading vector continuity.
  int k_cur = 0;
  int64_t expected_stride = 1;
  for (int c = 0; c < reg_cols && k_cur < u16; ++c) {
    if (reg_deltas[c] != expected_stride) break;
    ++k_cur;
    expected_stride *= 2;
  }
  int k_best = ExactAddressMaxVecLog2(reg_deltas, reg_cols, elem_bits,
                                      &rep.column_action);

  if (u1 > 0 && k_cur < u1) {
    rep.breaks_subbyte = true;
    rep.max_vec_bytes = 0;
    rep.best_reordered_vec_bytes =
        (k_best < u1) ? 0 : std::min(16, ((1 << k_best) * elem_bits) / 8);
    rep.selected_inst = "LDG.8+UNPACK";
  } else {
    rep.breaks_subbyte = false;
    rep.max_vec_bytes = std::min(16, ((1 << k_cur) * elem_bits) / 8);
    if (elem_bits >= 8 && rep.max_vec_bytes == 0) {
      rep.max_vec_bytes = elem_bits / 8;
    }
    rep.best_reordered_vec_bytes =
        std::min(16, ((1 << k_best) * elem_bits) / 8);
    if (elem_bits >= 8 && rep.best_reordered_vec_bytes == 0) {
      rep.best_reordered_vec_bytes = elem_bits / 8;
    }
    rep.selected_inst = "LDG." + std::to_string(rep.max_vec_bytes * 8);
  }

  int width_penalty =
      (rep.max_vec_bytes >= 16 || rep.max_vec_bytes == 0)
          ? (rep.max_vec_bytes == 0 ? 48 : 0)
          : (16 / rep.max_vec_bytes - 1) * 4;
  rep.downgrade_cost_cyc =
      static_cast<double>((rep.gmem_sectors_32b - 1) * 18 + width_penalty);
  return rep;
}

namespace {

std::vector<uint64_t> ArrayToU64(const tvm::ffi::Array<int64_t>& arr) {
  std::vector<uint64_t> out;
  out.reserve(arr.size());
  for (int64_t v : arr) out.push_back(static_cast<uint64_t>(v));
  return out;
}

tvm::ffi::Array<int64_t> IntToArray(const std::vector<int>& vec) {
  tvm::ffi::Array<int64_t> out;
  out.reserve(vec.size());
  for (int v : vec) out.push_back(static_cast<int64_t>(v));
  return out;
}

}  // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("laypipe.analyze_g2s",
           [](int64_t rows, tvm::ffi::Array<int64_t> cols, int64_t elem_bits,
              int64_t max_tma_splits) -> tvm::ffi::Map<tvm::ffi::String, tvm::ffi::Any> {
             F2Matrix c(static_cast<int>(rows), ArrayToU64(cols));
             G2SReport rep = CopyAbsorptionAnalyzer::AnalyzeG2S(
                 c, static_cast<int>(elem_bits), static_cast<int>(max_tma_splits));
             tvm::ffi::Map<tvm::ffi::String, tvm::ffi::Any> m;
             m.Set("selected_inst", tvm::ffi::String(rep.selected_inst));
             m.Set("max_vec_bytes", static_cast<int64_t>(rep.max_vec_bytes));
             m.Set("can_cp_async", rep.can_cp_async);
             m.Set("can_tma", rep.can_tma);
             m.Set("tma_splits", static_cast<int64_t>(rep.tma_splits));
             m.Set("swizzle_b", static_cast<int64_t>(rep.swizzle_b));
             m.Set("swizzle_m", static_cast<int64_t>(rep.swizzle_m));
             m.Set("swizzle_s", static_cast<int64_t>(rep.swizzle_s));
             m.Set("breaks_subbyte", rep.breaks_subbyte);
             m.Set("subbyte_unpack_ops", static_cast<int64_t>(rep.subbyte_unpack_ops));
             m.Set("downgrade_cost_cyc", rep.downgrade_cost_cyc);
             return m;
           })
      .def("laypipe.analyze_s2r",
           [](int64_t rows, tvm::ffi::Array<int64_t> cols, int64_t reg_cols,
              int64_t lane_cols, int64_t elem_bits,
              bool allow_ldsm_trans) -> tvm::ffi::Map<tvm::ffi::String, tvm::ffi::Any> {
             F2Matrix phi(static_cast<int>(rows), ArrayToU64(cols));
             S2RReport rep = CopyAbsorptionAnalyzer::AnalyzeS2R(
                 phi, static_cast<int>(reg_cols), static_cast<int>(lane_cols),
                 static_cast<int>(elem_bits), allow_ldsm_trans);
             tvm::ffi::Map<tvm::ffi::String, tvm::ffi::Any> m;
             m.Set("selected_inst", tvm::ffi::String(rep.selected_inst));
             m.Set("max_vec_bytes", static_cast<int64_t>(rep.max_vec_bytes));
             m.Set("bank_conflict_way", static_cast<int64_t>(rep.bank_conflict_way));
             m.Set("free_broadcast_dim", static_cast<int64_t>(rep.free_broadcast_dim));
             m.Set("breaks_subbyte", rep.breaks_subbyte);
             m.Set("subbyte_unpack_ops", static_cast<int64_t>(rep.subbyte_unpack_ops));
             m.Set("column_action", IntToArray(rep.column_action));
             m.Set("downgrade_cost_cyc", rep.downgrade_cost_cyc);
             return m;
           })
      .def("laypipe.synthesize_swizzle",
           [](int64_t num_bits, int64_t elem_bits, bool tma_restricted,
              tvm::ffi::Array<tvm::ffi::Array<int64_t>> port_cols_list,
              tvm::ffi::Array<int64_t> port_reg_cols,
              tvm::ffi::Array<int64_t> port_lane_cols,
              tvm::ffi::Array<int64_t> port_elem_bits,
              tvm::ffi::Array<int64_t> port_allow_trans)
               -> tvm::ffi::Map<tvm::ffi::String, tvm::ffi::Any> {
             std::vector<PortSpec> ports;
             ports.reserve(port_cols_list.size());
             for (size_t i = 0; i < port_cols_list.size(); ++i) {
               PortSpec ps;
               ps.phi = F2Matrix(static_cast<int>(num_bits),
                                 ArrayToU64(port_cols_list[i]));
               ps.reg_cols = static_cast<int>(port_reg_cols[i]);
               ps.lane_cols = static_cast<int>(port_lane_cols[i]);
               ps.elem_bits = static_cast<int>(port_elem_bits[i]);
               ps.allow_ldsm_trans = (port_allow_trans[i] != 0);
               ports.push_back(std::move(ps));
             }
             SwizzleResult res = CopyAbsorptionAnalyzer::SynthesizeCommonSwizzle(
                 ports, static_cast<int>(num_bits), static_cast<int>(elem_bits),
                 tma_restricted);
             tvm::ffi::Map<tvm::ffi::String, tvm::ffi::Any> m;
             m.Set("swizzle_b", static_cast<int64_t>(res.swizzle_b));
             m.Set("swizzle_m", static_cast<int64_t>(res.swizzle_m));
             m.Set("swizzle_s", static_cast<int64_t>(res.swizzle_s));
             m.Set("max_bank_conflict_way",
                   static_cast<int64_t>(res.max_bank_conflict_way));
             m.Set("min_max_vec_bytes", static_cast<int64_t>(res.min_max_vec_bytes));
             return m;
           })
      .def("laypipe.analyze_g2r_hybrid",
           [](int64_t rows, tvm::ffi::Array<int64_t> cols,
              tvm::ffi::Array<int64_t> strides_units, int64_t reg_cols,
              int64_t lane_cols, int64_t elem_bits)
               -> tvm::ffi::Map<tvm::ffi::String, tvm::ffi::Any> {
             F2Matrix m_dst(static_cast<int>(rows), ArrayToU64(cols));
             std::vector<int64_t> strides;
             strides.reserve(strides_units.size());
             for (int64_t s : strides_units) strides.push_back(s);
             G2RReport rep = CopyAbsorptionAnalyzer::AnalyzeG2RHybrid(
                 m_dst, strides, static_cast<int>(reg_cols),
                 static_cast<int>(lane_cols), static_cast<int>(elem_bits));
             tvm::ffi::Map<tvm::ffi::String, tvm::ffi::Any> m;
             m.Set("selected_inst", tvm::ffi::String(rep.selected_inst));
             m.Set("max_vec_bytes", static_cast<int64_t>(rep.max_vec_bytes));
             m.Set("best_reordered_vec_bytes",
                   static_cast<int64_t>(rep.best_reordered_vec_bytes));
             m.Set("gmem_sectors_32b", static_cast<int64_t>(rep.gmem_sectors_32b));
             m.Set("free_broadcast_dim",
                   static_cast<int64_t>(rep.free_broadcast_dim));
             m.Set("breaks_subbyte", rep.breaks_subbyte);
             m.Set("column_action", IntToArray(rep.column_action));
             m.Set("downgrade_cost_cyc", rep.downgrade_cost_cyc);
             return m;
           });
}

}  // namespace algebra
}  // namespace laypipe
