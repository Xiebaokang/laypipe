#include "algebra/f2_matrix.h"

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace laypipe {
namespace algebra {

namespace {

inline uint64_t LowBitsMask(int k) {
  if (k <= 0) return 0ULL;
  if (k >= 64) return ~0ULL;
  return (1ULL << k) - 1ULL;
}

struct RrefResult {
  int rank = 0;
  std::vector<uint64_t> lhs_rows;
  std::vector<uint64_t> rhs_rows;
  std::vector<int> pivot_col;
  std::vector<bool> is_pivot_col;
};

RrefResult RunGaussJordan(const F2Matrix& b, const F2Matrix* a_opt) {
  const int m = b.num_rows();
  const int k = b.num_cols();
  const int p = a_opt ? a_opt->num_cols() : 0;

  RrefResult res;
  res.lhs_rows.assign(m, 0ULL);
  res.rhs_rows.assign(m, 0ULL);
  res.is_pivot_col.assign(k, false);

  for (int c = 0; c < k; ++c) {
    uint64_t col = b.cols()[c];
    for (int r = 0; r < m; ++r) {
      if ((col >> r) & 1ULL) {
        res.lhs_rows[r] |= (1ULL << c);
      }
    }
  }
  if (a_opt) {
    for (int c = 0; c < p; ++c) {
      uint64_t col = a_opt->cols()[c];
      for (int r = 0; r < m; ++r) {
        if ((col >> r) & 1ULL) {
          res.rhs_rows[r] |= (1ULL << c);
        }
      }
    }
  }

  int rank = 0;
  for (int col = 0; col < k && rank < m; ++col) {
    int piv = -1;
    for (int r = rank; r < m; ++r) {
      if ((res.lhs_rows[r] >> col) & 1ULL) {
        piv = r;
        break;
      }
    }
    if (piv < 0) continue;

    if (piv != rank) {
      std::swap(res.lhs_rows[rank], res.lhs_rows[piv]);
      std::swap(res.rhs_rows[rank], res.rhs_rows[piv]);
    }
    res.is_pivot_col[col] = true;
    res.pivot_col.push_back(col);

    for (int r = 0; r < m; ++r) {
      if (r != rank && ((res.lhs_rows[r] >> col) & 1ULL)) {
        res.lhs_rows[r] ^= res.lhs_rows[rank];
        res.rhs_rows[r] ^= res.rhs_rows[rank];
      }
    }
    ++rank;
  }
  res.rank = rank;
  return res;
}

}  // namespace

bool F2Matrix::GetBit(int r, int c) const {
  if (r < 0 || r >= num_rows_ || c < 0 || c >= num_cols()) {
    throw std::out_of_range("F2Matrix::GetBit index out of range");
  }
  return ((cols_[c] >> r) & 1ULL) != 0ULL;
}

void F2Matrix::SetBit(int r, int c, bool val) {
  if (r < 0 || r >= num_rows_ || c < 0 || c >= num_cols()) {
    throw std::out_of_range("F2Matrix::SetBit index out of range");
  }
  if (val) {
    cols_[c] |= (1ULL << r);
  } else {
    cols_[c] &= ~(1ULL << r);
  }
}

uint64_t F2Matrix::Apply(uint64_t x) const {
  uint64_t y = 0ULL;
  const int nc = num_cols();
  for (int c = 0; c < nc; ++c) {
    if ((x >> c) & 1ULL) {
      y ^= cols_[c];
    }
  }
  return y;
}

bool F2Matrix::IsZero() const {
  for (uint64_t v : cols_) {
    if (v != 0ULL) return false;
  }
  return true;
}

bool F2Matrix::IsIdentity() const {
  if (num_rows_ != num_cols()) return false;
  for (int c = 0; c < num_rows_; ++c) {
    if (cols_[c] != (1ULL << c)) return false;
  }
  return true;
}

bool F2Matrix::IsLowerAtomicIdentity(int k) const {
  if (k <= 0) return true;
  if (k > num_rows_ || k > num_cols()) return false;
  for (int c = 0; c < k; ++c) {
    if (cols_[c] != (1ULL << c)) return false;
  }
  const uint64_t low_mask = LowBitsMask(k);
  const int nc = num_cols();
  for (int c = k; c < nc; ++c) {
    if ((cols_[c] & low_mask) != 0ULL) return false;
  }
  return true;
}

F2Matrix F2Matrix::Transpose() const {
  F2Matrix out = Zero(num_cols(), num_rows_);
  const int nc = num_cols();
  for (int c = 0; c < nc; ++c) {
    for (int r = 0; r < num_rows_; ++r) {
      if ((cols_[c] >> r) & 1ULL) {
        out.cols_[r] |= (1ULL << c);
      }
    }
  }
  return out;
}

F2Matrix F2Matrix::Submatrix(const std::vector<int>& row_indices,
                             const std::vector<int>& col_indices) const {
  std::vector<uint64_t> out_cols;
  out_cols.reserve(col_indices.size());
  for (int c : col_indices) {
    if (c < 0 || c >= num_cols()) {
      throw std::out_of_range("F2Matrix::Submatrix col index out of range");
    }
    uint64_t src_col = cols_[c];
    uint64_t dst_col = 0ULL;
    for (size_t i = 0; i < row_indices.size(); ++i) {
      int r = row_indices[i];
      if (r < 0 || r >= num_rows_) {
        throw std::out_of_range("F2Matrix::Submatrix row index out of range");
      }
      if ((src_col >> r) & 1ULL) {
        dst_col |= (1ULL << i);
      }
    }
    out_cols.push_back(dst_col);
  }
  return F2Matrix(static_cast<int>(row_indices.size()), std::move(out_cols));
}

F2Matrix F2Matrix::Identity(int n) {
  std::vector<uint64_t> cols(n, 0ULL);
  for (int i = 0; i < n; ++i) {
    cols[i] = (1ULL << i);
  }
  return F2Matrix(n, std::move(cols));
}

F2Matrix F2Matrix::Zero(int num_rows, int num_cols) {
  return F2Matrix(num_rows, std::vector<uint64_t>(num_cols, 0ULL));
}

F2Matrix F2Matrix::MakeXorSwizzle(int num_bits, int b_bits, int m_base,
                                  int s_shift) {
  if (b_bits < 0 || m_base < 0 || s_shift < 0) {
    throw std::invalid_argument("MakeXorSwizzle requires non-negative params");
  }
  if (b_bits > 0 && (m_base + s_shift + b_bits > num_bits || s_shift < b_bits)) {
    throw std::invalid_argument("MakeXorSwizzle bit range invalid or overlaps");
  }
  F2Matrix mat = Identity(num_bits);
  for (int i = 0; i < b_bits; ++i) {
    mat.cols_[m_base + s_shift + i] |= (1ULL << (m_base + i));
  }
  return mat;
}

F2Matrix F2Matrix::Compose(const F2Matrix& a, const F2Matrix& b) {
  if (a.num_cols() != b.num_rows()) {
    throw std::invalid_argument("F2Matrix::Compose dimension mismatch");
  }
  std::vector<uint64_t> out_cols;
  out_cols.reserve(b.num_cols());
  for (uint64_t bc : b.cols_) {
    out_cols.push_back(a.Apply(bc));
  }
  return F2Matrix(a.num_rows_, std::move(out_cols));
}

int F2Matrix::RankU64(const std::vector<uint64_t>& cols) {
  std::vector<uint64_t> basis;
  basis.reserve(64);
  for (uint64_t v : cols) {
    for (uint64_t b : basis) {
      uint64_t candidate = v ^ b;
      if (candidate < v) {
        v = candidate;
      }
    }
    if (v != 0ULL) {
      basis.push_back(v);
      for (size_t i = basis.size() - 1; i > 0 && basis[i] > basis[i - 1]; --i) {
        std::swap(basis[i], basis[i - 1]);
      }
    }
  }
  return static_cast<int>(basis.size());
}

std::vector<uint64_t> F2Matrix::NullspaceBasis() const {
  const RrefResult rref = RunGaussJordan(*this, nullptr);
  const int nc = num_cols();
  std::vector<uint64_t> basis;
  for (int f = 0; f < nc; ++f) {
    if (rref.is_pivot_col[f]) continue;
    uint64_t vec = (1ULL << f);
    for (int pr = 0; pr < rref.rank; ++pr) {
      if ((rref.lhs_rows[pr] >> f) & 1ULL) {
        vec |= (1ULL << rref.pivot_col[pr]);
      }
    }
    basis.push_back(vec);
  }
  return basis;
}

std::optional<F2Matrix> F2Matrix::SolveLeft(const F2Matrix& b,
                                            const F2Matrix& a) {
  if (b.num_rows() != a.num_rows()) {
    return std::nullopt;
  }
  const int m = b.num_rows();
  const int k = b.num_cols();
  const int p = a.num_cols();
  const RrefResult rref = RunGaussJordan(b, &a);

  for (int r = rref.rank; r < m; ++r) {
    if (rref.rhs_rows[r] != 0ULL) {
      return std::nullopt;
    }
  }

  std::vector<uint64_t> x_cols(p, 0ULL);
  for (int pr = 0; pr < rref.rank; ++pr) {
    const int x_row = rref.pivot_col[pr];
    const uint64_t row_val = rref.rhs_rows[pr];
    for (int j = 0; j < p; ++j) {
      if ((row_val >> j) & 1ULL) {
        x_cols[j] |= (1ULL << x_row);
      }
    }
  }
  return F2Matrix(k, std::move(x_cols));
}

std::optional<F2Matrix> F2Matrix::Inverse() const {
  if (num_rows_ != num_cols()) {
    return std::nullopt;
  }
  if (Rank() != num_rows_) {
    return std::nullopt;
  }
  return SolveLeft(*this, Identity(num_rows_));
}

std::string F2Matrix::QuotientLevel(
    const std::vector<int>& row_dim_bits,
    const std::vector<int>& col_dim_bits,
    const std::vector<std::string>& dim_names) const {
  if (row_dim_bits.size() != col_dim_bits.size() ||
      row_dim_bits.size() != dim_names.size()) {
    throw std::invalid_argument("QuotientLevel dimension lists size mismatch");
  }
  int r_total = 0;
  int c_total = 0;
  for (size_t i = 0; i < dim_names.size(); ++i) {
    r_total += row_dim_bits[i];
    c_total += col_dim_bits[i];
  }
  if (r_total != num_rows_ || c_total != num_cols()) {
    throw std::invalid_argument("QuotientLevel bit counts do not match matrix");
  }

  std::vector<int> r_starts(dim_names.size(), 0);
  std::vector<int> c_starts(dim_names.size(), 0);
  for (size_t i = 1; i < dim_names.size(); ++i) {
    r_starts[i] = r_starts[i - 1] + row_dim_bits[i - 1];
    c_starts[i] = c_starts[i - 1] + col_dim_bits[i - 1];
  }

  // Peel from outermost dimension (back) inward (front).
  for (int idx = static_cast<int>(dim_names.size()) - 1; idx >= 0; --idx) {
    const int rb = row_dim_bits[idx];
    const int cb = col_dim_bits[idx];
    const int rs = r_starts[idx];
    const int cs = c_starts[idx];
    if (rb != cb) {
      return dim_names[idx];
    }
    const uint64_t row_band_mask =
        (rb == 64) ? ~0ULL : (LowBitsMask(rb) << rs);
    for (int d = 0; d < cb; ++d) {
      if (cols_[cs + d] != (1ULL << (rs + d))) {
        return dim_names[idx];
      }
    }
    for (int c = 0; c < num_cols(); ++c) {
      if (c >= cs && c < cs + cb) continue;
      if ((cols_[c] & row_band_mask) != 0ULL) {
        return dim_names[idx];
      }
    }
  }
  return "none";
}

namespace {

std::vector<uint64_t> ArrayToU64(const tvm::ffi::Array<int64_t>& arr) {
  std::vector<uint64_t> out;
  out.reserve(arr.size());
  for (int64_t v : arr) {
    out.push_back(static_cast<uint64_t>(v));
  }
  return out;
}

tvm::ffi::Array<int64_t> U64ToArray(const std::vector<uint64_t>& vec) {
  tvm::ffi::Array<int64_t> out;
  out.reserve(vec.size());
  for (uint64_t v : vec) {
    out.push_back(static_cast<int64_t>(v));
  }
  return out;
}

}  // namespace

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("laypipe.core_version", []() { return tvm::ffi::String("0.1.0"); })
      .def("laypipe.f2_rank_u64",
           [](tvm::ffi::Array<int64_t> cols) -> int64_t {
             return static_cast<int64_t>(F2Matrix::RankU64(ArrayToU64(cols)));
           })
      .def("laypipe.f2_compose",
           [](int64_t a_rows, tvm::ffi::Array<int64_t> a_cols, int64_t b_rows,
              tvm::ffi::Array<int64_t> b_cols) -> tvm::ffi::Array<int64_t> {
             F2Matrix a(static_cast<int>(a_rows), ArrayToU64(a_cols));
             F2Matrix b(static_cast<int>(b_rows), ArrayToU64(b_cols));
             return U64ToArray(F2Matrix::Compose(a, b).cols());
           })
      .def("laypipe.f2_solve_left",
           [](int64_t b_rows, tvm::ffi::Array<int64_t> b_cols, int64_t a_rows,
              tvm::ffi::Array<int64_t> a_cols)
               -> tvm::ffi::Optional<tvm::ffi::Array<int64_t>> {
             F2Matrix b(static_cast<int>(b_rows), ArrayToU64(b_cols));
             F2Matrix a(static_cast<int>(a_rows), ArrayToU64(a_cols));
             auto sol = F2Matrix::SolveLeft(b, a);
             if (!sol.has_value()) {
               return std::nullopt;
             }
             return U64ToArray(sol->cols());
           })
      .def("laypipe.f2_nullspace",
           [](int64_t rows, tvm::ffi::Array<int64_t> cols)
               -> tvm::ffi::Array<int64_t> {
             F2Matrix m(static_cast<int>(rows), ArrayToU64(cols));
             return U64ToArray(m.NullspaceBasis());
           })
      .def("laypipe.f2_make_swizzle",
           [](int64_t num_bits, int64_t b_bits, int64_t m_base,
              int64_t s_shift) -> tvm::ffi::Array<int64_t> {
             return U64ToArray(
                 F2Matrix::MakeXorSwizzle(static_cast<int>(num_bits),
                                          static_cast<int>(b_bits),
                                          static_cast<int>(m_base),
                                          static_cast<int>(s_shift))
                     .cols());
           })
      .def("laypipe.f2_is_lower_atomic_identity",
           [](int64_t rows, tvm::ffi::Array<int64_t> cols,
              int64_t k) -> bool {
             F2Matrix m(static_cast<int>(rows), ArrayToU64(cols));
             return m.IsLowerAtomicIdentity(static_cast<int>(k));
           })
      .def("laypipe.f2_quotient_level",
           [](int64_t rows, tvm::ffi::Array<int64_t> cols,
              tvm::ffi::Array<int64_t> row_dims,
              tvm::ffi::Array<int64_t> col_dims,
              tvm::ffi::Array<tvm::ffi::String> names) -> tvm::ffi::String {
             F2Matrix m(static_cast<int>(rows), ArrayToU64(cols));
             std::vector<int> r_bits;
             std::vector<int> c_bits;
             std::vector<std::string> dim_names;
             for (int64_t v : row_dims) r_bits.push_back(static_cast<int>(v));
             for (int64_t v : col_dims) c_bits.push_back(static_cast<int>(v));
             for (const auto& s : names) dim_names.push_back(std::string(s));
             return tvm::ffi::String(m.QuotientLevel(r_bits, c_bits, dim_names));
           });
}

}  // namespace algebra
}  // namespace laypipe
