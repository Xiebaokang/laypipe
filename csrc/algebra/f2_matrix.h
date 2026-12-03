#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace laypipe {
namespace algebra {

/// Compact bitmask representation of an F2 linear layout matrix over GF(2).
/// Matrix shape is (num_rows x num_cols) with num_rows <= 64 and num_cols <= 64.
/// cols_[c] stores column c as a uint64_t bitmask where bit r is M[r, c].
class F2Matrix {
 public:
  F2Matrix() = default;
  F2Matrix(int num_rows, std::vector<uint64_t> cols)
      : num_rows_(num_rows), cols_(std::move(cols)) {}

  int num_rows() const { return num_rows_; }
  int num_cols() const { return static_cast<int>(cols_.size()); }
  const std::vector<uint64_t>& cols() const { return cols_; }

  bool GetBit(int r, int c) const;
  void SetBit(int r, int c, bool val);

  /// Computes y = M * x (mod 2), where x is a num_cols()-bit mask.
  uint64_t Apply(uint64_t x) const;

  bool IsZero() const;
  bool IsIdentity() const;

  /// Checks whether the lower k x k block is I_k and has zero cross-coupling
  /// with upper rows/columns (both lower x high and high x lower are 0).
  bool IsLowerAtomicIdentity(int k) const;

  F2Matrix Transpose() const;
  F2Matrix Submatrix(const std::vector<int>& row_indices,
                     const std::vector<int>& col_indices) const;

  int Rank() const { return RankU64(cols_); }
  std::vector<uint64_t> NullspaceBasis() const;
  std::optional<F2Matrix> Inverse() const;

  /// Identifies the outermost dimension (from back to front) whose mapping is
  /// not an uncoupled identity block, or returns "none" if T is exact identity.
  std::string QuotientLevel(const std::vector<int>& row_dim_bits,
                            const std::vector<int>& col_dim_bits,
                            const std::vector<std::string>& dim_names) const;

  static F2Matrix Identity(int n);
  static F2Matrix Zero(int num_rows, int num_cols);

  /// Constructs an invertible n x n XOR swizzle matrix S(B, M, S_shift):
  /// bits [M + S_shift, M + S_shift + B) are XORed into [M, M + B).
  /// Satisfies S * S = I_n.
  static F2Matrix MakeXorSwizzle(int num_bits, int b_bits, int m_base,
                                 int s_shift);

  /// Computes A * B (mod 2). Requires A.num_cols() == B.num_rows().
  static F2Matrix Compose(const F2Matrix& a, const F2Matrix& b);

  /// Solves B * X = A over GF(2). Returns canonical minimum-support X if
  /// consistent, or std::nullopt if unsolvable.
  static std::optional<F2Matrix> SolveLeft(const F2Matrix& b,
                                           const F2Matrix& a);

  /// Computes T = dst^{-1} * src satisfying dst * T = src when solvable.
  static std::optional<F2Matrix> InvertAndCompose(const F2Matrix& dst,
                                                  const F2Matrix& src) {
    return SolveLeft(dst, src);
  }

  /// Exact Gaussian elimination rank over GF(2) for bitmask column vectors.
  static int RankU64(const std::vector<uint64_t>& cols);

 private:
  int num_rows_ = 0;
  std::vector<uint64_t> cols_;
};

}  // namespace algebra
}  // namespace laypipe
