#pragma once

#include <deal.II/base/exceptions.h>

#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/vector.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace Lab11
{
  using namespace dealii;
  using Matrix = FullMatrix<double>;
  using Vec    = Vector<double>;

  // LAPACK overwrites its arguments. Keep the assembled matrices intact.
  inline Matrix
  kernel(const Matrix &B)
  {
    LAPACKFullMatrix<double> svd(B.m(), B.n());
    svd = B;
    svd.compute_svd();
    const double tolerance = std::max(B.m(), B.n()) *
                             std::numeric_limits<double>::epsilon() *
                             svd.singular_value(0);
    unsigned int rank = 0;
    while (rank < std::min(B.m(), B.n()) &&
           svd.singular_value(rank) > tolerance)
      ++rank;

    // Full V^T also contains the trailing right singular vectors of a wide B.
    const auto &vt = svd.get_svd_vt();
    Matrix      Z(B.n(), B.n() - rank);
    for (unsigned int j = 0; j < Z.n(); ++j)
      for (unsigned int i = 0; i < Z.m(); ++i)
        Z(i, j) = vt(rank + j, i);
    return Z;
  }

  struct Eigenpair
  {
    double value;
    Vec    mode;
  };

  // Return the smallest eigenpair of H x = lambda W x, with x^T W x = 1.
  inline Eigenpair
  smallest(const Matrix &H, const Matrix &W)
  {
    LAPACKFullMatrix<double> lhs(H.m()), rhs(W.m());
    lhs = H;
    rhs = W;
    std::vector<Vec> modes(1, Vec(H.m()));
    lhs.compute_generalized_eigenvalues_symmetric(rhs, modes);
    const double lambda = lhs.eigenvalue(0).real();
    Vec          residual(H.m()), mass(H.m());
    H.vmult(residual, modes[0]);
    W.vmult(mass, modes[0]);
    residual.add(-lambda, mass);
    const double scale =
      (H.frobenius_norm() + std::abs(lambda) * W.frobenius_norm()) *
      modes[0].l2_norm();
    AssertThrow(residual.l2_norm() <= 1e-10 * scale,
                ExcMessage("Check the symmetry of the reduced matrices."));
    return {lambda, modes[0]};
  }

  // Solve K X = R with one factorization and one solve per column.
  inline Matrix
  solve_columns(const Matrix &K, const Matrix &R)
  {
    LAPACKFullMatrix<double> lu(K.m());
    lu = K;
    lu.compute_lu_factorization();
    Matrix X(R.m(), R.n());
    Vec    column(R.m());
    for (unsigned int j = 0; j < R.n(); ++j)
      {
        for (unsigned int i = 0; i < R.m(); ++i)
          column[i] = R(i, j);
        lu.solve(column);
        for (unsigned int i = 0; i < R.m(); ++i)
          X(i, j) = column[i];
      }
    return X;
  }

  inline Vec
  solve(const Matrix &K, Vec rhs)
  {
    LAPACKFullMatrix<double> lu(K.m());
    lu = K;
    lu.compute_lu_factorization();
    lu.solve(rhs);
    return rhs;
  }
} // namespace Lab11
