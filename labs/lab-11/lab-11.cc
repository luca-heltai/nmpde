#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>

#include <deal.II/grid/grid_generator.h>

#include <iostream>
#include <string>

#include "dense.h"
#include "output.h"

namespace Lab11
{
  void
  assemble(const DoFHandler<1> &dofs,
           Matrix              &matrix,
           Matrix              &norm_matrix,
           Vec                 &rhs)
  {
    const auto        &fe = dofs.get_fe();
    FEValues<1>        values(fe,
                       QGauss<1>(3),
                       update_values | update_gradients | update_JxW_values);
    const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
    Matrix             local_matrix(dofs_per_cell, dofs_per_cell),
      local_norm(dofs_per_cell, dofs_per_cell);
    Vec                                  local_rhs(dofs_per_cell);
    std::vector<types::global_dof_index> indices(dofs_per_cell);

    for (const auto &cell : dofs.active_cell_iterators())
      {
        values.reinit(cell);
        local_matrix = 0;
        local_norm   = 0;
        local_rhs    = 0;
        for (const auto qp : values.quadrature_point_indices())
          for (const auto i : values.dof_indices())
            {
              const auto   v_i   = values[flux].value(i, qp);
              const double div_i = values[flux].divergence(i, qp);
              const double q_i   = values[pressure].value(i, qp);
              // TODO 4a: integrate the load against q_i.
              for (const auto j : values.dof_indices())
                {
                  const auto   u_j   = values[flux].value(j, qp);
                  const double div_j = values[flux].divergence(j, qp);
                  const double p_j   = values[pressure].value(j, qp);

                  // TODO 1: complete the mixed form and the product norm.
                  local_matrix(i, j) += (v_i * u_j) * values.JxW(qp);
                  local_norm(i, j) +=
                    (div_i * div_j + q_i * p_j) * values.JxW(qp);
                }
            }

        // All DoFs are free. Add the cell entries directly to the dense arrays.
        cell->get_dof_indices(indices);
        for (const auto i : values.dof_indices())
          {
            rhs[indices[i]] += local_rhs(i);
            for (const auto j : values.dof_indices())
              {
                matrix(indices[i], indices[j]) += local_matrix(i, j);
                norm_matrix(indices[i], indices[j]) += local_norm(i, j);
              }
          }
      }
  }

  // With component-wise numbering, K = [A B^T; B 0] and R = diag(G, M).
  struct System
  {
    System(const Matrix      &matrix,
           const Matrix      &norm_matrix,
           const unsigned int n,
           const unsigned int m)
      : A(n, n)
      , B(m, n)
      , G(n, n)
      , M(m, m)
    {
      for (unsigned int i = 0; i < n; ++i)
        for (unsigned int j = 0; j < n; ++j)
          {
            A(i, j) = matrix(i, j);
            G(i, j) = norm_matrix(i, j);
          }
      for (unsigned int i = 0; i < m; ++i)
        {
          for (unsigned int j = 0; j < n; ++j)
            B(i, j) = matrix(n + i, j);
          for (unsigned int j = 0; j < m; ++j)
            M(i, j) = norm_matrix(n + i, n + j);
        }
    }

    Matrix A, B, G, M;
  };

  Matrix
  schur(const System &s)
  {
    Matrix S(s.B.m(), s.B.m());
    // TODO 2: form S using copy_transposed, solve_columns and mmult.
    return S;
  }

  Matrix
  restrict_to_kernel(const Matrix &H, const Matrix &Z)
  {
    (void)H;
    Matrix reduced(Z.n(), Z.n());
    // TODO 3: form the restriction using mmult and Tmmult.
    return reduced;
  }

  void
  solve_mixed(const Matrix &matrix, const Vec &rhs, Vec &solution)
  {
    Vec residual(rhs);
    // TODO 4b: solve the mixed system and compute residual = K x - rhs.
    AssertThrow(solution.l2_norm() > 0 &&
                  residual.l2_norm() < 1e-10 * rhs.l2_norm(),
                ExcMessage("Check the mixed solve in TODO 4b."));
  }

  void
  experiment(const std::string      &name,
             const FiniteElement<1> &V,
             const FiniteElement<1> &Q,
             const unsigned int      N,
             const unsigned int      stage,
             const bool              print,
             Output                 &out)
  {
    Triangulation<1> mesh;
    GridGenerator::subdivided_hyper_cube(mesh, N);
    const FESystem<1> fe(V, 1, Q, 1);
    DoFHandler<1>     dofs(mesh);
    dofs.distribute_dofs(fe);
    DoFRenumbering::component_wise(dofs);
    const auto         sizes = DoFTools::count_dofs_per_fe_block(dofs);
    const unsigned int n = sizes[0], m = sizes[1];
    std::cout << name << " N=" << N << " n=" << n << " m=" << m;
    if (stage == 0)
      {
        std::cout << '\n';
        return;
      }

    Matrix matrix(n + m, n + m), norm_matrix(n + m, n + m);
    Vec    rhs(n + m);
    assemble(dofs, matrix, norm_matrix, rhs);
    const System s(matrix, norm_matrix, n, m);
    AssertThrow(s.A(0, 0) > 0 && s.G(0, 0) > 0 && s.M(0, 0) > 0 &&
                  s.B.frobenius_norm() > 0,
                ExcMessage("Complete TODO 1 before running stage 1."));
    AssertThrow(matrix.relative_symmetry_norm2() < 1e-12,
                ExcMessage("Check both coupling terms in TODO 1."));
    if (N == 4 && print)
      {
        std::cout << "\nA\n";
        s.A.print_formatted(std::cout, 4);
        std::cout << "G\n";
        s.G.print_formatted(std::cout, 4);
        std::cout << "B\n";
        s.B.print_formatted(std::cout, 4);
        std::cout << "M\n";
        s.M.print_formatted(std::cout, 4);
      }

    const Matrix       Z    = kernel(s.B);
    const unsigned int rank = n - Z.n();
    AssertThrow(Z.n() > 0, ExcMessage("The constant flux must be in ker B."));
    Matrix BZ(m, Z.n());
    s.B.mmult(BZ, Z);
    const double defect = BZ.frobenius_norm() / s.B.frobenius_norm();
    std::cout << " dim ker B=" << Z.n() << " dim ker B^T=" << m - rank;
    Results r(n, m);
    if (stage >= 2)
      {
        const Matrix S = schur(s);
        AssertThrow(S.frobenius_norm() > 0, ExcMessage("Complete TODO 2."));
        const auto first = smallest(S, s.M);
        r.pressure_mode  = first.mode;
        r.lambda         = first.value;
        Vec load(n);
        s.B.Tvmult(load, first.mode);
        r.bt_norm = load.l2_norm();
        // Confirm a numerical zero independently by the rank of B.
        if (rank < m)
          AssertThrow(std::abs(r.lambda) < 1e-10, ExcMessage("Check S and B."));
        else
          AssertThrow(r.lambda > 0,
                      ExcMessage("Expected a positive eigenvalue."));
        r.beta = (rank < m ? 0.0 : std::sqrt(r.lambda));
        std::cout << " beta=" << r.beta;
      }
    if (stage >= 3)
      {
        const Matrix AZ = restrict_to_kernel(s.A, Z);
        const Matrix GZ = restrict_to_kernel(s.G, Z);
        AssertThrow(GZ(0, 0) > 0, ExcMessage("Complete TODO 3."));
        const auto first = smallest(AZ, GZ);
        r.alpha          = first.value;
        Z.vmult(r.flux_mode, first.mode);
        std::cout << " alpha=" << r.alpha;
      }
    if (stage == 4)
      {
        if (rank < m)
          std::cout << " singular: solve skipped";
        else
          {
            AssertThrow(rhs.l2_norm() > 0, ExcMessage("Complete TODO 4a."));
            solve_mixed(matrix, rhs, r.solution);
            measure_errors(dofs, r);
            std::cout << " H1(u)=" << r.h1_u << " L2(p)=" << r.l2_p;
          }
      }
    std::cout << '\n';
    out.write(name, N, dofs, rank, defect, stage, r);
  }
} // namespace Lab11

int
main(int argc, char **argv)
{
  using namespace Lab11;
  try
    {
      AssertThrow(argc == 3, ExcMessage("Usage: lab-11 STAGE lab-11.prm"));
      const std::string stage_arg(argv[1]);
      AssertThrow(stage_arg.size() == 1 && stage_arg[0] >= '0' &&
                    stage_arg[0] <= '4',
                  ExcMessage("Choose stage 0, 1, 2, 3 or 4."));
      const unsigned int stage   = stage_arg[0] - '0';
      unsigned int       maximum = 64;
      bool               print   = false;
      ParameterHandler   prm;
      prm.add_parameter("Maximum cells",
                        maximum,
                        "",
                        Patterns::Selection("4|8|16|32|64"));
      prm.add_parameter("Print matrices on four cells", print);
      prm.parse_input(argv[2]);

      Output          out(stage);
      const FE_Q<1>   p1(1), p2(2);
      const FE_DGQ<1> d0(0), d1(1);
      for (unsigned int N = 4; N <= maximum; N *= 2)
        {
          experiment("P1-P1", p1, p1, N, stage, print, out);
          experiment("P1-D0", p1, d0, N, stage, print, out);
          experiment("P2-D0", p2, d0, N, stage, print, out);
          experiment("P2-D1", p2, d1, N, stage, print, out);
        }
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
  return 0;
}
