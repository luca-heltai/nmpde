#include <deal.II/base/function_parser.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/parsed_convergence_table.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <fstream>
#include <iostream>

using namespace dealii;

namespace
{
  const FEValuesExtractors::Vector velocity(0);
  const FEValuesExtractors::Scalar pressure(2);

  void assemble(const DoFHandler<2> &dofs,
                const AffineConstraints<double> &constraints,
                const Function<2> &force,
                const Function<2> &exact,
                SparseMatrix<double> &matrix,
                Vector<double> &rhs)
  {
    const auto &fe = dofs.get_fe();
    FEValues<2> values(fe, QGauss<2>(5),
                       update_values | update_gradients |
                         update_quadrature_points | update_JxW_values);
    const unsigned int n = fe.n_dofs_per_cell();
    FullMatrix<double> local_matrix(n, n);
    Vector<double> local_rhs(n);
    std::vector<types::global_dof_index> indices(n);

    for (const auto &cell : dofs.active_cell_iterators())
      {
        values.reinit(cell);
        local_matrix = 0;
        local_rhs = 0;
        for (const auto qp : values.quadrature_point_indices())
          {
            const auto &x = values.quadrature_point(qp);
            const Tensor<1, 2> f{{force.value(x, 0), force.value(x, 1)}};
            const double p_exact = exact.value(x, 2);
            for (const auto i : values.dof_indices())
              {
                const auto v_i = values[velocity].value(i, qp);
                const auto grad_i = values[velocity].gradient(i, qp);
                const double q_i = values[pressure].value(i, qp);
                // Starter load for vector Poisson and scalar L2 projection.
                local_rhs(i) += (f * v_i + p_exact * q_i) * values.JxW(qp);
                for (const auto j : values.dof_indices())
                  {
                    const auto grad_j = values[velocity].gradient(j, qp);
                    const double p_j = values[pressure].value(j, qp);
                    // Exercise 2: assemble the Stokes form here using the two views.
                    local_matrix(i, j) +=
                      (scalar_product(grad_i, grad_j) + q_i * p_j) *
                      values.JxW(qp);
                  }
              }
          }
        cell->get_dof_indices(indices);
        constraints.distribute_local_to_global(local_matrix, local_rhs, indices,
                                               matrix, rhs);
      }
  }

  void run(const std::string &filename)
  {
    ParameterHandler prm;
    unsigned int cycles = 3;
    std::string exact_expression, force_expression;
    prm.add_parameter("Cycles", cycles, "", Patterns::Integer(1, 6));
    prm.add_parameter("Exact velocity and pressure", exact_expression);
    prm.add_parameter("Velocity load", force_expression);
    prm.parse_input(filename);
    FunctionParser<2> exact(3), force(2);
    const std::map<std::string, double> constants{{"pi", numbers::PI}};
    exact.initialize("x,y", exact_expression, constants);
    force.initialize("x,y", force_expression, constants);

    Triangulation<2> mesh;
    GridGenerator::hyper_cube(mesh);
    mesh.refine_global(2);
    const FESystem<2> fe(FE_Q<2>(2), 2, FE_Q<2>(1), 1);
    DoFHandler<2> dofs(mesh);
    ParsedConvergenceTable errors({"u", "u", "p"},
                                  {{VectorTools::H1_seminorm}, {VectorTools::L2_norm}});

    for (unsigned int cycle = 0; cycle < cycles; ++cycle)
      {
        if (cycle > 0)
          mesh.refine_global(1);
        dofs.distribute_dofs(fe);
        const auto pressure_dofs =
          DoFTools::extract_dofs(dofs, fe.component_mask(pressure));
        AffineConstraints<double> constraints;
        VectorTools::interpolate_boundary_values(dofs, 0, exact, constraints,
                                                 fe.component_mask(velocity));
        // Exercise 2: select one pressure DoF as the temporary pressure gauge.
        constraints.close();

        DynamicSparsityPattern dsp(dofs.n_dofs());
        DoFTools::make_sparsity_pattern(dofs, dsp, constraints);
        SparsityPattern sparsity;
        sparsity.copy_from(dsp);
        SparseMatrix<double> matrix(sparsity);
        Vector<double> rhs(dofs.n_dofs()), solution(dofs.n_dofs());
        assemble(dofs, constraints, force, exact, matrix, rhs);
        SparseDirectUMFPACK solver;
        solver.initialize(matrix);
        solver.vmult(solution, rhs);
        constraints.distribute(solution);

        const double mean = VectorTools::compute_mean_value(dofs, QGauss<2>(3),
                                                            solution, 2);
        for (const auto i : pressure_dofs)
          solution[i] -= mean;
        const double normalized_mean =
          VectorTools::compute_mean_value(dofs, QGauss<2>(3), solution, 2);
        std::cout << "cells=" << mesh.n_active_cells()
                  << " velocity_dofs=" << dofs.n_dofs() - pressure_dofs.n_elements()
                  << " pressure_dofs=" << pressure_dofs.n_elements()
                  << " mean(p_h)=" << normalized_mean << '\n';
        errors.error_from_exact(dofs, solution, exact);

        DataOut<2> out;
        out.attach_dof_handler(dofs);
        out.add_data_vector(solution, {"velocity", "velocity", "pressure"},
                            DataOut<2>::type_dof_data,
                            {DataComponentInterpretation::component_is_part_of_vector,
                             DataComponentInterpretation::component_is_part_of_vector,
                             DataComponentInterpretation::component_is_scalar});
        out.build_patches(2);
        std::ofstream file("solution-" + std::to_string(cycle) + ".vtu");
        out.write_vtu(file);
      }
    errors.output_table(std::cout);
  }
}

int main(int argc, char **argv)
{
  try
    {
      AssertThrow(argc == 2, ExcMessage("Usage: lab-10 input.prm"));
      run(argv[1]);
    }
  catch (const std::exception &exception)
    {
      std::cerr << exception.what() << '\n';
      return 1;
    }
  return 0;
}
