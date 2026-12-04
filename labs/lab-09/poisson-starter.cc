#include <deal.II/base/function.h>
#include <deal.II/base/function_parser.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/parsed_convergence_table.h>
#include <deal.II/base/patterns.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/error_estimator.h>
#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace dealii;

constexpr types::boundary_id dirichlet_id = 0;
constexpr types::boundary_id neumann_id   = 1;

class Poisson
{
public:
  explicit Poisson(const std::string &parameter_file);
  void
  run();


private:
  void
  setup_system(const FiniteElement<2> &fe);
  void
  assemble_system();
  void
  solve();
  void
  estimate();
  bool
  refine_mesh();
  void
  output_solution(unsigned int cycle) const;

  unsigned int           initial_refinement  = 2;
  unsigned int           n_cycles            = 4;
  std::string            domain              = "square";
  unsigned int           fe_degree           = 1;
  unsigned int           quadrature_points   = 0;
  std::string            linear_solver       = "cg";
  std::string            kelly_indicator     = "flux";
  std::string            refinement          = "dorfler";
  bool                   mixed_boundary      = false;
  double                 refinement_fraction = 0.8;
  double                 coarsening_fraction = 0.;
  unsigned int           max_cells           = 0;
  std::string            marking_norm        = "L2";
  double                 kelly_tolerance     = 1e-12;
  FunctionParser<2>      exact_solution;
  FunctionParser<2>      forcing;
  FunctionParser<2>      neumann_data;
  FunctionParser<2>      diffusion;
  ParsedConvergenceTable error_table;

  Triangulation<2>          triangulation;
  DoFHandler<2>             dof_handler{triangulation};
  AffineConstraints<double> constraints;
  SparsityPattern           sparsity_pattern;
  SparseMatrix<double>      system_matrix;
  Vector<double>            solution;
  Vector<double>            system_rhs;
  Vector<float>             estimator;
};

Poisson::Poisson(const std::string &parameter_file)
{
  ParameterHandler prm;
  std::string      exact_expression   = "x + 2*y + sin(pi*x)*sin(pi*y)";
  std::string      forcing_expression = "2*pi^2*sin(pi*x)*sin(pi*y)";

  std::string neumann_expression   = "0";
  std::string diffusion_expression = "1";

  prm.enter_subsection("Poisson");
  prm.add_parameter("Initial refinement", initial_refinement);
  prm.add_parameter("Domain", domain, "", Patterns::Selection("square|disk"));
  prm.add_parameter("Finite element degree",
                    fe_degree,
                    "",
                    Patterns::Integer(1));
  prm.add_parameter("Cell quadrature points", quadrature_points);
  prm.add_parameter("Linear solver",
                    linear_solver,
                    "CG with absolute tolerance 1e-12, or step-6 CG with SSOR "
                    "and relative tolerance 1e-6.",
                    Patterns::Selection("cg|cg-ssor"));
  prm.add_parameter("Diffusion coefficient", diffusion_expression);
  prm.add_parameter("Kelly indicator",
                    kelly_indicator,
                    "",
                    Patterns::Selection("flux|gradient"));
  prm.add_parameter("Number of cycles", n_cycles, "", Patterns::Integer(1));
  prm.add_parameter("Exact solution", exact_expression);
  prm.add_parameter("Right hand side", forcing_expression);
  prm.add_parameter("Refinement",
                    refinement,
                    "",
                    Patterns::Selection("uniform|dorfler|step-6"));
  prm.add_parameter("Mixed boundary", mixed_boundary);
  prm.add_parameter("Neumann data", neumann_expression);
  prm.add_parameter("Kelly stopping tolerance",
                    kelly_tolerance,
                    "",
                    Patterns::Double(0));
  prm.leave_subsection();

  prm.enter_subsection("Dorfler marking");
  prm.add_parameter("Refinement fraction",
                    refinement_fraction,
                    "",
                    Patterns::Double(0, 1));
  prm.add_parameter("Coarsening fraction",
                    coarsening_fraction,
                    "",
                    Patterns::Double(0, 1));
  prm.add_parameter("Maximum active cells", max_cells);
  prm.add_parameter("Norm", marking_norm, "", Patterns::Selection("L1|L2"));
  prm.leave_subsection();
  prm.enter_subsection("Convergence table");
  error_table.add_parameters(prm);
  prm.leave_subsection();
  prm.parse_input(parameter_file);
  AssertThrow(
    !mixed_boundary || domain == "square",
    ExcMessage(
      "The mixed boundary case uses the right edge of the unit square."));
  AssertThrow(
    refinement_fraction + coarsening_fraction <= 1.0,
    ExcMessage(
      "The refinement and coarsening fractions must sum to at most one."));

  const std::map<std::string, double> constants{{"pi", numbers::PI}};
  exact_solution.initialize("x,y", exact_expression, constants);
  forcing.initialize("x,y", forcing_expression, constants);
  neumann_data.initialize("x,y", neumann_expression, constants);
  diffusion.initialize("x,y", diffusion_expression, constants);
}

void
Poisson::setup_system(const FiniteElement<2> &fe)
{
  dof_handler.distribute_dofs(fe);
  const auto n_dofs = dof_handler.n_dofs();

  constraints.clear();
  DoFTools::make_hanging_node_constraints(dof_handler, constraints);
  VectorTools::interpolate_boundary_values(dof_handler,
                                           dirichlet_id,
                                           exact_solution,
                                           constraints);
  constraints.close();

  DynamicSparsityPattern dynamic_pattern(n_dofs);
  DoFTools::make_sparsity_pattern(dof_handler, dynamic_pattern, constraints);
  system_matrix.clear();
  sparsity_pattern.copy_from(dynamic_pattern);
  system_matrix.reinit(sparsity_pattern);
  solution.reinit(n_dofs);
  system_rhs.reinit(n_dofs);
  estimator.reinit(triangulation.n_active_cells());
}

void
Poisson::assemble_system()
{
  const auto     &fe = dof_handler.get_fe();
  const QGauss<2> quadrature(quadrature_points == 0 ? fe.degree + 3 :
                                                      quadrature_points);
  const QGauss<1> face_quadrature(fe.degree + 3);

  FEValues<2>     values(fe,
                     quadrature,
                     update_values | update_gradients |
                       update_quadrature_points | update_JxW_values);
  FEFaceValues<2> face_values(fe,
                              face_quadrature,
                              update_values | update_quadrature_points |
                                update_JxW_values);

  const unsigned int                   n_local = fe.n_dofs_per_cell();
  FullMatrix<double>                   cell_matrix(n_local, n_local);
  Vector<double>                       cell_rhs(n_local);
  std::vector<types::global_dof_index> indices(n_local);

  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      values.reinit(cell);
      cell_matrix = 0.;
      cell_rhs    = 0.;
      for (const auto q : values.quadrature_point_indices())
        {
          const double f = forcing.value(values.quadrature_point(q));
          const double a = diffusion.value(values.quadrature_point(q));
          AssertThrow(
            std::isfinite(a) && a > 0.,
            ExcMessage(
              "The diffusion coefficient must be finite and positive."));
          for (const auto i : values.dof_indices())
            {
              cell_rhs(i) += f * values.shape_value(i, q) * values.JxW(q);
              for (const auto j : values.dof_indices())
                cell_matrix(i, j) += a * values.shape_grad(i, q) *
                                     values.shape_grad(j, q) * values.JxW(q);
            }
        }

      for (unsigned int f = 0; f < cell->n_faces(); ++f)
        if (cell->face(f)->at_boundary() &&
            cell->face(f)->boundary_id() == neumann_id)
          {
            face_values.reinit(cell, f);
            for (const auto q : face_values.quadrature_point_indices())
              {
                const double g =
                  neumann_data.value(face_values.quadrature_point(q));
                for (const auto i : face_values.dof_indices())
                  {
                    cell_rhs(i) +=
                      g * face_values.shape_value(i, q) * face_values.JxW(q);
                  }
              }
          }


      cell->get_dof_indices(indices);
      constraints.distribute_local_to_global(
        cell_matrix, cell_rhs, indices, system_matrix, system_rhs, true);
    }
}

void
Poisson::solve()
{
  const bool    use_ssor = (linear_solver == "cg-ssor");
  SolverControl control(use_ssor ? 1000 : 4000,
                        use_ssor ? 1e-6 * system_rhs.l2_norm() : 1e-12);
  SolverCG<Vector<double>> solver(control);
  if (use_ssor)
    {
      PreconditionSSOR<SparseMatrix<double>> preconditioner;
      preconditioner.initialize(system_matrix, 1.2);
      solver.solve(system_matrix, solution, system_rhs, preconditioner);
    }
  else
    solver.solve(system_matrix, solution, system_rhs, PreconditionIdentity());
  constraints.distribute(solution);
}

void
Poisson::estimate()
{
  const ScalarFunctionFromFunctionObject<2> normal_derivative(
    [&](const Point<2> &p) {
      return neumann_data.value(p) / diffusion.value(p);
    });
  std::map<types::boundary_id, const Function<2> *> neumann_boundary;
  if (mixed_boundary)
    {
      if (kelly_indicator == "flux")
        neumann_boundary.emplace(neumann_id, &neumann_data);
      else
        neumann_boundary.emplace(neumann_id, &normal_derivative);
    }
  KellyErrorEstimator<2>::estimate(dof_handler,
                                   QGauss<1>(dof_handler.get_fe().degree + 1),
                                   neumann_boundary,
                                   solution,
                                   estimator,
                                   ComponentMask(),
                                   kelly_indicator == "flux" ? &diffusion :
                                                               nullptr);
}

bool
Poisson::refine_mesh()
{
  if (refinement == "uniform")
    {
      triangulation.refine_global(1);
      return true;
    }

  if (estimator.l2_norm() <= kelly_tolerance)
    {
      std::cout << "Kelly stopping tolerance reached. No cells marked.\n";
      return false;
    }

  if (refinement == "step-6")
    GridRefinement::refine_and_coarsen_fixed_number(triangulation,
                                                    estimator,
                                                    0.30,
                                                    0.03);
  else
    {
      const auto norm =
        marking_norm == "L2" ? VectorTools::L2_norm : VectorTools::L1_norm;
      const auto cell_limit =
        max_cells == 0 ? std::numeric_limits<unsigned int>::max() : max_cells;
      GridRefinement::refine_and_coarsen_fixed_fraction(triangulation,
                                                        estimator,
                                                        refinement_fraction,
                                                        coarsening_fraction,
                                                        cell_limit,
                                                        norm);
    }
  unsigned int refine_count  = 0;
  unsigned int coarsen_count = 0;
  for (const auto &cell : triangulation.active_cell_iterators())
    {
      refine_count +=
        cell->refine_flag_set() != RefinementCase<2>::no_refinement;
      coarsen_count += cell->coarsen_flag_set();
    }
  std::cout << "Marked for refinement: " << refine_count
            << ", coarsening: " << coarsen_count << '\n';
  if (refine_count == 0 && coarsen_count == 0)
    return false;
  triangulation.execute_coarsening_and_refinement();
  return true;
}

void
Poisson::output_solution(unsigned int cycle) const
{
  DataOut<2> data_out;
  data_out.attach_dof_handler(dof_handler);

  data_out.add_data_vector(solution, "solution");
  data_out.add_data_vector(estimator, "indicator", DataOut<2>::type_cell_data);
  data_out.build_patches();

  std::string   fname = "solution" + std::to_string(cycle) + ".vtu";
  std::ofstream output_file(fname);
  data_out.write_vtu(output_file);

  std::ofstream                                      pvd_record("solution.pvd");
  static std::vector<std::pair<double, std::string>> times_and_names;
  times_and_names.push_back(std::make_pair(static_cast<double>(cycle), fname));

  DataOutBase::write_pvd_record(pvd_record, times_and_names);
}

void
Poisson::run()
{
  const FE_Q<2> fe(fe_degree);
  if (domain == "disk")
    GridGenerator::hyper_ball(triangulation);
  else
    GridGenerator::hyper_cube(triangulation, 0., 1.);
  if (mixed_boundary)
    for (const auto &face : triangulation.begin_active()->face_iterators())
      if (face->at_boundary() && face->center()[0] == 1.)
        face->set_boundary_id(neumann_id);
  triangulation.refine_global(initial_refinement);

  for (unsigned int cycle = 0; cycle < n_cycles; ++cycle)
    {
      setup_system(fe);
      assemble_system();
      solve();
      error_table.error_from_exact(dof_handler, solution, exact_solution);
      estimate();
      std::cout << "Cycle " << cycle << ", cells "
                << triangulation.n_active_cells() << ", DoFs "
                << dof_handler.n_dofs() << ", Kelly = " << estimator.l2_norm()
                << '\n';
      output_solution(cycle);
      if (cycle + 1 < n_cycles && !refine_mesh())
        break;
    }

  error_table.output_table(std::cout);
}

int
main(int argc, char **argv)
{
  if (argc != 2)
    {
      std::cerr << "Usage: lab-09 path/to/poisson.prm\n";
      return 1;
    }

  try
    {
      Poisson problem(argv[1]);
      problem.run();
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
