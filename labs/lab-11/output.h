#pragma once

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_values.h>

#include <fstream>
#include <iomanip>
#include <string>

#include "dense.h"

namespace Lab11
{
  inline const FEValuesExtractors::Vector flux(0);
  inline const FEValuesExtractors::Scalar pressure(1);

  struct Results
  {
    Results(unsigned int n, unsigned int m)
      : flux_mode(n)
      , pressure_mode(m)
      , solution(n + m)
    {}
    static constexpr double missing = std::numeric_limits<double>::quiet_NaN();
    Vec                     flux_mode, pressure_mode, solution;
    double lambda = missing, beta = missing, bt_norm = missing, alpha = missing;
    double l2_u = missing, h1_u = missing, l2_p = missing;
  };

  inline void
  measure_errors(const DoFHandler<1> &dofs, Results &r)
  {
    const QGauss<1>           rule(3);
    FEValues<1>               values(dofs.get_fe(),
                       rule,
                       update_values | update_gradients |
                         update_quadrature_points | update_JxW_values);
    std::vector<Tensor<1, 1>> u(rule.size());
    std::vector<double>       p(rule.size()), du(rule.size());
    double                    eu = 0, ep = 0, ed = 0;
    for (const auto &cell : dofs.active_cell_iterators())
      {
        values.reinit(cell);
        values[flux].get_function_values(r.solution, u);
        values[flux].get_function_divergences(r.solution, du);
        values[pressure].get_function_values(r.solution, p);
        for (const auto k : values.quadrature_point_indices())
          {
            const double x = values.quadrature_point(k)[0];
            eu += std::pow(u[k][0] - (1 - 2 * x), 2) * values.JxW(k);
            ed += std::pow(du[k] + 2, 2) * values.JxW(k);
            ep += std::pow(p[k] - x * (1 - x), 2) * values.JxW(k);
          }
      }
    r.l2_u = std::sqrt(eu);
    r.h1_u = std::sqrt(eu + ed);
    r.l2_p = std::sqrt(ep);
  }

  struct Output
  {
    std::ofstream table, samples;

    explicit Output(const unsigned int stage)
    {
      if (stage == 0)
        return;
      table.exceptions(std::ios::failbit | std::ios::badbit);
      table.open("summary.csv");
      table
        << std::setprecision(16)
        << "pair,N,n,m,ker_B,ker_BT,BZ_relative,lambda,beta,BTq,alpha,L2_u,H1_u,L2_p\n";
      if (stage >= 2)
        {
          samples.exceptions(std::ios::failbit | std::ios::badbit);
          samples.open("samples.csv");
          samples << std::setprecision(16)
                  << "pair,N,cell,x,q_mode,z_mode,u,p\n";
        }
    }

    void
    write(const std::string   &name,
          const unsigned int   N,
          const DoFHandler<1> &dofs,
          const unsigned int   rank,
          const double         defect,
          const unsigned int   stage,
          const Results       &r)
    {
      const unsigned int n = r.flux_mode.size(), m = r.pressure_mode.size();
      table << name << ',' << N << ',' << n << ',' << m << ',' << n - rank
            << ',' << m - rank << ',' << defect << ',' << r.lambda << ','
            << r.beta << ',' << r.bt_norm << ',' << r.alpha << ',' << r.l2_u
            << ',' << r.h1_u << ',' << r.l2_p << '\n';
      if (stage < 2)
        return;

      // Combine the two independent modes for evaluation with the extractors.
      Vec modes(n + m);
      for (unsigned int i = 0; i < n; ++i)
        modes[i] = r.flux_mode[i];
      for (unsigned int i = 0; i < m; ++i)
        modes[n + i] = r.pressure_mode[i];

      // Sample each cell separately to keep both traces at a DG interface.
      const QIterated<1>        rule(QTrapezoid<1>(), 8);
      FEValues<1>               values(dofs.get_fe(),
                         rule,
                         update_values | update_quadrature_points);
      std::vector<Tensor<1, 1>> zm(rule.size()), u(rule.size());
      std::vector<double>       qm(rule.size()), p(rule.size());
      const bool                solved = (stage == 4 && rank == m);
      for (const auto &cell : dofs.active_cell_iterators())
        {
          values.reinit(cell);
          values[pressure].get_function_values(modes, qm);
          if (stage >= 3)
            values[flux].get_function_values(modes, zm);
          if (solved)
            {
              values[flux].get_function_values(r.solution, u);
              values[pressure].get_function_values(r.solution, p);
            }
          for (const auto k : values.quadrature_point_indices())
            samples << name << ',' << N << ',' << cell->active_cell_index()
                    << ',' << values.quadrature_point(k)[0] << ',' << qm[k]
                    << ',' << (stage >= 3 ? zm[k][0] : Results::missing) << ','
                    << (solved ? u[k][0] : Results::missing) << ','
                    << (solved ? p[k] : Results::missing) << '\n';
        }
    }
  };
} // namespace Lab11
