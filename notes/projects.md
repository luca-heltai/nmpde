# Final projects

## A paper and a numerical experiment

The final exam consists of a short oral presentation of your chosen project.
During the presentation, explain the mathematical result, show your
implementation, and discuss what your numerical experiment reveals.

Choose one result from a paper below. State its hypotheses, explain the step
in the argument that you want to test, and predict what you should measure.
Reuse a completed laboratory or write a separate one. Use one
reproducible table or figure with a control case to compare your observations
with your prediction. Identify any changes you
made to the element, mesh or data used in the paper.

### 1. Two pressure spaces on quadrilaterals

{cite:t}`BoffiGastaldi2002` study Stokes elements with continuous $Q_2$
velocity and discontinuous $P_1$ pressure. On each cell $K$, compare pressure
affine in physical coordinates $(x,y)$ with pressure affine in reference
coordinates $(\xi,\eta)$. Derive the condition under which the two spaces coincide.

| Pressure on each quadrilateral | deal.II 9.7.1 element | Local space |
| --- | --- | --- |
| Affine on the reference square | `FE_DGP<2>(1)` | $\operatorname{span}\{1,\xi,\eta\}$ pulled back to the physical cell by $F_K^{-1}$ |
| Affine on the physical cell | `FE_DGPNonparametric<2>(1)` | $\operatorname{span}\{1,x,y\}$ on $K$ |

The deal.II 9.7.1 documentation marks `FE_DGPNonparametric` as experimental
and warns against using it. For the physical-space projection, evaluate the
three basis functions $1$, $(x-x_K)/h_K$ and $(y-y_K)/h_K$ directly at
`fe_values.quadrature_point(q)`, with $(x_K,y_K)$ the cell centre and $h_K$
its diameter. This basis spans the same physical $P_1(K)$ and gives a simple
check: the local projection must reproduce both $x$ and $y$ on a trapezoid.

Project $p=x^2+y^2-2/3$ onto each space on the unit square. Each cell needs
only a $3\times3$ mass solve. Compare a Cartesian grid with a shape-regular
family of trapezoids whose distortion relative to $h$ persists under refinement.
For example, start afresh from an $N\times N$ grid for each $h=1/N$.
Move each vertex $(ih,jh)$ with $0<j<N$ vertically by $(-1)^{i+j}h/5$,
leaving the top and bottom rows fixed. Tabulate both $L^2$ errors and their
rates. This isolates the approximation
mechanism behind the paper's loss of one order. For a reproduction of the
coupled Stokes result, use the paper's mesh family and data, keep the same
velocity space in both runs, and compare the velocity and pressure rates
with the authors' results.

### 2. A residual estimator for Stokes

{cite:t}`Verfurth1989` derives two estimators for the MINI element. Study the
residual estimator and trace its three terms back to integration by parts and
the incompressibility equation. Adapt it to the Taylor–Hood solution from
[Lab 10](laboratories/lab-10.md), using the face integration from
[Lab 8](laboratories/lab-08-faces.md).

For the smooth Dirichlet test, take $\sigma_h=\varepsilon(u_h)-p_h I$ in
the normalization of Lab 10. Accumulate $h_K^2\|f+\operatorname{div}\sigma_h\|_{0,K}^2$,
$\|\operatorname{div}u_h\|_{0,K}^2$, and the interior traction jumps
$h_F\|[\sigma_h n_F]\|_{0,F}^2$, counting each interior face once.
Plot the ratio of the resulting estimator to
$(|u-u_h|_1^2+\|p-p_h\|_0^2)^{1/2}$ under refinement, with pressures of mean
zero. Report the three contributions separately and identify where the
choice of element enters the original reliability argument.

**Reproducing the paper with the triangular MINI.** On an affine triangle
$K$ with barycentric coordinates $\lambda_i$, the scalar velocity space is
$P_1(K)\oplus\operatorname{span}\{27\lambda_1\lambda_2\lambda_3\}$ and the
pressure is continuous $P_1$. In deal.II 9.7.1, start with

~~~cpp
FESystem<2> fe(FE_SimplexP_Bubbles<2>(2), 2, FE_SimplexP<2>(1), 1);
~~~

The degree-two velocity element spans $P_2$ plus the cubic cell bubble.
For each velocity component, use `AffineConstraints<double>` to set the
value at each edge midpoint to the average of its two endpoint values.
These three constraints force the quadratic part to equal its affine vertex
interpolant and leave the bubble free, giving exactly the four scalar MINI
degrees of freedom per triangle. The degree-one constructor
`FE_SimplexP_Bubbles<2>(1)` gives plain $P_1$. For the quadrilateral version
of the estimator experiment, use the Taylor–Hood pair from Lab 10.

### 3. The pressure mode behind the discrete inf–sup constant

{cite:t}`ChapelleBathe1993` turn stability into a numerical eigenvalue test.
Adapt their test to the Stokes matrices from Lab 10. Use the discrete divergence
$B$, the velocity $H^1$ seminorm matrix $A$ on homogeneous Dirichlet velocities,
and the pressure mass matrix $M_p$. Derive
$BA^{-1}B^Tq=\lambda M_pq$ on mean-zero pressures.

On a short sequence of square meshes, compare $Q_2/Q_1$ with $Q_1/Q_1$.
Use one of the eigensolvers enabled in your deal.II build to compute the
lowest eigenpairs of $(S,M_p)$, where $S=BA^{-1}B^T$.

- With ARPACK, use `ArpackSolver` in symmetric mode. Set a small negative
  shift $\sigma$, supply the inverse of $S-\sigma M_p$, and request the
  largest-magnitude eigenvalues of the transformed problem. These correspond
  to the lowest eigenvalues of the original problem, including zero.
- With PETSc and SLEPc, use `SLEPcWrappers::SolverKrylovSchur` with problem
  type `EPS_GHEP` and select the smallest real eigenvalues.

Count all null modes after removing the constant. An additional zero gives
$\beta_h=0$ on that mesh. Otherwise $\beta_h=\sqrt{\lambda_{\min}}$.
Check the residual $Sq-\lambda M_pq$ and plot a minimizing pressure alongside
the table.

### 4. A pressure mass matrix for the Stokes solver

{cite:t}`SilvesterWathen1994` relate block preconditioners to the spectrum of
the Stokes system. Apply their idea to the stable Taylor–Hood pair from Lab 10
at fixed viscosity. Use a basis of mean-zero pressures and homogeneous velocity
increments. Compare MINRES with and without the block diagonal preconditioner
whose blocks are the velocity stiffness matrix and the pressure mass matrix.

Use direct solves for the two blocks so that the experiment isolates the choice
of pressure block. Record iterations and the final relative residual at the
same true-residual tolerance on each mesh. Explain the behaviour using bounds
for the pressure Schur complement.

### 5. The marking fraction in adaptive refinement

{cite:t}`Doerfler1996` selects cells that carry a prescribed fraction $\theta$
of the **squared** estimator. Use [Lab 8](laboratories/lab-08-faces.md) and
the harmonic corner solution from [Lecture 6](lectures/lecture-06.md) on an
L-shaped domain. The explicit solution gives a reference for the energy error and has zero
volume forcing.

Vary $\theta$ while keeping the initial mesh, estimator and refinement rule
fixed. Plot $|u-u_h|_1$ against degrees of freedom, with uniform refinement as
a control. Record the marked fraction of the estimator and the number of cells
added after mesh closure. Use them to explain the cost of reaching a given error.

### 6. An error estimate for a sensor reading

{cite:t}`BeckerRannacher2001` weight the residual by a dual solution to
estimate the error in a quantity of interest. For the Poisson solver in [Lab 6](laboratories/lab-06.md), let $J(u)$ be the mean over a
fixed mesh-aligned square. Derive the dual load and the identity
$J(u)-J(u_h)=R_h(z)$ for the symmetric problem with exact Dirichlet data.

Use homogeneous Dirichlet data, choosing a smooth exact solution with zero
trace so that boundary approximation introduces no extra term. Compute the
dual first on the primal mesh and then on one uniformly refined mesh. Report
the signed true error, $R_h(z_h)$ and $R_h(z_{h/2})$. Explain the first
computed residual using Galerkin orthogonality.

### 7. Stress recovery in linear elasticity

{cite:t}`ZienkiewiczZhu1987` estimate the energy error using a recovered
stress. Start from the displacement solution in
[Lab 9](laboratories/lab-09-elasticity.md). On uniform meshes, recover a
continuous stress $\sigma^\star$ by projecting each component of the computed
stress $\sigma_h$ into the continuous $Q_1$ space. Use the compliance tensor
to measure the difference between the two stresses.

First use an affine displacement, whose constant stress must be reproduced.
Then choose a smooth non-affine manufactured displacement and compare the
recovery estimator with the exact energy error over a sequence of meshes.
State the recovery operator used when interpreting the estimator-to-error ratio.

### 8. The maximum angle in linear interpolation

{cite:t}`BabuskaAziz1976` study the dependence of interpolation estimates on
triangle geometry. Write a script for the nodal $P_1$ interpolant of $u=x^2$.
Use triangles with vertices $(-h,0),(h,0),(0,h^3)$ and compare them with
right triangles $(0,0),(2h,0),(0,h^3)$. Both families become thin.

Derive the two constant interpolant gradients by hand. Plot the ratio
$|u-I_Ku|_{1,K}/(h_K|u|_{2,K})$ against the maximum angle, where $h_K$ is
the diameter. Identify the gradient component responsible for any growth.

### 9. Scott–Zhang interpolation from edge moments

{cite:t}`ScottZhang1990` construct an interpolant using local averages. On a
small triangular $P_1$ mesh, assign an incident edge to each vertex, choosing
a boundary edge for boundary vertices. Invert the $2\times2$ edge mass matrix
to obtain the dual weight for each vertex. Implement the interpolation rule
from [Lecture 8](lectures/lecture-08.md).

Verify that it reproduces every basis function of the continuous $P_1$
space. Then interpolate $u=x(1-x)y(1-y)|x-1/3|$ on the unit square on meshes
with edges crossing the kink. Check the boundary coefficients and compare
the $H^1$ seminorm error with that of nodal interpolation. Relate the
observations to the regularity needed to define each operator.

### 10. Weak Dirichlet data and the Nitsche penalty

{cite:t}`Stenberg1995` connects stabilized boundary multipliers with Nitsche's
method. Derive the symmetric boundary terms for Poisson and add them to
the assembly in Lab 6, using the boundary quadrature from Lab 8. Keep the
boundary degrees of freedom and scale the penalty by $\gamma/h_F$ for $Q_1$.

For a fixed mesh, vary $\gamma$ and compute the smallest eigenvalue of the
symmetric stiffness matrix to locate loss of coercivity. Choose a value above
the observed threshold, repeat on finer meshes, and compare the energy error
with strongly imposed Dirichlet data for the same manufactured solution.
