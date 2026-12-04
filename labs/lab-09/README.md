# Lab 9 — From adaptive Poisson to linear elasticity

Start with the mixed Poisson problem on the unit square from
[Lab 8](lab-08-faces.md). The right edge has id 1 and carries Neumann
data. The other three edges have id 0 and carry the trace of the exact
solution. First use Kelly indicators to decide where to refine. Then use
the same boundary partition for an elastic solid. The unknown acquires
two displacement components, and the prescribed load on the right becomes
a traction vector.

## 1. Kelly indicators guide refinement of the Poisson mesh (25 minutes)

From the repository root, build the starter in the course environment.
Keep one directory per experiment so each run has its own error output and
ParaView time series.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target lab-09 --parallel 2

repo="$PWD"
lab="$repo/labs/lab-09"
exe="$repo/build/bin/lab-09"
runs="$(mktemp -d)"
cp "$exe" "$runs/poisson-original"
for case_name in patch m1 m8 m8-uniform vector elastic; do
  mkdir "$runs/$case_name"
  cp "$lab/poisson.prm" "$runs/$case_name/input.prm"
done
```

The parameter `Diffusion coefficient` sets the positive scalar $a(x,y)$ in
$-\nabla\cdot(a\nabla u)=f$. On the Neumann boundary, `Neumann data`
prescribes $g_N=a\nabla u\cdot n$. The square experiments below use $a=1$.

**A nonzero flux with zero jump residual.** Open `patch/input.prm` in your
run directory. For $u=x(1+y)$, calculate $-\Delta u$ and $\nabla u\cdot n$
on the right edge. Predict both the interior flux jumps and the boundary
mismatch $g_N-\nabla u_h\cdot n$. Then run

```bash
(cd "$runs/patch" && "$exe" input.prm)
```

The first grid has 16 cells and 25 DoFs. Since $u$ belongs to $Q_1$,
the global Kelly indicator should be below `1e-12` and the program should
stop before marking. In `Poisson::estimate()`, locate the map passed to
`KellyErrorEstimator<2>::estimate()`. Explain why it contains an entry for
boundary id 1 even though the expected mismatch is zero.

**A layer near the loaded edge.** Set $u=x^m y(1-y)$ in the copies of the
parameter file. Work out $f=-\Delta u$ and $g_N=\partial_xu(1,y)$ before
checking your expressions below. Sketch where you expect the largest
indicators for $m=8$.

| Run | `Exact solution` | `Right hand side` | `Neumann data` | `Refinement` |
| --- | --- | --- | --- | --- |
| `m1` | `x*y*(1-y)` | `2*x` | `y*(1-y)` | `dorfler` |
| `m8` | `x^8*y*(1-y)` | `2*x^8-56*x^6*y*(1-y)` | `8*y*(1-y)` | `dorfler` |
| `m8-uniform` | same as `m8` | same as `m8` | same as `m8` | `uniform` |

```bash
for case_name in m1 m8 m8-uniform; do
  (cd "$runs/$case_name" && "$exe" input.prm | tee run.log)
done
```

The starter combines the cell indicators as $K=(\sum_T K_T^2)^{1/2}$.
With `Norm = L2` and `Refinement fraction = 0.8`, the marked cells must
carry at least $0.8^2=0.64$ of $\sum_T K_T^2$ for the supplied unrestricted
mesh size and zero coarsening fraction. In `refine_mesh()`, find the call
that applies this [Dörfler criterion](../lectures/lecture-09.md). The Kelly
calculation uses jumps and Neumann mismatch. The forcing $f$ enters the
solve; the full residual estimator of Lab 8 also includes a volume term.

1. For `m1`, check that the first solve gives $K\approx0.0868$ and marks
   five cells. Open `m8/solution.pvd`, colour by `indicator` and use
   *Surface With Edges*. Compare the first indicator field and the next
   mesh with your sketch.
2. For each of the two `m8` runs, record the first row with
   $|u-u_h|_1<0.08$. Report the DoFs, the measured seminorm error, and $K$
   on that mesh. Which refinement rule reaches this accuracy with fewer DoFs?

```{figure} ../assets/lab-09/adaptive-poisson.png
:alt: The scalar solution is largest near the middle of the right edge, where the quadrilateral mesh is most refined.

Scalar Poisson solution $u_h$ for $m=8$ on the Dörfler mesh after three
refinements. Colour shows $u_h$ and the edges show the 55 active cells.
```

**The circular inclusion in step-6.** Run the supplied parameter file for
the unit disk with $Q_2$ elements, $f=1$, and homogeneous Dirichlet data.
The expression `if(x*x+y*y<0.25,20,1)` sets $a=20$ inside the disk of
radius $1/2$ and $a=1$ outside it.

```bash
mkdir -p "$runs/step-6"
(cd "$runs/step-6" && "$runs/poisson-original" "$lab/step-6.prm")
```

Open `solution.pvd` and locate the first refinements relative to the
circle of radius $1/2$. The tutorial uses `Kelly indicator = gradient`
and marks fixed fractions of the cell count. For a second run, copy the
file to a fresh directory, change only `Kelly indicator` to `flux`, and
compare the first indicator fields on the common mesh.
With `flux`, deal.II multiplies the normal-gradient jump by $a$ evaluated
at each face quadrature point. On a face separating two materials, a true
flux jump requires the two one-sided values of $a\nabla u_h\cdot n$.
See the [deal.II step-6 source](https://github.com/dealii/dealii/blob/v9.7.1/examples/step-6/step-6.cc).

## 2. Two Poisson components share one finite element system (35 minutes)

Edit `labs/lab-09/poisson-starter.cc` in your own checkout.
The scalar runs above are complete. For this checkpoint solve two uncoupled
Poisson equations with the same mesh and one global solution vector.
Use $u=(x,x)$, $f=(0,0)$ and the componentwise normal derivative $(1,1)$
on the right edge.

1. Include `<deal.II/fe/fe_system.h>`. In `run()`, replace the scalar
   element by `const FESystem<2> fe{FE_Q<2>(fe_degree), 2};`.
   Predict the number of local and global
   DoFs on the initial mesh. For one cell, use
   `fe.system_to_component_index(i)` to identify the component and the
   scalar basis index of each local shape function.
2. Construct the parsers for `exact_solution`, `forcing`, and `neumann_data`
   with two components. Keep `diffusion` scalar. Construct the
   error table as `ParsedConvergenceTable error_table{{"u", "u"}};` to
   combine the two components into one field. In the `Poisson` subsection of
   `vector/input.prm`, enter `x; x`, `0; 0`, and `1; 1` for the exact
   solution, forcing, and Neumann data. Use `Number of cycles = 1` and
   `Refinement = uniform`. Keep the existing vector of algebraic unknowns,
   Dirichlet interpolation, and constraint distribution.
3. In `assemble_system()` declare `FEValuesExtractors::Vector displacement(0)`.
   Use `values[displacement].gradient(i,q)` for the tensor
   $\nabla\varphi_i$. Assemble the Frobenius product
   $\nabla\varphi_i:\nabla\varphi_j$ with `scalar_product`. Shape
   functions belonging to different components give zero for this product.
   At each quadrature point read both components of the prescribed load
   with `function.value(x_q, c)`. Assemble $f\cdot\varphi_i$ in the cell
   and $g_N\cdot\varphi_i$ on face id 1. Use `face_values[displacement]`
   on that face and multiply by the corresponding `JxW(q)`.
4. For the vector runs, omit `estimate()` and its `Kelly` printout in
   `run()`, and omit the cell indicator in `output_solution()`. Register
   the two solution components with the same name `displacement` and the
   interpretation `DataComponentInterpretation::component_is_part_of_vector`.
   Keep the error table and VTU output.

```bash
cmake --build "$repo/build" --target lab-09 --parallel 2
(cd "$runs/vector" && "$exe" input.prm)
```

Check for eight DoFs per cell and 50 global DoFs. Both components should
reproduce $x$ on the first mesh. Expect $\|u-u_h\|_0<10^{-10}$ and
$|u-u_h|_1<10^{-6}$. The seminorm tolerance allows for the numerical
derivatives of the parsed exact solution.

```{figure} ../assets/lab-09/vector-poisson.png
:alt: The first component of the vector solution increases from zero on the left to one on the right, with the original four-by-four mesh visible.

First component of the vector Poisson solution on the original mesh.
Select the second component in ParaView to check that it has the same field.
```

## 3. Linear elasticity couples the components (60 minutes)

Keep the element, constraints, and load assembly from Exercise 2. For displacement
$u$, define $\varepsilon(u)=(\nabla u+\nabla u^{T})/2$ and
$\sigma(u)=2\mu\varepsilon(u)+\lambda(\nabla\cdot u)I$. The strong equation
is $-\nabla\cdot\sigma(u)=f$. Integration by parts with $v=0$ on the three
Dirichlet edges gives

$$
\int_\Omega \big[2\mu\,\varepsilon(u):\varepsilon(v)
             +\lambda(\nabla\cdot u)(\nabla\cdot v)\big]
=\int_\Omega f\cdot v+\int_{\Gamma_N}t\cdot v,
\qquad t=\sigma(u)n .
$$

1. On one cell and at one quadrature point, write down $\varepsilon(\varphi_i)$
   for a basis function of each component. Construct it from the gradient
   used in Exercise 2 and compare all entries with
   `values[displacement].symmetric_gradient(i,q)`. Compare its trace with
   `values[displacement].divergence(i,q)`.
2. Replace the vector Poisson matrix integrand by the two terms in the weak
   form. Preserve the factor $2\mu$ and the quadrature weight.
   Register `Mu` and `Lambda` as parameters in the `Poisson` subsection.
   Use $\mu=\lambda=1$ for the first run. Identify a pair of local basis
   functions from different components that can now couple.
3. Copy the vector parameter file with
   `cp "$runs/vector/input.prm" "$runs/elastic/input.prm"`.
   In its `Poisson` subsection add `set Mu = 1` and `set Lambda = 1`.
   Keep $u=(x,x)$ and $f=(0,0)$. Compute the stress tensor on paper, then
   replace the two components of `Neumann data` by $t=\sigma(u)(1,0)^T$.
   The face loop from Exercise 2 already integrates $t\cdot\varphi_i$.

```bash
cmake --build "$repo/build" --target lab-09 --parallel 2
(cd "$runs/elastic" && "$exe" input.prm)
```

Check both error norms against the tolerances of Exercise 2. Repeat with
$\lambda=2$ and $\mu=1$, updating the traction to preserve the same exact
displacement. Report which traction component changes and identify its
source in the constitutive law.

```{figure} ../assets/lab-09/elasticity.png
:alt: The elastic mesh tilts upward from left to right, and displacement magnitude increases toward the right edge.

Elastic displacement for $\mu=\lambda=1$. Colour shows $|u_h|$. The displayed
mesh uses `Warp By Vector` with scale factor $0.25$, so a point $x$ is shown
at $x+0.25u_h(x)$.
```

### Extensions for home

- **An unresolved Poisson load.** Use `"$runs/poisson-original"`, full
  Dirichlet data, one initial refinement and
  $u=\sin(2\pi x)\sin(\pi y)$. Derive $f$. On this $2\times2$ grid,
  examine the symmetry of the only interior basis function about $x=1/2$.
  Predict the discrete load, the Kelly indicator and the volume residual.
  Compare with the exact value of $|u|_1$.
- **A cantilever.** Clamp the left side of a rectangle. Apply a downward
  traction on the right and zero traction on the top and bottom. Assign
  distinct boundary ids to the three boundary conditions. Under uniform
  refinement, record the average vertical displacement of the loaded edge.
  Double the applied traction and use linearity to predict the new value.
