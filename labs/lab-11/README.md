# Lab 11 — Stability of mixed finite elements in one dimension

The exact flux in this experiment is a linear function. Every flux space
below contains it. Predict which pairs recover it, then use the two
Babuška–Brezzi constants to explain the computed solutions.

## 1. The derivative couples two finite element spaces

Use the convention of [Lecture 11](../../notes/lectures/lecture-11.md), Section 5.
On $(0,1)$ take $V=H^1(0,1)$, $Q=L^2(0,1)$ and

$$
a(u,v)=\int_0^1 uv\,dx,\qquad b(v,q)=\int_0^1 v'q\,dx .
$$

The flux has **two free endpoints**. Its norm is the full $H^1$ norm.
The multiplier space includes constants. On a uniform mesh of $N$ cells
let $P_k^c$ denote continuous piecewise polynomials of degree at most $k$
and $P_k^d$ the corresponding space without continuity constraints.

**Predict the dimensions.** Let $n=\dim V_h$, $m=\dim Q_h$ and
$B_{ij}=b(\varphi_j,\psi_i)$ for flux basis functions $\varphi_j$ and
multiplier basis functions $\psi_i$. Copy the table and fill in the
entries as functions of $N$ before running the code.

| Run | Flux | Multiplier | $n$ | $m$ | $\dim\ker B$ | $\dim\ker B^\top$ |
| --- | --- | --- | --- | --- | --- | --- |
| `P1-P1` | $P_1^c$ | $P_1^c$ | | | | |
| `P1-D0` | $P_1^c$ | $P_0^d$ | | | | |
| `P2-D0` | $P_2^c$ | $P_0^d$ | | | | |
| `P2-D1` | $P_2^c$ | $P_1^d$ | | | | |

**Start from the repository root** in the course deal.II environment.
The driver in `labs/lab-11/lab-11.cc` runs all four pairs. Stage 0 works
before any edits. Each later stage includes the preceding exercises.
Use the same shell for the commands below.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target lab-11 --parallel 2
repo="$PWD"
exe="$repo/build/bin/lab-11"
lab="$repo/labs/lab-11"
runs="$(mktemp -d)"
cp "$lab/lab-11.prm" "$runs/input.prm"
echo "$runs"
run_stage() {
  mkdir -p "$runs/stage-$1"
  (cd "$runs/stage-$1" && "$exe" "$1" "$runs/input.prm")
}
run_stage 0
```

The first line should give `P1-P1 N=4 n=5 m=5`. For the first exercise
set `Maximum cells = 4` and `Print matrices on four cells = true` in
`$runs/input.prm`. Work in the marked functions of `lab-11.cc`.
Rebuild after every edit.

### Component-wise numbering groups the unknowns

As in Lab 10, one `FESystem` and one `DoFHandler` describe the two
fields. In `experiment`, `V` and `Q` are the scalar elements selected
for the current pair.

```cpp
const FESystem<1> fe(V, 1, Q, 1);
DoFHandler<1> dofs(mesh);
dofs.distribute_dofs(fe);
DoFRenumbering::component_wise(dofs);
const auto sizes = DoFTools::count_dofs_per_fe_block(dofs);
```

`distribute_dofs` assigns a global index to every unknown.
`component_wise` permutes those indices so that the $n$ flux unknowns
come first and the $m$ pressure unknowns follow. Here each component
forms one block, so `sizes[0]` is $n$ and `sizes[1]` is $m$. Renumber
before storing global indices or assembling matrices and vectors.

For `P1-D0` on four cells, label each global index by its field. The
driver with deal.II 9.7.1 gives the following ordering.

```text
Global index        0 1 2 3 4 5 6 7 8
After distribution  U U P U P U P U P
After renumbering   U U U U U P P P P
```

The local shape functions keep their original order. On the first
cell, the two endpoint fluxes and the cell pressure now have global
indices `{0, 1, 5}`. On the second cell they have `{1, 2, 6}`.
Check this by printing `indices` after `cell->get_dof_indices(indices)`.

### Extractors select the two fields of a mixed shape function

The two extractors in `output.h` are shared by assembly and evaluation.

```cpp
const FEValuesExtractors::Vector flux(0);
const FEValuesExtractors::Scalar pressure(1);
```

In one dimension the vector has one entry and its divergence is its
derivative. For the same local test index `i`, the starter reads

```cpp
const auto   v_i   = values[flux].value(i, qp);
const double div_i = values[flux].divergence(i, qp);
const double q_i   = values[pressure].value(i, qp);
```

For a flux shape function, `q_i` vanishes. For a pressure shape
function, `v_i` and `div_i` vanish. The trial index `j` works the same
way. Loop over **all** local indices for both rows and columns. The
extractors select the contributions to each block automatically.

### Exercise 1. Assembly of two dense matrices

Complete `TODO 1` in `assemble`. The four blocks needed for stability are

$$
\begin{aligned}
A_{ij}&=\int_0^1\varphi_i\varphi_j\,dx,&
G_{ij}&=A_{ij}+\int_0^1\varphi_i'\varphi_j'\,dx,\\
B_{ij}&=\int_0^1\psi_i\varphi_j'\,dx,&
M_{ij}&=\int_0^1\psi_i\psi_j\,dx .
\end{aligned}
$$

The starter stores two global `FullMatrix<double>` objects of size
$(n+m)\times(n+m)$. All entries start at zero. These small dense
matrices need no sparsity pattern.

$$
K=\begin{pmatrix}A&B^\top\\B&0\end{pmatrix},
\qquad R=\begin{pmatrix}G&0\\0&M\end{pmatrix}.
$$

**On each cell**, `values.reinit(cell)` prepares the shape functions
and the driver clears `local_matrix`, `local_norm` and `local_rhs`.
For test $(v_i,q_i)$ and trial $(u_j,p_j)$, complete the two local
integrands using the following table.

| Local entry | Terms to integrate |
| --- | --- |
| `local_matrix(i, j)` for $K$ | $v_i u_j + v_i' p_j + q_i u_j'$ |
| `local_norm(i, j)` for $R$ | $v_i u_j + v_i' u_j' + q_i p_j$ |

For example, the starter already accumulates the flux mass term in $K$.

```cpp
local_matrix(i, j) += (v_i * u_j) * values.JxW(qp);
```

Extend this expression with both coupling terms. Complete the product
norm in the next line. `div_i` and `div_j` already contain the inverse
Jacobian. Multiply each integrand by `values.JxW(qp)` once. Explain why
three Gauss points suffice for every pair. Leave `local_rhs` for Exercise 4.

**After quadrature**, the starter adds each local entry to its global
position. All degrees of freedom are free in this problem, so the
local-to-global operation from Lab 10 reduces to direct addition.

```cpp
cell->get_dof_indices(indices);
for (const auto i : values.dof_indices())
  for (const auto j : values.dof_indices())
    {
      matrix(indices[i], indices[j]) += local_matrix(i, j);
      norm_matrix(indices[i], indices[j]) += local_norm(i, j);
    }
```

For `P1-D0` the first two cells both contribute to `matrix(1, 1)`.
Each adds $h/3$, giving $2h/3=1/6$ on four cells. Using `=` here
would overwrite the contribution from the first cell.

**After assembly**, `System` copies the blocks for the eigenvalue
problems. The first pressure row is global row `n`. For example,
`B(0, 1)` is `matrix(n, 1)`. The indices returned by
`get_dof_indices` already include this offset. Apply it only when
converting a block index to a global index.

```bash
cmake --build build --target lab-11 --parallel 2
run_stage 1
```

For `P1-D0` compute one row of $B$ by hand using the fundamental theorem
of calculus. Identify the corresponding columns in the printed matrix.
Check $B\mathbf 1=0$ and $BX=M\mathbf 1$, where $X$ represents $x$ in
the flux basis. The latter check detects a sign error. Compare the
measured nullities in `summary.csv` with your table.

## 2. A pressure mode measures the inf–sup constant

**Exercise 2.** For fixed pressure coefficients $P$, determine the Riesz
representative of $v_h\mapsto b(v_h,p_h)$ in the $H^1$ inner product.
Use its norm to derive

$$
\beta_h^2=\min_{P\ne0}\frac{P^\top S P}{P^\top M P},
\qquad S=BG^{-1}B^\top .
$$

Complete `TODO 2` in `schur`. Allocate an $n\times m$ matrix for the
transpose. `T.copy_transposed(H)` copies $H^\top$ into `T`,
`solve_columns(K,R)` solves $KX=R$ with one LU factorization, and
`H.mmult(C,X)` computes $C=HX$. Keep $G$ distinct from $A$.
The driver uses the smallest eigenpair of $SP=\lambda MP$.

Restore the refinement sequence and run the experiment.

```bash
cp "$lab/lab-11.prm" "$runs/input.prm"
cmake --build build --target lab-11 --parallel 2
run_stage 2
(cd "$runs/stage-2" && python3 "$lab/plot.py" --cells 8)
```

The plots use NumPy and Matplotlib from the course requirements.
`summary.csv` reports the raw `lambda`, `beta` and `BTq`, the Euclidean
norm of $B^\top P$ for $P^\top MP=1$. The SVD in `dense.h` provides a
separate rank check for a zero eigenvalue. Keep zero modes in the
minimum. A zero is listed below the logarithmic plot.

Compare `modes.png` with the top row of the reference plot on eight
cells. Stage 3 adds the flux modes in the bottom row. An eigenvector
and its negative represent the same mode.

![Pressure and flux modes on eight cells. The P1-P1 pressure alternates at successive vertices. The P2-D0 flux oscillates within each cell.](../../notes/assets/lab-11/modes.png)

For a spurious pressure verify that `BTq` is below
$10^{-10}$ on these small grids and explain the cancellation on each
cell. Compare the pressure test $q=1$ against $v=x$ here and against a
velocity with zero boundary trace in Stokes. Explain why the pressure
constraint from Lab 10 would change this experiment.

## 3. A flux mode measures coercivity on the discrete kernel

**Exercise 3.** Let $Z$ be the matrix returned by `kernel(s.B)`. Its
columns are the right singular vectors spanning $\ker B$. In a full
SVD of a wide matrix these include the extra columns beyond the
$\min(m,n)$ singular values. Verify that `BZ_relative`, the ratio
$\|BZ\|_F/\|B\|_F$, is below $10^{-12}$.

For $z=Zy$ write the quotient $z^\top Az/(z^\top Gz)$ in terms of $y$.
Complete `TODO 3` in `restrict_to_kernel` for either input matrix $H$.
Use `mmult` and `Z.Tmmult(C,X)`, which computes $C=Z^\top X$. The driver
solves

$$
Z^\top AZy=\mu Z^\top GZy,\qquad \alpha_h=\mu_{\min},
$$

and reconstructs $z=Zy$. Explain why this time the eigenvalue itself
is the desired constant.

```bash
cmake --build build --target lab-11 --parallel 2
run_stage 3
(cd "$runs/stage-3" && python3 "$lab/plot.py" --cells 8)
```

Compare both panels of `stability.png` with the reference curves below.
The left panel zooms in on the positive values of $\beta_h$. In the
right panel several curves coincide at $\alpha_h=1$.

![Inf–sup and kernel coercivity constants on 4 to 64 cells. P1-P1 has zero inf–sup constant. Only P2-D0 loses kernel coercivity under refinement.](../../notes/assets/lab-11/stability.png)

Estimate the decay exponent of
$\alpha_h$ from $\log_2(\alpha_h/\alpha_{h/2})$. In `modes.png` compare
the values of the minimizing flux at the vertices and midpoints. For
`P2-D0` compare the computed
minimum with the one-cell bound $h^2/(h^2+10)$ from Lecture 11. Explain
why the minimum can be smaller. Identify the additional constraint on
each cell when the pressure space changes from $P_0^d$ to $P_1^d$.

## 4. A linear exact flux can be hard to approximate

**Exercise 4.** Solve $-p''=2$ with $p(0)=p(1)=0$. With our sign
convention $u=p'$, so $p=x(1-x)$ and $u=1-2x$. Integrating $p'v$ by
parts uses both endpoint values of $p$ and gives

$$
(u,v)+(v',p)=0,\qquad (u',q)=(-2,q).
$$

Complete `TODO 4a` in `assemble` and `TODO 4b` in `solve_mixed` for

$$
\begin{pmatrix}A&B^\top\\B&0\end{pmatrix}
\binom{U}{P}=\binom{0}{F},\qquad F_i=-2\int_0^1\psi_i\,dx .
$$

For `TODO 4a` add the contribution of $-2q_i$ to `local_rhs(i)`
inside the test loop, before the loop over `j`. The starter adds this
entry to `rhs[indices[i]]`. Check that the first $n$ entries vanish.
For `P1-D0` each of the last $m$ entries should equal $-2h$.

For `TODO 4b` reuse `matrix` from Exercise 1. Call `solve(matrix, rhs)`
to obtain the full solution vector. Compute the residual $Kx-f$ with
`matrix.vmult` and vector subtraction. The driver checks its norm
relative to the load. The LU solve runs only when $B$ has full row
rank. For a skipped pair, decide whether the load is compatible with
the constraint and whether the multiplier would be unique.

```bash
cmake --build build --target lab-11 --parallel 2
run_stage 4
(cd "$runs/stage-4" && python3 "$lab/plot.py" --cells 8)
```

In `solution.png` the dashed curves are exact. Compare the fluxes on
eight cells at the vertices first, then at the cell midpoints.
`samples.csv` keeps both traces of discontinuous fields.

![Computed fluxes and pressures on eight cells, with dashed exact solutions. The P2-D0 flux agrees at vertices and bends away between them. The P1-P1 solve is skipped.](../../notes/assets/lab-11/solution.png)

The errors in `summary.csv` use
three-point Gauss integration of the squared errors, including the
derivative error in `H1_u`. A `nan` marks an unavailable result.

![Flux errors in L2 and H1 and pressure errors in L2 under refinement. The P2-D0 flux error grows in H1 while its L2 error levels off.](../../notes/assets/lab-11/errors.png)

Compare `errors.png` with the two stability constants. Estimate the
orders of the multiplier errors as $N$ doubles. Treat errors below
$10^{-10}$ as numerical zero for these unit-scale data and meshes.
Explain how a linear exact flux can belong to every $V_h$ and still
be missed by the discrete solution. Test the first equation against
a quadratic cell bubble to see the constraint it imposes on $u_h$.

**For discussion.** Bring your dimension table, both stability curves
and a pair of flux plots on the same mesh. Distinguish an exactly
singular matrix from a sequence of invertible systems losing stability
under refinement. A finite list of positive values alone cannot prove
a uniform lower bound.
