# Lab 10 — Taylor–Hood elements for Stokes flow

## 1. Extractors turn a mixed shape function into a velocity and a pressure

On a quadrilateral, the Taylor–Hood element has two continuous $Q_2$
velocity components and one continuous $Q_1$ pressure component. There are
$2\cdot9+4=22$ local shape functions. Each shape function $\Phi_k$ has
three entries ordered as $(u_x,u_y,p)$. For this element exactly one entry
is a nonzero polynomial. Its position is the **component** $c_k\in\{0,1,2\}$.
The **local DoF index** $k\in\{0,\ldots,21\}$ identifies the entire shape
function. Read its component with `fe.system_to_component_index(k).first`.

```cpp
const FESystem<2> fe(FE_Q<2>(2), 2, FE_Q<2>(1), 1);
const FEValuesExtractors::Vector velocity(0);
const FEValuesExtractors::Scalar pressure(2);
```

The vector extractor starts at component 0 and reads two consecutive
components in 2D. The scalar extractor reads component 2. Both act on
the **same** local index. After `values.reinit(cell)`, at quadrature
point `qp` the two views give the following values. All shape functions
in the table are evaluated at $x_{\rm qp}$.

| Local index | Component | Mixed shape $\Phi_k$ | `values[velocity].value(k, qp)` | `values[pressure].value(k, qp)` |
| --- | --- | --- | --- | --- |
| Test $i$ | $c_i=2$ | $(0,0,\varphi_i)$ | $(0,0)$ | $\varphi_i$ |
| Trial $j$ | $c_j=1$ | $(0,\varphi_j,0)$ | $(0,\varphi_j)$ | $0$ |

In this program the velocity value has type `Tensor<1,2>` and the pressure
value has type `double`. Derivatives use the same component selection.
For row $i$ the extracted velocity and all its derivatives vanish. For column
$j$, write $u_j=(0,\varphi_j)$. Then

$$
\nabla\cdot u_j=\partial_y\varphi_j,\qquad
\varepsilon(u_j)=\tfrac12(\nabla u_j+\nabla u_j^T)
=\begin{pmatrix}0&\tfrac12\partial_x\varphi_j\\
                 \tfrac12\partial_x\varphi_j&\partial_y\varphi_j\end{pmatrix}.
$$

`values[velocity].divergence(j, qp)` returns a `double`.
`values[velocity].symmetric_gradient(j, qp)` returns a `SymmetricTensor<2,2>`.
The product of two such symmetric tensors is their Frobenius inner product.

Build and run the supplied starter from the repository root in the course
deal.II environment.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target lab-10 --parallel 2
repo="$PWD"
exe="$repo/build/bin/lab-10"
runs="$(mktemp -d)"
mkdir "$runs/starter" "$runs/patch" "$runs/stokes"
cp labs/lab-10/square.prm "$runs/starter/input.prm"
cp labs/lab-10/square.prm "$runs/stokes/input.prm"
(cd "$runs/starter" && "$exe" input.prm)
```

The starter solves vector Poisson and separately projects a known pressure
in $L^2$. Locate the velocity stiffness and pressure mass terms in
`assemble()`. On the first $4\times4$ mesh, check the reported counts
before constraints, $2(2\cdot4+1)^2=162$ velocity and $(4+1)^2=25$
pressure DoFs. The starter already computes separate errors for these fields.

**Task 1.** On the first cell, use `system_to_component_index` to find
one index $i$ and one index $j$ of the types in the table. At one interior
quadrature point, compare the two extracted values with
`values.shape_value_component(k, qp, c)` for $c=0,1,2$. Recover the
displayed divergence from `values.shape_grad_component(j, qp, 1)[1]`.
Predict which term of the weak form below survives at entry $(i,j)$, then
swap the two indices. What happens when both indices belong to pressure?

## 2. The two views give one assembly loop for all four blocks

**Task 2.** On the unit square prescribe the velocity on the whole boundary
and choose pressure with zero mean. Use $2\nu=1$, so the stress is
$\varepsilon(u)-pI$. With test indices in the rows and trial indices in the
columns, the weak form is

$$
\int_\Omega \left[
\varepsilon(v):\varepsilon(u)-(\nabla\cdot v)p-(\nabla\cdot u)q
\right]=\int_\Omega f\cdot v .
$$

This sign convention is $b(v,p)=-(p,\nabla\cdot v)$ from Lecture 10.
The test velocities have zero boundary trace. Korn's inequality controls
their $H^1$ seminorm by their symmetric gradient.

1. For the test index $i$, obtain `eps_v`, `div_v` and `q_i` through
   the two views. For the trial index $j$, obtain `eps_u`, `div_u`
   and `p_j`. Replace the starter matrix integrand by the expression below
   and multiply by `values.JxW(qp)` exactly once.
   ```cpp
   eps_v * eps_u - div_v * p_j - div_u * q_i
   ```
   For the pair in the table this gives $-\varphi_i\,\partial_y\varphi_j$.
   The transposed entry has the same value, now from the other divergence
   term. Two pressure indices give zero. Inspect the local matrix before
   constraints to check these predictions. The same expression assembles
   every block without a branch on the component.
2. Keep the velocity load $f\cdot v_i$. Remove the pressure projection load
   and its exact-pressure lookup. Keep the component mask on the Dirichlet
   interpolation. All velocity boundary DoFs are prescribed. Pressure
   receives no boundary condition.
3. Before closing `constraints`, pin one pressure coefficient to zero for
   the direct solve. Use `pressure_dofs` to select it. With full velocity
   Dirichlet conditions, adding a constant to pressure leaves the equations
   invariant. After solving, the supplied code integrates the pressure mean
   and subtracts it from each pressure coefficient. Explain why this
   subtracts a constant for nodal $Q_1$, and why the pin is applied only
   during the solve. Rebuild the executable.

## 3. A patch test and a refinement study verify the assembly

**Task 3a.** First take $u=(x^2,-2xy)$ and $p=x+y-1$. These fields belong
to the finite element spaces, $\nabla\cdot u=0$ and $\int_\Omega p=0$.
Derive the constant load $f=-\nabla\cdot\varepsilon(u)+\nabla p$.
Write the following file, filling in the two force components you derived.

```text
set Cycles = 1
set Exact velocity and pressure = x^2; -2*x*y; x+y-1
set Velocity load = <first component>; <second component>
```

Save it as `$runs/patch/input.prm` and run

```bash
cmake --build "$repo/build" --target lab-10 --parallel 2
(cd "$runs/patch" && "$exe" input.prm)
```

Check $|u-u_h|_1<10^{-6}$ and $\|p-p_h\|_0<10^{-10}$. The first tolerance
allows for the numerical derivatives used by the exact-solution parser.
The magnitude of the reported mean pressure should be below $10^{-10}$.

**Task 3b.** For the smooth field in `square.prm`, check that the velocity
is divergence-free and has zero trace. The starter load is $f_0=-\Delta u$.
Since $\nabla\cdot\varepsilon(u)=(\Delta u+\nabla(\nabla\cdot u))/2$,
set the two components of `Velocity load` in `$runs/stokes/input.prm`
to the components of $f_0/2+(2x,2y)$ for the given pressure
$p=x^2+y^2-2/3$. Set `Cycles` to 4, then run

```bash
(cd "$runs/stokes" && "$exe" input.prm | tee table.txt)
```

Record $|u-u_h|_1$, $\|p-p_h\|_0$ and the mean of $p_h$. On each uniform
refinement $h$ halves. Compute the order of each error as
$\log_2(E_h/E_{h/2})$ from the error columns. The default table also prints
rates based on the number of DoFs. For smooth solutions on these square
meshes the Taylor–Hood estimate predicts $O(h^2)$ in both norms. The first
pressure rates can be higher. The program writes `solution-0.vtu` and one
VTU per subsequent mesh, with separate velocity and pressure fields.

**Discussion.** Use one pair of local indices to explain why
the two off-diagonal blocks are transposes. Which check would detect an
incorrect pressure sign? Which check would detect a change of sign in the
entire continuity row, whose right-hand side is zero? Relate the error
table to approximation order and the pressure inf–sup condition.
