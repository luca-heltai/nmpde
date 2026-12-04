# Lecture 9 — Quasi-local lower bounds, Dörfler marking and contraction

[Lecture 8](lecture-08.md) proved that the global residual estimator bounds
the energy error from above. Sections 1–3 derive a lower bound on a patch
around each cell and use it to motivate Dörfler marking. Sections 4–5 give
the contraction proof for the resulting adaptive method. The meshes have the
hanging nodes used in [Lab 7](../laboratories/lab-07-adaptivity.md) and
[Lab 8](../laboratories/lab-08-faces.md).

## 1. The residual on a mesh with hanging nodes

Let $\Omega\subset\mathbb R^2$ be a bounded, connected polygonal Lipschitz
domain with an initial matching grid of axis-aligned squares. Each refinement
splits a square into four equal squares. For the diameter and area this gives

$$
h_{T'}=\tfrac12 h_T,\qquad |T'|=\tfrac14|T|
\quad\text{for each child }T'\text{ of }T.
$$

The active cells form a **1-irregular** mesh $\mathcal T$. Neighbours sharing
a segment differ by at most one refinement level. Across an interior interface
the two sides match, or one coarse side meets two fine sides. We allow
additional cells to be refined to maintain this condition at each step.

Let $f\in L^2(\Omega)$ and let $u\in H^1_0(\Omega)$ solve the homogeneous
Dirichlet problem for Poisson in weak form,
$a(u,v)=(f,v)$ for every $v\in H^1_0(\Omega)$, with
$a(w,v)=(\nabla w,\nabla v)$. The conforming space and its Galerkin solution are

$$
V_{\mathcal T}=\{v\in H^1_0(\Omega):v|_T\in Q_p(T)\ \forall T\in\mathcal T\},
\qquad a(U,v_h)=(f,v_h)\quad\forall v_h\in V_{\mathcal T}.
$$

Here $Q_p$ consists of polynomials of degree at most $p$ in each variable.
In class we take $p=1$. The notes also cover any fixed $p\ge1$. Forms, solves
and estimator integrals are exact. We write $\|v\|_{0,D}^2=\int_D|v|^2$
and $|v|_{1,D}^2=\int_D|\nabla v|^2$. Constants may depend on the fixed degree
and the mesh regularity bounds. They are uniform in the refinement level,
cell sizes and data.

On a coarse side $AB$ with hanging midpoint $m$, trace continuity for $Q_1$
requires $U(m)=(U(A)+U(B))/2$. Indeed, the coarse restriction is affine on
$AB$, and matching its values at both endpoints of each half determines the
fine trace there. For $Q_p$ the fine trace is constrained to equal the
restriction of the coarse degree-$p$ polynomial at all fine trace nodes.
Every old discrete function remains admissible after subdivision. Its
restrictions to the children are in $Q_p$ and already match on each new
interface. Thus $V_{\mathcal T}\subset V_{\mathcal T'}$ under refinement.

```{figure} ../assets/lab-08/interface-quadrature.svg
:alt: Two neighbouring squares before and after the right square is refined. Two fine sides meet the left side at its hanging midpoint.
:name: fig:lecture-09-subfaces

On the right, the coarse cell contributes to two interface integrals.
Each integral couples it to a different fine cell.
```

Write $\mathcal F^i$ for the **physical interior segments**, listed once.
Each segment $F$ has two adjacent active cells $T^+,T^-$ with outward normals
$n^+,n^-$. Write $S_T(F)$ for the **whole side** of $T$ containing $F$, and
$s_T(F)=|S_T(F)|$. On a coarse–fine interface of segment length $\ell$ these
two side lengths are $2\ell$ and $\ell$.

**Cell and face residuals.** For a discrete function $W$, set
$r_T(W)=f+\Delta(W|_T)$. On an interior segment $F$, let
$\nabla W^\pm$ denote the traces of the gradients from $T^\pm$.
With $\partial_n u=g_N$ on $\Gamma_N$ and Dirichlet data on $\Gamma_D$,
the face residual is

```{math}
:label: eq:lecture-09-face-residual
j_F(W)=
\begin{cases}
\nabla W^+\cdot n^+ + \nabla W^-\cdot n^-,
  & F\in\mathcal F^i,\\
\nabla W\cdot n-g_N,
  & F\subset\Gamma_N,\\
0, & F\subset\Gamma_D .
\end{cases}
```

In the first case $n^-=-n^+$, so the scalar jump equals
$(\nabla W^+-\nabla W^-)\cdot n^+$ and is independent of the labelling
of the cells. This formula applies on each subface of a coarse–fine
interface. On the boundary $n$ points out of $\Omega$. Here
$\Gamma_D=\partial\Omega$, so only interior segments contribute.
Write $r_T=r_T(U)$ and $j_F=j_F(U)$ for the Galerkin solution.

For $Q_1$ on these squares, $U|_T=a+bx+cy+dxy$, hence $r_T=f|_T$ and
$j_F$ can vary linearly along $F$. Integration by parts on each cell and
addition of its subface integrals gives, for every $v\in H^1_0(\Omega)$,

```{math}
:label: eq:lecture-09-residual
a(u-U,v)=\sum_{T\in\mathcal T}(r_T,v)_T-\sum_{F\in\mathcal F^i}(j_F,v)_F .
```

The single trace of $v$ pairs with both outgoing fluxes. Endpoints of
segments have zero edge measure, including the hanging midpoint.

Let $\mathcal F_T^i$ contain the interior segments on $\partial T$ and let
$h_F=|F|$. With the face residual from {eq}`eq:lecture-09-face-residual`,
the indicator from [Lecture 8](lecture-08.md) reads, for $W\in V_{\mathcal T}$,

```{math}
:label: eq:lecture-09-estimator
\eta_T(W)=h_T\|r_T(W)\|_{0,T}
 +\frac12\sum_{F\in\mathcal F_T^i}h_F^{1/2}\|j_F(W)\|_{0,F},
\qquad
\eta_{\mathcal T}(W)^2=\sum_{T\in\mathcal T}\eta_T(W)^2 .
```

On a coarse–fine interface each subface $F$ contributes the same
$\tfrac12 h_F^{1/2}\|j_F\|_{0,F}$ to its two adjacent cells. The coarse cell
adds the contributions of its two subfaces before its indicator is squared.
Lab 8 uses the same segment lengths and accumulates the squared residual
norms to compute its indicator $e_T$.

## 2. Bubble tests give a quasi-local lower bound

Let $D_F$ be the interior of the union of the closures of the two active
cells meeting on $F$. Let $D_T$ consist of $T$ and all active cells sharing a
positive-length segment with it, again taking the interior of the union of
closures. A coarse side with two subfaces contributes two neighbours. Define

$$
\bar f_K=|K|^{-1}\int_K f,\qquad
\operatorname{osc}_K=h_K\|f-\bar f_K\|_{0,K},\qquad
\operatorname{osc}(f,D_T)^2=\sum_{K\subset D_T}\operatorname{osc}_K^2 .
$$

```{prf:theorem} Quasi-local efficiency
:label: thm:lecture-09-efficiency

For every active cell $T$, the local indicator satisfies the best-approximation bound

$$
\eta_T\lesssim |u-U|_{1,D_T}
       + h_T\inf_{v_h\in V_{\mathcal T}}\|f-v_h\|_{0,D_T}.
$$

A second form uses the cell averages of the data,

$$
\eta_T\lesssim |u-U|_{1,D_T}+\operatorname{osc}(f,D_T).
$$

The energy error is measured on $D_T$ because a jump on $\partial T$
depends on the discrete solution in both adjacent cells.
```

We first estimate $h_T\|r_T\|_{0,T}$ with a test supported on $T$, then
$h_F^{1/2}\|j_F\|_{0,F}$ with a test supported on $D_F$. The choice of
polynomial approximant to $f$ at the end gives the two forms of the bound.

### 2.1 A cell bubble isolates the polynomial residual

**Cell bubble.** On the reference cell $\widehat T$, choose a function with
the following properties,

$$
\widehat b\in H^1_0(\widehat T),\qquad 0\le\widehat b\le1,\qquad
\widehat b\ge\tfrac12\ \text{on some }\widehat D\subset\widehat T
\text{ of positive area}.
$$

The inequalities hold almost everywhere. For the affine map
$\Phi_T:\widehat T\to T$, set $b_T=\widehat b\circ\Phi_T^{-1}$ and extend
it by zero outside $T$. The zero trace makes $b_Tg$ an admissible test
supported on $\overline T$ for every $g\in Q_p(T)$. The lower bound on
$\widehat D$ ensures that a nonzero polynomial is detected by this weight.

For example, on $\widehat T=(0,1)^2$ the polynomial
$\widehat b(x,y)=16x(1-x)y(1-y)$ vanishes on all four sides and has maximum
one. On $[1/4,3/4]^2$ it is at least $9/16$.

For any fixed reference bubble satisfying these conditions and fixed $p$,

$$
\|g\|_{0,T}^2\lesssim (g,b_Tg)_T,\qquad
\|b_Tg\|_{0,T}\le\|g\|_{0,T},\qquad
|b_Tg|_{1,T}\lesssim h_T^{-1}\|g\|_{0,T}.
$$

Indeed, a nonzero polynomial has a zero set of area zero. Hence
$\int_{\widehat T}\widehat b\,\widehat g^2$ is positive for every nonzero
$\widehat g\in Q_p(\widehat T)$, and its square root is a norm equivalent
to $\|\widehat g\|_{0,\widehat T}$. Multiplication by $\widehat b$ maps this
finite-dimensional space linearly into $H^1_0(\widehat T)$ and is bounded.
Scaling to $T$ gives the factor $h_T^{-1}$ in the seminorm estimate. Using
the same reference bubble on every cell makes both constants independent of
$h_T$.

Choose any $z_T\in Q_p(T)$ to approximate $f$ on $T$ and set
$g_T=z_T+\Delta(U|_T)\in Q_p(T)$. Split $r_T=(f-z_T)+g_T$. For
$v=b_Tg_T$ extended by zero, {eq}`eq:lecture-09-residual` gives

$$
(g_T,v)_T=a(u-U,v)+(z_T-f,v)_T .
$$

The bubble estimates and Cauchy–Schwarz give
$\|g_T\|_{0,T}^2\lesssim
(h_T^{-1}|u-U|_{1,T}+\|f-z_T\|_{0,T})\|g_T\|_{0,T}$.
Cancel the last factor when it is positive and use the residual split.
The bound also holds when $g_T=0$,

```{math}
:label: eq:lecture-09-cell
h_T\|r_T\|_{0,T}\lesssim |u-U|_{1,T}+h_T\|f-z_T\|_{0,T}
\qquad\forall z_T\in Q_p(T).
```

### 2.2 A subface bubble tests one flux jump

Fix a segment $F$ of length $\ell$. On each side take the square of side
$\ell$ built inward on $F$. It lies inside the adjacent active cell, including
on the coarse side where it occupies only a quarter of that cell. Let $P_F$
be the interior of the union of the two closed squares. Use the same scaled
tangential coordinate $s\in(0,1)$ on both sides, with $t\in(0,1)$ measured
inward from $F$ in each square.

**Lifting from the face.** For $g\in P_p(F)$, let $\mathcal E_F g$ be
the polynomial on each of the two small squares with value $\widehat g(s)$
in these coordinates. This extends $g$ constantly in the normal direction
and gives $(\mathcal E_Fg)|_F=g$. We use a face bubble to make this lifting
vanish on the outer boundary of the patch.

**Face bubble.** On the reference patch $\widehat P$ with common face
$\widehat F$, choose $\widehat B\in H^1_0(\widehat P)$ with
$0\le\widehat B\le1$. Require its common trace
$\widehat b=\widehat B|_{\widehat F}$ to belong to $H^1_0(\widehat F)$.
It thus vanishes at the two endpoints of the reference segment. Impose the
two nondegeneracy conditions

$$
\begin{aligned}
\widehat b&\ge\tfrac12 &&\text{on a subset of }\widehat F
                              \text{ of positive length},\\
\widehat B&\ge\tfrac12 &&\text{on a subset of }\widehat P
                              \text{ of positive area}.
\end{aligned}
$$

Scale $\widehat B$ to $B_F$ on $P_F$ and write $b_F=B_F|_F$. The weighted
lifting $v_F=B_F\mathcal E_F g$, extended by zero outside $P_F$, belongs
to $H^1_0(D_F)$. It has trace $b_Fg$ on $F$ and zero trace on every other
interface, including when $F$ ends at a hanging node.

For example, take $\widehat B(s,t)=4s(1-s)(1-t)$ on both reference squares.
Its trace $\widehat b(s)=4s(1-s)$ is at least $3/4$ on $[1/4,3/4]$, and
$\widehat B\ge1/2$ there for $0\le t\le1/3$. In this case the weighted
lifting is $v_F(s,t)=4s(1-s)(1-t)\widehat g(s)$ in scaled coordinates.

For any such fixed reference bubble and any $g\in P_p(F)$,

$$
\|g\|_{0,F}^2\lesssim(g,b_Fg)_F,\qquad
\|v_F\|_{0,D_F}\simeq\ell^{1/2}\|g\|_{0,F},\qquad
|v_F|_{1,D_F}\lesssim\ell^{-1/2}\|g\|_{0,F}.
$$

The first estimate follows from positivity of $\widehat b$ on the face
and norm equivalence on $P_p(0,1)$. For the other two, the map
$\widehat g\mapsto\widehat B(s,t)\widehat g(s)$ is linear from that
finite-dimensional space into $H^1_0(\widehat P)$, so its reference $H^1$
norm is bounded by $C\|\widehat g\|_{0,(0,1)}$. The map is injective. For
nonzero $\widehat g$ its normal extension vanishes only on a set of
area zero, while $\widehat B\ge1/2$ on a set of positive area. Thus the
reference volume $L^2$ norm of the product is also bounded below by
$c\|\widehat g\|_{0,(0,1)}$. Under scaling, the squared
face norm acquires a factor $\ell$, the squared volume norm $\ell^2$, and the
squared gradient norm $\ell^0$. The constants depend on the reference bubble
and on $p$, uniformly in the length of the subface.

Take $g=j_F$ from {eq}`eq:lecture-09-face-residual` on the chosen interior
segment. Only one interface term survives in
{eq}`eq:lecture-09-residual`. With the outgoing-normal convention,

$$
(j_F,v_F)_F=\sum_{K=T^+,T^-}(r_K,v_F)_K-a(u-U,v_F).
$$

Cauchy–Schwarz and the lifting estimates, followed by cancellation for
$j_F\ne0$, give

$$
\ell^{1/2}\|j_F\|_{0,F}\lesssim
 |u-U|_{1,D_F}+\ell\Big(\sum_{K=T^+,T^-}\|r_K\|_{0,K}^2\Big)^{1/2}.
$$

For $j_F=0$ the bound holds directly. Since $\ell\le h_K$ on both sides,
{eq}`eq:lecture-09-cell` bounds each volume term. Add the cell bound and
half of each weighted jump bound in $\eta_T$. Each $D_F$ lies in $D_T$, and
$T$ has at most eight interior segments. Thus for independently chosen
$z_K\in Q_p(K)$ on the cells of the patch, Cauchy–Schwarz gives

$$
\eta_T\lesssim |u-U|_{1,D_T}
 +\left(\sum_{K\subset D_T}h_K^2\|f-z_K\|_{0,K}^2\right)^{1/2}.
$$

Choose $z_K=v_h|_K$ for a single $v_h\in V_{\mathcal T}$. Neighbouring
diameters differ by at most a factor two, so $h_K\le 2h_T$ throughout $D_T$.
Taking the infimum over $v_h$ gives the first assertion. Choosing instead
$z_K=\bar f_K$ independently on each cell gives the oscillation bound. In
particular, that oscillation vanishes for cellwise constant data even when
the constants differ across a face.

## 3. Dörfler marking selects a set of minimum cardinality

Reliability gives an energy-error stopping criterion
$C_\eta\eta_{\mathcal T}\le\mathrm{tol}$ if the reliability
constant is known. For a mesh with $M$ cells, the sufficient local targets
$\eta_T^2\le\mathrm{tol}^2/(C_\eta^2M)$ give a reason to aim
for comparable contributions across cells. Dörfler marking uses the measured
indicators to select cells carrying a prescribed fraction of their total.

Fix $0<\theta<1$. After solving and estimating, choose a set of active cells
$\mathcal M\subseteq\mathcal T$ such that

```{math}
:label: eq:lecture-09-bulk
\sum_{T\in\mathcal M} \eta_T^2\ \ge\ \theta^2\eta_{\mathcal T}^2 .
```

Here $\theta$ is a fraction of the estimator **norm**. The fraction of its
squared value is $\theta^2$. This bulk criterion is due to
{cite:ts}`Doerfler1996`. The estimator includes both volume and jump terms.

**Algorithm and proof.** If $\eta_{\mathcal T}=0$, stop with the empty set.
Otherwise order the weights $w_i=\eta_{T_i}^2$ in nonincreasing order and
let $k$ be the first index such that $\sum_{i=1}^k w_i\ge\theta^2\eta_{\mathcal T}^2$.
The prefix of length $k$ satisfies the criterion. For any $m<k$, the sorted
indices $i_1<\cdots<i_m$ of any other selection satisfy $i_j\ge j$.
Consequently $\sum_{j=1}^m w_{i_j}\le\sum_{j=1}^m w_j<\theta^2\eta_{\mathcal T}^2$.
This proves minimum cardinality. Ties can give several minimizers.
Cells added later to restore mesh balance belong to the refinement step.

**Example.** For squared indicators $(9,4,4,3)$ and $\theta=0.8$, the target
is $0.64\cdot20=12.8$. Mark the cell with weight $9$ and either cell with
weight $4$. Their combined weight is $13$. One cell can contribute at most $9$.

## 4. Refinement reduces a quadratic estimator at the old solution

Let $\mathcal T'$ refine $\mathcal T$, including every cell of $\mathcal M$.
To track the effect of halving the diameter, define an auxiliary indicator
with the length $s_T(F)$ of the **whole side** of $T$ containing $F$,

$$
\mu_T(W)^2=h_T^2\|r_T(W)\|_{0,T}^2
  +\frac12\sum_{F\in\mathcal F_T^i}s_T(F)\|j_F(W)\|_{0,F}^2,\qquad
\mu_{\mathcal T}(W)^2=\sum_{T\in\mathcal T}\mu_T(W)^2 .
$$

On a 1-irregular mesh $h_F\le s_T(F)\le 2h_F$. This yields the local comparison

```{math}
:label: eq:lecture-09-weights
\tfrac14\mu_T^2\le\eta_T^2\le 5\mu_T^2 .
```

Indeed, write $a=h_T\|r_T\|_{0,T}$ and $b_F=h_F^{1/2}\|j_F\|_{0,F}$.
Positivity gives $\eta_T^2=(a+\tfrac12\sum_F b_F)^2
\ge a^2+\tfrac14\sum_F b_F^2\ge\tfrac14\mu_T^2$.
Weighted Cauchy–Schwarz gives $\eta_T^2\le
(1+\#\mathcal F_T^i/2)(a^2+\tfrac12\sum_F b_F^2)\le 5\mu_T^2$,
since $\#\mathcal F_T^i\le8$. Thus the cells marked in Section 3 satisfy

$$
\sum_{T\in\mathcal M}\mu_T^2
\ge \tfrac15\sum_{T\in\mathcal M}\eta_T^2
\ge \tfrac{\theta^2}{5}\eta_{\mathcal T}^2
\ge \tfrac{\theta^2}{20}\mu_{\mathcal T}^2 .
$$

Evaluate $\mu_{\mathcal T'}(U)$ using the **old** solution restricted to the
new mesh. The cell residual on each child is the restriction of the old
residual. The jump vanishes across every new interior side inside an old
cell, since the same polynomial is used on both sides. Along an old interface,
the new segment integrals partition the old integral.

Write $A_T$ and $B_T$ for the volume and jump contributions to $\mu_T(U)^2$.
For an old cell refined once, summing over its four children gives

$$
\sum_{T'\text{ child of }T}\mu_{T'}(U)^2
=\tfrac14 A_T+\tfrac12 B_T\ \le\ \tfrac12\mu_T(U)^2 .
$$

Indeed, $h_{T'}^2=h_T^2/4$ in the volume term. Along each old side the
child's whole side has half the length of the parent's side. The integrals
on that side add up to the old integral, yielding $B_T/2$. For example, on
a coarse–fine segment of length $\ell$, let $J=\int_F j_F^2$. Refining the
coarse cell changes its share in $\mu_T^2$ from $\ell J$ to $\ell J/2$,
even when the physical segment remains intact. Its fine neighbour keeps its
share $\ell J/2$. More generally, an unrefined cell keeps its total share
even if a side is split into two integration segments. Further subdivisions
can only decrease the sum over descendants.

Summing over the old cells and applying the bulk bound for $\mu_T^2$ gives,
with $\sigma=1-\theta^2/40<1$,

```{math}
:label: eq:lecture-09-frozen
\mu_{\mathcal T'}(U)^2
\le \mu_{\mathcal T}(U)^2-\tfrac12\sum_{T\in\mathcal M}\mu_T(U)^2
\le \sigma\,\mu_{\mathcal T}(U)^2 .
```

For the Lab 8 indicator with homogeneous Dirichlet data, the same side-length
bounds give $e_T^2\le\mu_T^2\le2e_T^2$. If Dörfler marking is performed
with $e_T^2$, the marked cells therefore carry at least $\theta^2/2$ of
$\mu_{\mathcal T}^2$, giving $\sigma=1-\theta^2/4$ in that case.

## 5. Contraction of the quasi-error after the new solve

Let $\mathcal T_\ell$ and $\mathcal T_{\ell+1}$ be successive meshes,
$U_\ell,U_{\ell+1}$ their exact Galerkin solutions, and
$\mu_\ell=\mu_{\mathcal T_\ell}(U_\ell)$. We now prove a bound for the
quantities evaluated at their **own** discrete solutions. The proof follows
the contraction argument of {cite:ts}`CasconEtAl2008` with the refinement
and interface weights of Section 4. The marking rule uses $\eta_T$ throughout.

```{prf:theorem} Contraction of the adaptive Poisson method
:label: thm:lecture-09-contraction

Under the mesh, data and marking assumptions above, there are constants
$\gamma>0$ and $0<q<1$, independent of $\ell$, such that the squared
quasi-error satisfies
$$
\mathcal Q_{\ell+1}\le q\,\mathcal Q_\ell,\qquad
\mathcal Q_\ell=|u-U_\ell|_1^2+\gamma\mu_\ell^2 .
$$
```

### 5.1 Reliability on the constrained space

The new ingredient in applying the reliability proof of Lecture 8 is a
quasi-interpolant with values in the **constrained** space. On shape-regular,
1-irregular quadrilateral grids the following interpolation result holds.
For $v\in H^1_0(\Omega)$ there is $I_\ell v\in V_\ell^{(1)}$, the constrained
$Q_1$ space with zero trace, with

$$
\|v-I_\ell v\|_{0,K}\le C h_K |v|_{1,\omega_K},\qquad
|I_\ell v|_{1,K}\le C |v|_{1,\omega_K}.
$$

The patches $\omega_K$ contain a bounded number of neighbouring cell layers
and have uniformly bounded overlap. This is the scalar form of the
hanging-node interpolation result in {cite:ts}`HeuvelineSchieweck2007`,
Section 2.2, Lemma 9. We use this result here. Since
$V_\ell^{(1)}\subseteq V_\ell$, Galerkin orthogonality gives
$a(u-U_\ell,v)=a(u-U_\ell,w)$ with $w=v-I_\ell v$ for every fixed $p\ge1$.

For each interior segment choose an adjacent cell $K$ on which $F$ is a
whole side. Its diameter is comparable to $|F|$. The scaled trace inequality
and the two interpolation bounds give
$$
\|w\|_{0,F}\lesssim h_K^{-1/2}\|w\|_{0,K}+h_K^{1/2}|w|_{1,K}
\lesssim |F|^{1/2}|v|_{1,\omega_K}.
$$
In {eq}`eq:lecture-09-residual`, apply Cauchy–Schwarz to the cell terms
with weights $h_K^2$ and to the segment terms with weights $|F|$.
The complementary sum of $h_K^{-2}\|w\|_{0,K}^2$ and
$|F|^{-1}\|w\|_{0,F}^2$ is bounded by $C|v|_1^2$ by finite overlap.
In $\mu_\ell^2$ the two shares of each segment carry the combined weight
$(s_{T^+}(F)+s_{T^-}(F))/2\ge |F|$. Thus the residual is bounded by
$C\mu_\ell|v|_1$. Taking $v=u-U_\ell$
and dividing by its seminorm when positive proves

```{math}
:label: eq:lecture-09-reliable
E_\ell:=|u-U_\ell|_1^2\le C_{\mathrm{rel}}^2\mu_\ell^2 .
```

The comparison $\mu_\ell\le2\eta_{\mathcal T_\ell}(U_\ell)$ gives the
reliability constant $C_\eta=2C_{\mathrm{rel}}$ used in Section 3.

### 5.2 Changing the discrete solution perturbs the estimator

On a fixed mesh $\mathcal S$, let $V,W$ be two discrete functions and write
$d=V-W$. Regard the weighted cell and jump residuals as one vector in the
product of their $L^2$ spaces, keeping a half-share for each side. Its norm
is $\mu_{\mathcal S}$. Subtracting these vectors cancels $f$. By the
reverse triangle inequality,

$$
|\mu_{\mathcal S}(V)-\mu_{\mathcal S}(W)|^2
\le\sum_K h_K^2\|\Delta d\|_{0,K}^2
 +\tfrac12\sum_K\sum_{\substack{F\in\mathcal F^i\\F\subset\partial K}}
      s_K(F)\|j_F(d)\|_{0,F}^2
\le C_{\mathrm{st}}^2 |d|_1^2 .
$$

For the last inequality, scaling the polynomial inverse estimate gives
$h_K\|\Delta d\|_{0,K}\lesssim\|\nabla d\|_{0,K}$ (the left side vanishes
for $Q_1$). The squared jump is bounded by twice the sum of the two squared
normal traces. On either adjacent cell $L$, $s_K(F)\le2|F|\le2s_L(F)$.
Summing the pieces of each side of $L$ and applying the polynomial trace
estimate $s_L(F)\|\nabla d\cdot n_L\|_{0,S_L(F)}^2
\lesssim\|\nabla d\|_{0,L}^2$ bounds the edge sum. These inverse and trace
estimates follow by norm equivalence on the reference square and affine
scaling, as in [Lecture 7](lecture-07.md).

Set $D_\ell=|U_{\ell+1}-U_\ell|_1^2$. Apply this stability bound on the
**fine mesh** to $V=U_{\ell+1}$ and $W=U_\ell$, then use
{eq}`eq:lecture-09-frozen`. It follows that
$\mu_{\ell+1}\le\sqrt{\sigma}\,\mu_\ell+C_{\mathrm{st}}\sqrt{D_\ell}$.
Young's inequality gives, for every $\delta>0$,

$$
\mu_{\ell+1}^2\le(1+\delta)\sigma\mu_\ell^2+
 (1+\delta^{-1})C_{\mathrm{st}}^2 D_\ell .
$$

Choose $\delta=(1-\sigma)/(2\sigma)>0$, and write
$\beta=(1+\delta)\sigma=(1+\sigma)/2<1$ and
$C_\delta=(1+\delta^{-1})C_{\mathrm{st}}^2>0$. Thus
$\mu_{\ell+1}^2\le\beta\mu_\ell^2+C_\delta D_\ell$.

### 5.3 Galerkin orthogonality absorbs the perturbation

Nestedness gives $U_{\ell+1}-U_\ell\in V_{\ell+1}$, so the fine Galerkin
equations give $a(u-U_{\ell+1},U_{\ell+1}-U_\ell)=0$. Expanding the square
of $u-U_\ell=(u-U_{\ell+1})+(U_{\ell+1}-U_\ell)$ yields
$E_{\ell+1}=E_\ell-D_\ell$. Take $\gamma=1/(2C_\delta)$ and add $\gamma$
times the estimator inequality to this identity. The result is

$$
\mathcal Q_{\ell+1}\le E_\ell+\gamma\beta\mu_\ell^2-\tfrac12 D_\ell
\le \mathcal Q_\ell-\gamma(1-\beta)\mu_\ell^2 .
$$

Reliability gives $\mathcal Q_\ell\le(C_{\mathrm{rel}}^2+\gamma)\mu_\ell^2$,
so the claimed contraction follows with

$$
q=1-\frac{\gamma(1-\beta)}{C_{\mathrm{rel}}^2+\gamma}\in(0,1).
$$

The constants depend on the marking parameter, the fixed degree and mesh
regularity. Iteration gives $\mathcal Q_\ell\le q^\ell\mathcal Q_0$ and hence
$\eta_{\mathcal T_\ell}(U_\ell)^2\le5\mu_\ell^2\le (5/\gamma)q^\ell\mathcal Q_0$.
This gives geometric decay of the classroom estimator along the adaptive sequence.
Quasi-local efficiency explains the significance of a large marked indicator.
The contraction proof uses global reliability, estimator reduction and
Galerkin orthogonality.

For comparison, a quasi-uniform mesh of $M$ squares on a fixed domain has
$h\simeq M^{-1/2}$ by area counting. If $u\in H^2(\Omega)$, the usual $Q_1$
energy estimate then gives $|u-U|_1\lesssim M^{-1/2}|u|_2$. On the locally
refined meshes above, the contraction is indexed by the number of adaptive
steps. A rate in terms of $M$ additionally requires approximation estimates
and a bound on the number of cells introduced by marking and mesh balance.

## 6. Exercises

1. **Oscillation on adjacent cells.** Let $f=1$ on a coarse cell and $f=-1$
   on its two fine neighbours. Compute $\operatorname{osc}(f,D_T)$. Repeat
   when $f$ takes values $1$ and $-1$ on the two equal halves of the coarse
   cell. Which term of the cell-bubble proof records this change?
2. **A jump on half a side.** Take $F=\{0\}\times(0,\ell)$ and $j_F(y)=y/\ell$.
   Use the example $b_F(y)=4(y/\ell)(1-y/\ell)$ from Section 2.2.
   Compute $\int_F j_F^2$ and $(j_F,b_Fj_F)_F$. Use the result to find the
   contribution of $F$ to $\eta_T$ and to $\mu_T^2$ on each side before
   and after refining only the coarse neighbour at fixed $U$.
3. **Energy error through one solve.** Start on one square with $Q_1$ and
   homogeneous Dirichlet data. Refine it into four squares. For
   $f(x,y)=x-\tfrac12$ on the unit square, the only fine interior nodal
   basis function is symmetric about $x=\tfrac12$. Show that both discrete
   solutions vanish, while the exact solution and the volume estimator are
   nonzero. Compute the ratio of the two estimators and identify the term
   in $\mathcal Q_\ell$ that decreases.
