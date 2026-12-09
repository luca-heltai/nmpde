# Lecture 10 — Inf–sup stability and the Banach–Nečas–Babuška theorem

For Poisson, testing the weak equation with the solution itself controls its
energy. For Stokes, pressure does no work against a pressure test. We will
choose tests that detect each trial field, turn this idea into a criterion
for well-posedness, and determine what must survive discretization to obtain
a quasi-optimal error estimate. We use real spaces throughout and recall
Galerkin orthogonality and the Riesz representation theorem.

## 1. Stokes exposes the role of the test function

On a bounded connected Lipschitz domain $\Omega\subset\mathbb R^d$, $d=2,3$,
consider $-\nu\Delta u+\nabla p=f$, $\nabla\cdot u=0$, with $\nu>0$
constant and $u=0$ on $\partial\Omega$. Use
$V=H^1_0(\Omega)^d$ and $Q=L^2_0(\Omega)=\{q\in L^2(\Omega):\int_\Omega q=0\}$.
Prescribing the velocity on the whole boundary leaves the pressure determined
up to a constant. Indeed, $\int_\Omega\nabla\cdot v=0$ for $v\in V$, by
density of smooth compactly supported fields. The mean-zero condition chooses
one pressure representative. Equip $V\times Q$ with the norm
$\|(v,q)\|_{V\times Q}^2=|v|_1^2+\|q\|_0^2$.

Integration by parts in the momentum equation and testing the divergence
equation with $-q$ give the symmetric form

$$
a((u,p),(v,q))=
\nu(\nabla u,\nabla v)-(p,\nabla\cdot v)-(q,\nabla\cdot u).
$$

Here $(\cdot,\cdot)$ denotes the appropriate $L^2(\Omega)$ inner product.
Define the velocity–pressure coupling $B:V\to Q'$ by
$\langle Bv,q\rangle=b(v,q)=-(q,\nabla\cdot v)$. The two mixed terms are
then $\langle Bv,p\rangle$ and $\langle Bu,q\rangle$.
For $f\in L^2(\Omega)^d$ the weak equation is
$a((u,p),(v,q))=(f,v)$ for every $(v,q)\in V\times Q$.

Take a pure pressure field $(0,p)$ with $p\ne0$. Its squared norm is
$\|p\|_0^2$, yet $a((0,p),(0,p))=0$. Thus no positive coercivity
constant exists on $V\times Q$. Testing the same field against $(v,0)$ gives
$\langle Bv,p\rangle=\langle B^*p,v\rangle$. Taking the supremum of its
absolute value over unit velocities gives $\|B^*p\|_{V'}$. For the full
Stokes form, stability asks for a sufficiently large pairing
with a test of unit norm, uniformly over trial fields. For Stokes, $B$ vanishes on divergence-free velocities. The
pressure estimate in the next lecture bounds $\|B^*p\|_{V'}$ from below by
a multiple of $\|p\|_0$.

## 2. Open mapping gives a controlled preimage

Let $B:V\to Q'$ be a bounded linear operator, with $V$ and $Q$ Banach spaces.
Set $R:=\operatorname{Im}(B)$ and equip it with the norm inherited from $Q'$. Write $\mathcal{B}_V(v,r)$ for the open
ball of centre $v$ and radius $r$. We use the **open mapping theorem** as an
external result. A bounded linear surjection between Banach spaces maps
open sets to open sets. In particular, if $\operatorname{Im}(B)$ is closed, then $\operatorname{Im}(B)$ is
Banach and we can apply the theorem to $B:V\to \operatorname{Im}(B)$.
See {cite:ts}`ErnGuermond2004`, Theorem A.35 and Lemma A.36.

**Proposition.** The following three properties are equivalent.

1. $\operatorname{Im}(B)$ is closed in $Q'$.
2. There exists $\gamma>0$ such that $\mathcal{B}_R(0,\gamma)\subset B(\mathcal{B}_V(0,1))$.
3. **Bounding property.** There exists $\beta>0$ such that for every $g\in \operatorname{Im}(B)$ there is a $v\in V$
   with $Bv=g$ and $\|Bv\|_{Q'}\ge\beta\|v\|_V$.

The ball in property 2 is relative to $\operatorname{Im}(B)$. By scaling and translation the
inclusion gives $\mathcal{B}_R(Bv,r\gamma)\subset B(\mathcal{B}_V(v,r))$ for each $v$ and
$r>0$. Thus property 2 expresses openness onto the range.

**From closed range to the ball.** The open mapping theorem makes
$B(\mathcal{B}_V(0,1))$ a neighbourhood of $0$ in $\operatorname{Im}(B)$. Choose a ball inside it.

**From the ball to a preimage bound.** Fix $0<\alpha<\gamma$. For
$g\ne0$ in $\operatorname{Im}(B)$, normalize the datum along its own ray,

$$
\bar g=\alpha\,g/\|g\|_{Q'}\in \mathcal{B}_R(0,\gamma).
$$

The ball inclusion supplies $z$ with $\|z\|_V<1$ and $Bz=\bar g$. Undo
the normalization on both sides. With $s=\|g\|_{Q'}/\alpha$ and $v=sz$,

$$
Bv=s\bar g=g,\qquad \|v\|_V=s\|z\|_V<\|g\|_{Q'}/\alpha .
$$

For $g=0$, take $v=0$. Since $\alpha$ was fixed independently of $g$,
it provides an admissible lower bound in property 3.

```{figure} ../assets/lecture-10/open-mapping.svg
:name: fig:lecture-10-open-mapping
:alt: Left, z lies inside the open unit disk and v lies farther along the same ray. Right, the image ellipse contains a dashed ball about zero. The point z maps to the normalized datum in this ball. The converse bounds a lift inside the unit disk.

Start on the right with $g$ and move inward to $\bar g$. The dashed ball lies
inside the image ellipse, so choose a preimage $z$ in the unit ball on the
left. Moving outward by the same factor $s$ gives $Bv=g$. The ellipse shows
one two-dimensional example. The proof uses only the ball inclusion.
```

**From the bound back to the ball.** If $\|g\|_{Q'}<\beta$ and $g\in \operatorname{Im}(B)$, the
chosen preimage satisfies $\|v\|_V\le \beta^{-1}\|g\|_{Q'}<1$. Hence property 2 holds
with $\gamma=\beta$.

**Why the bound closes the range.** As an additional detail, let
$N=\ker B$, a closed subspace. The quotient $V/N$ is Banach with norm
$\|[v]\|=\inf_{n\in N}\|v+n\|_V$. The induced map
$\widetilde B:V/N\to \operatorname{Im}(B)$, $[v]\mapsto Bv$, is a bounded bijection.
This bijection exists for every bounded $B$. To control its inverse, take
$g\in R$ and use property 3 to choose $w$ with $Bw=g$ and
$\|w\|_V\le\beta^{-1}\|g\|_{Q'}$. The quotient norm then gives
$\|\widetilde B^{-1}g\|_{V/N}=\|[w]\|_{V/N}\le\|w\|_V\le\beta^{-1}\|g\|_{Q'}$.
If $g_n\in R$ converges in $Q'$, applying this estimate to $g_n-g_m$
shows that the classes $\widetilde B^{-1}g_n$ are Cauchy in $V/N$.
They converge to some $[v]$. Continuity gives $g_n\to Bv$, so the limit
belongs to $\operatorname{Im}(B)$. This proves property 1.

**The bounding property for an injective operator.** If $B$ is injective,
each preimage is unique, so property 3 reads

$$
\|Bv\|_{Q'}\ge\beta\|v\|_V\quad\text{for every }v\in V.
$$

Conversely, this estimate implies injectivity. It also implies closed range
directly. If $Bv_n$ converges, then
$\|v_n-v_m\|_V\le\beta^{-1}\|Bv_n-Bv_m\|_{Q'}$. Completeness gives a limit
$v$, and continuity identifies the image limit with $Bv$. For an operator
with a kernel, take $V=\mathbb R^2$, $Q=\mathbb R$ and identify $Q'$
with $\mathbb R$. Consider the projection $B(s,t)=s$.
The datum $s$ has a controlled lift $(s,0)$, while $(s,t)$ can have
arbitrarily large norm for the same datum.

## 3. BNB separates stability from solvability

Let $V,Q$ now denote arbitrary real Hilbert spaces, and let $b:V\times Q\to\mathbb R$
be bilinear with $|b(v,q)|\le M\|v\|_V\|q\|_Q$. Define
$B:V\to Q'$ by $\langle Bv,q\rangle=b(v,q)$, and $B^*:Q\to V'$ by
$\langle B^*q,v\rangle=b(v,q)$, identifying $Q$ with its bidual. We seek $u\in V$
such that $Bu=g$ for given $g\in Q'$.

**Banach–Nečas–Babuška theorem (Hilbert case).** For every $g\in Q'$ there
exists a unique solution depending continuously on $g$ if and only if the following two conditions hold.

$$
\begin{aligned}
&\exists\,\beta_{\mathrm{BNB}}>0:\quad
  \inf_{v\ne0}\ \sup_{q\ne0}
  \frac{|b(v,q)|}{\|v\|_V\|q\|_Q}\ge\beta_{\mathrm{BNB}},\\
&\forall q\in Q:\quad [\,b(v,q)=0\ \ \forall v\in V\,]\ \Longrightarrow\ q=0 .
\end{aligned}
$$

In that case $\|u\|_V\le\beta_{\mathrm{BNB}}^{-1}\|g\|_{Q'}$. The best $\beta_{\mathrm{BNB}}$ equals
$1/\|B^{-1}\|$. The general version allows $V$ Banach and $Q$ reflexive, as in {cite:ts}`ErnGuermond2004`, Theorem 2.6. We prove the Hilbert case in class.

**Proof.** By the definition of the dual norm,
$\sup_{q\ne0}|b(v,q)|/\|q\|_Q=\|Bv\|_{Q'}$. The first condition is
therefore exactly the bounding property. Section 2 gives injectivity
and closed range. For density let $J_Q:Q\to Q'$ be the Riesz isometry,
$(J_Qq)(w)=(q,w)_Q$. Then

$$
\big(J_Q^{-1}\operatorname{Im}(B)\big)^\perp=\ker B^*,
$$

because orthogonality to every $J_Q^{-1}Bv$ means precisely
$\langle Bv,q\rangle=0$ for every $v$. The second condition makes the orthogonal
complement zero. The range, identified in $Q$, is dense and closed, hence
is all of $Q$. Surjectivity follows, and applying the bound to $Bu=g$
yields the estimate.

Conversely, if $B$ is bijective, Section 2 gives the bounding property
by open mapping. If $B^*q=0$, surjectivity gives $g(q)=0$ for every
$g\in Q'$. Taking $g=J_Qq$ gives $q=0$. Finally, taking the supremum of
$\|B^{-1}g\|_V/\|g\|_{Q'}$ gives the asserted optimal constant.

For a coercive form on $V=Q$, testing with $q=v$ proves the first
condition. A vector in $\ker B^*$ also satisfies $b(q,q)=0$ and must
vanish. This recovers the stability argument used for Poisson.

## 4. Discrete stability gives quasi-optimality

Let $V_h\subset V$ and $Q_h\subset Q$ be conforming finite-dimensional
spaces of the same positive dimension. Restrict the continuous form and
load exactly. The Petrov–Galerkin method seeks $u_h\in V_h$ with
$b(u_h,q_h)=g(q_h)$ for all $q_h\in Q_h$. The discrete operator
$B_h:V_h\to Q_h'$ sends $w_h$ to the restriction $(Bw_h)|_{Q_h}$.
Consequently

$$
\|B_hw_h\|_{Q_h'}=
\sup_{q_h\in Q_h\setminus\{0\}}\frac{|b(w_h,q_h)|}{\|q_h\|_Q}.
$$

Restricting the tests can decrease this supremum even when the continuous
problem is stable. Define $\beta_h=\inf_{w_h\ne0}\|B_hw_h\|_{Q_h'}/\|w_h\|_V$.
If $\beta_h>0$, then $B_h$ is injective. Equality of dimensions now gives
surjectivity. In particular the discrete problem has a unique solution.

**Quasi-optimal error bound.** For any $w_h\in V_h$, Galerkin orthogonality
$b(u-u_h,q_h)=0$ yields

$$
\begin{aligned}
\beta_h\|u_h-w_h\|_V
&\le \sup_{q_h\ne0}\frac{|b(u_h-w_h,q_h)|}{\|q_h\|_Q}\\
&= \sup_{q_h\ne0}\frac{|b(u-w_h,q_h)|}{\|q_h\|_Q}
 \le M\|u-w_h\|_V ,
\end{aligned}
$$

where the suprema run over $Q_h$. The triangle inequality and then the
infimum over $w_h$ give

$$
\|u-u_h\|_V\le
\left(1+\frac{M}{\beta_h}\right)\inf_{w_h\in V_h}\|u-w_h\|_V.
$$

To turn a best-approximation rate into a convergence rate uniformly in the
mesh size $h$, this argument requires $\beta_h\ge\beta_0>0$ independently
of $h$. Constants may depend on the continuous problem and on the chosen
family of spaces, including its polynomial degrees.

## 5. A symmetric indefinite matrix loses stability under restriction

**Board exercise.** Identify $V=Q=\mathbb R^2$ with their duals using the Euclidean inner product. Set
$B=\operatorname{diag}(1,-1)$ and $b(v,q)=q^\top Bv$.
First compute the full inf–sup constant. Then take the same line
$V_t=Q_t=\operatorname{span}\{(1,t)\}$ for trial and test.
Compute the discrete constant for $0\le t\le1$ and identify what happens
to the maximizing test as $t$ approaches $1$.

**Check.** For each nonzero $v$, a unit maximizing test in the full plane
is $Bv/\|Bv\|$. Since $\|Bv\|=\|v\|$, the full constant is $1$. On the
line, with $e_t=(1,t)/\sqrt{1+t^2}$, there are only two unit tests,
$\pm e_t$, so

$$
\beta_t=|e_t^\top B e_t|=\frac{|1-t^2|}{1+t^2}.
$$

```{figure} ../assets/lecture-10/test-line-projection.svg
:name: fig:lecture-10-test-line-projection
:alt: Three unit circles show the trial vector, its reflection and the foot of the perpendicular on the test line. The projection lengths are 1, 3/5 and 0.

The green circle marks the projection of $Be_t$ onto $Q_t$. If the line has
angle $\theta=\arctan t$ with the horizontal, reflection places $Be_t$ at
angle $-\theta$. The projection length is $|\cos(2\theta)|=\beta_t$.
```

```{figure} ../assets/lecture-10/inf-sup-vs-slope.svg
:name: fig:lecture-10-inf-sup-slope
:alt: The full-plane constant stays at one. The restricted constant decreases from one through three fifths at t equal to one half and reaches zero at t equal to one.

The three marked slopes match the three drawings. As $t$ approaches $1$,
the norm of the restricted inverse, $1/\beta_t$, grows without bound.
```

For $t<1$ each restricted system is invertible, while $\beta_t\to0$.
At $t=1$ the full maximizing test $Be_1$ is perpendicular to the test
line and the discrete operator is zero. For Stokes the analogous loss
occurs if the chosen discrete velocities fail to detect a discrete
pressure through their divergence.

**Further exercise.** Take $V=Q=\ell^2$, identify its dual by Riesz, and let $B$ be the right shift
$B(v_1,v_2,\ldots)=(0,v_1,v_2,\ldots)$. Verify that its bounding
constant is one. Compute $\ker B^*$ and explain why the equation $Bv=(1,0,0,\ldots)$
has no solution.
