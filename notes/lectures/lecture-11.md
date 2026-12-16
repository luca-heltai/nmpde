# Lecture 11 — Saddle-point problems and mixed finite elements

In [Lab 10](../laboratories/lab-10.md) we assembled a Stokes matrix with a
zero pressure block. Fixing one pressure coefficient removes the freedom to
add a constant. Could a nonconstant pressure also produce zero force against
every discrete velocity? We will construct one, prove the stability estimate
that rules it out, and relate this estimate to the errors measured in the lab.

We use the Riesz representation theorem, [Lax–Milgram](lecture-01.md) and
the Hilbert space version of [BNB](lecture-10.md), Sections 2–4.
The aim is to solve a constrained problem by reducing it to its kernel,
derive a uniform Galerkin estimate and use Fortin's lemma to compare
velocity–pressure pairs. We first construct a test flux for the mixed
Poisson problem. Trying the same test for Stokes will isolate the role
of the boundary conditions. Sections 1–6 form the classroom argument.
Section 7 proves stability on the square grids of Lab 10.

## 1. The constraint determines part of the velocity

Let $V,Q$ be real Hilbert spaces. The continuous bilinear forms
$a:V\times V\to\mathbb R$ and $b:V\times Q\to\mathbb R$ define
$A:V\to V'$ and $B:V\to Q'$ by

$$
\langle Au,v\rangle=a(u,v),\qquad
\langle Bv,q\rangle=b(v,q)=\langle B^*q,v\rangle.
$$

We use the operator norms

$$
\|A\|=\sup_{u,v\ne0}\frac{|a(u,v)|}{\|u\|_V\|v\|_V},\qquad
\|B\|=\sup_{v,q\ne0}\frac{|b(v,q)|}{\|v\|_V\|q\|_Q}.
$$

For $(f,g)\in V'\times Q'$ we seek $(u,p)\in V\times Q$ such that

$$
\begin{aligned}
a(u,v)+b(v,p)&=\langle f,v\rangle &&\forall v\in V,\\
b(u,q)&=\langle g,q\rangle &&\forall q\in Q.
\end{aligned}
\qquad
\begin{pmatrix} A&B^*\\ B&0\end{pmatrix}
\binom{u}{p}=\binom{f}{g}.
$$

Here $a$ denotes the velocity block. We reserve $\mathcal A$ for the
full bilinear form on $X=V\times Q$, with the Hilbert product norm,

$$
\mathcal A((u,p),(v,q))=a(u,v)+b(v,p)+b(u,q),\qquad
\|(v,q)\|_X^2=\|v\|_V^2+\|q\|_Q^2.
$$

For symmetric positive semidefinite $a$, these equations are the stationarity
conditions of
$L(v,q)=\tfrac12a(v,v)-\langle f,v\rangle+b(v,q)-\langle g,q\rangle$.
Indeed $L(u,q)=L(u,p)$ by the constraint and
$L(v,p)-L(u,p)=\tfrac12a(v-u,v-u)\ge0$ by the first equation.
This gives the saddle inequalities $L(u,q)\le L(u,p)\le L(v,p)$.

Set $Z=\ker B$, a closed subspace of $V$, and $W=Z^\perp$ in $V$.
If $Bu_g=g$, all admissible velocities form the affine space $u_g+Z$.
Testing with $z\in Z$ eliminates the pressure. Two questions remain.
Can we choose $u_g$ with controlled norm? Can we recover $p$ from the
equations left over after testing on $Z$?

## 2. The Babuška–Brezzi theorem

**Theorem (coercive kernel version).** Suppose there are $\alpha,\beta>0$
such that

$$
\begin{aligned}
a(z,z)&\ge\alpha\|z\|_V^2 &&\forall z\in Z,\\
\|B^*q\|_{V'}=\sup_{v\ne0}\frac{|b(v,q)|}{\|v\|_V}
&\ge\beta\|q\|_Q &&\forall q\in Q .
\end{aligned}
$$

Then for every $(f,g)$ the mixed problem has a unique solution, with

$$
\begin{aligned}
\|u\|_V &\le \alpha^{-1}\|f\|_{V'}
        +(1+\|A\|/\alpha)\beta^{-1}\|g\|_{Q'},\\
\|p\|_Q &\le \beta^{-1}\big(\|f\|_{V'}+\|A\|\|u\|_V\big).
\end{aligned}
$$

The second hypothesis takes the infimum over **pressures** of unit norm.
Taking it over all unit velocities would give zero whenever $Z\ne\{0\}$.

**Proof, step 1. A controlled lift.** Apply BNB to the transposed form
$(q,w)\mapsto b(w,q)$ on $Q\times W$. If $v=z+w$ is the orthogonal
decomposition, $b(v,q)=b(w,q)$ and $\|w\|_V\le\|v\|_V$. Hence restricting
the supremum to $W$ preserves its value. A test $w\in W$ annihilated by
all $q$ belongs to $W\cap Z=\{0\}$. Both BNB conditions hold, so

$$
T:Q\to W',\qquad (Tq)(w)=b(w,q)
$$

is an isomorphism with $\|T^{-1}\|\le1/\beta$. Its transpose
$T^*:W\to Q'$ is $B|_W$, identifying $W''$ with $W$.
Since $(T^*)^{-1}=(T^{-1})^*$ and a bounded operator and its transpose
have the same norm, there is a unique $u_g\in W$ with

$$
Bu_g=g,\qquad \|u_g\|_V\le\beta^{-1}\|g\|_{Q'}.
$$

Orthogonality makes $u_g$ the lift of smallest norm.

**Step 2. The velocity on the kernel.** Write $u=u_g+u_0$. Lax–Milgram
on $Z$ gives a unique $u_0\in Z$ satisfying

$$
a(u_0,z)=\langle f,z\rangle-a(u_g,z)\qquad\forall z\in Z.
$$

Taking $z=u_0$ gives
$\alpha\|u_0\|_V\le\|f\|_{V'}+\|A\|\|u_g\|_V$ when $u_0\ne0$.
The same bound holds at zero. Add $\|u_g\|_V$ to the resulting bound
for $\|u_0\|_V$ to obtain the velocity estimate.

**Step 3. The pressure.** The residual $r=f-Au$ belongs to the annihilator
$Z^\circ=\{\ell\in V':\ell(z)=0\ \forall z\in Z\}$. Solve
$Tp=r|_W$. Both $B^*p$ and $r$ vanish on $Z$ and agree on $W$, so
$B^*p=r$ on $V$. This argument works for every $r\in Z^\circ$, proving
$\operatorname{Im}B^*=Z^\circ$. The pressure is unique and
$\beta\|p\|_Q\le\|r\|_{V'}\le\|f\|_{V'}+\|A\|\|u\|_V$.
This completes the proof.

**Connection with BNB.** Coercivity on $Z$ is sufficient. The same proof
works if $z\mapsto a(z,\cdot)|_Z$ is an isomorphism $Z\to Z'$ with
inverse norm at most $1/\alpha$. In that case use BNB in step 2.
In either case the block operator $\mathcal K:X\to X'$ induced by
$\mathcal A$ is an isomorphism. Its BNB constant is $1/\|\mathcal K^{-1}\|$.
The coupling constant $\beta$ controls just one of the steps in this proof.

## 3. Mixed Poisson and Stokes use different test spaces

Let $\Omega\subset\mathbb R^d$, $d=2,3$, be a bounded connected Lipschitz
domain. In both problems we use the coupling $b(v,q)=-(q,\nabla\cdot v)$,
where parentheses denote $L^2$ inner products. To prove the inf–sup bound,
we seek, for each $q\in Q$, a test $v_q\in V$ with

$$
-\nabla\cdot v_q=q,\qquad \|v_q\|_V\le C\|q\|_0 .
$$

### Mixed Poisson admits a gradient lift

Start with $-\Delta p=s\in L^2(\Omega)$ and $p=0$ on $\partial\Omega$.
Introducing the flux $u=-\nabla p$ gives Darcy flow with unit permeability
and mass balance $\nabla\cdot u=s$. Use the spaces

$$
\begin{aligned}
V&=H(\operatorname{div},\Omega)
=\{v\in L^2(\Omega)^d:\nabla\cdot v\in L^2(\Omega)\},\\
\|v\|_V^2&=\|v\|_0^2+\|\nabla\cdot v\|_0^2,\qquad
Q=L^2(\Omega),\quad \|q\|_Q=\|q\|_0 .
\end{aligned}
$$

The divergence is distributional. Its graph is closed because $L^2$
convergence implies distributional convergence, so $V$ is Hilbert.
For $p\in H^1_0(\Omega)$, approximation by smooth compactly supported
functions gives $(\nabla p,v)=-(p,\nabla\cdot v)$ for every $v\in V$.
Thus the pressure boundary condition enters through integration by parts.
The normal flux is free, and $Q$ includes constants. The mixed equations
for $(u,p)\in V\times Q$ are

$$
\begin{aligned}
(u,v)-(p,\nabla\cdot v)&=0 &&\forall v\in V,\\
-(\nabla\cdot u,q)&=-(s,q) &&\forall q\in Q .
\end{aligned}
$$

**Coercivity on the kernel.** We have $\|A\|\le1$ and $\|B\|\le1$.
Since $\nabla\cdot v\in Q$, testing with the divergence gives
$Z=\{v\in V:\nabla\cdot v=0\}$. Hence

$$
a(z,z)=\|z\|_0^2=\|z\|_V^2\qquad\forall z\in Z .
$$

On all of $V$ the mass form misses the divergence term. For instance,
take a nonzero $\eta\in C_c^\infty(B_1(0))$ and an interior point $x_0$.
For small $r>0$ the field $v_r(x)=\eta((x-x_0)/r)e_1$ is supported in
$\Omega$. The ratio $\|\nabla\cdot v_r\|_0/\|v_r\|_0$ equals
$r^{-1}\|\partial_1\eta\|_0/\|\eta\|_0$ and tends to infinity.

**The inf–sup bound.** Fix an arbitrary $q\in L^2(\Omega)$. By Lax–Milgram
there is a unique $\phi\in H^1_0(\Omega)$ such that

$$
(\nabla\phi,\nabla w)=(q,w)\qquad\forall w\in H^1_0(\Omega).
$$

Choose $v_q=\nabla\phi$. Testing with $w\in C_c^\infty(\Omega)$ gives
$-\nabla\cdot v_q=q$ in distributions. Since $q\in L^2(\Omega)$, this
already proves $v_q\in V$. Testing with $w=\phi$ gives

$$
\|\nabla\phi\|_0^2=(q,\phi)
\le C_P\|q\|_0\|\nabla\phi\|_0,\qquad
\|v_q\|_V^2=\|\nabla\phi\|_0^2+\|q\|_0^2
\le (1+C_P^2)\|q\|_0^2 ,
$$

where $C_P$ is the Poincaré constant on $H^1_0(\Omega)$.
For $q\ne0$, $b(v_q,q)=\|q\|_0^2$ and therefore

$$
\inf_{q\ne0}\sup_{v\ne0}
\frac{|b(v,q)|}{\|v\|_V\|q\|_0}
\ge \frac{1}{\sqrt{1+C_P^2}} .
$$

Section 2 applies with $\alpha=1$, $f=0$ and $\langle g,q\rangle=-(s,q)$.
The weak Poisson solution and its negative gradient satisfy the mixed
equations, so uniqueness identifies the two solutions. The proof uses
only the Laplacian of $\phi$ in $L^2$, even when individual second
derivatives fail to belong to $L^2$.

### Stokes requires a velocity lift with zero trace

For homogeneous velocity data on the whole boundary, set

$$
V=H^1_0(\Omega)^d,\quad \|v\|_V=|v|_1,\qquad
Q=L^2_0(\Omega)=\{q\in L^2(\Omega):\int_\Omega q=0\},\quad
\|q\|_Q=\|q\|_0.
$$

Poincaré's inequality makes $V$ complete in this norm.
For constant $\nu>0$, take $g=0$ and

$$
a(u,v)=2\nu(\varepsilon(u),\varepsilon(v)),\qquad
\varepsilon(v)=\tfrac12(\nabla v+(\nabla v)^\top),\qquad
b(v,q)=-(q,\nabla\cdot v).
$$

We have $\|A\|\le2\nu$ and
$\|B\|\le\sqrt d$ by Cauchy–Schwarz. Since
$\int_\Omega\nabla\cdot v=0$ by density, $\nabla\cdot v\in Q$.
Taking $q=\nabla\cdot v$ shows that $Z$ consists precisely of
divergence-free velocities.

**The two viscous forms.** For $u,v\in V$,

$$
2(\varepsilon(u),\varepsilon(v))
=(\nabla u,\nabla v)+(\nabla\cdot u,\nabla\cdot v).
$$

Indeed, the cross term in the expansion is
$\sum_{i,j}\int_\Omega\partial_j u_i\,\partial_i v_j$.
For smooth compactly supported fields, integrating first in $x_j$ and
then in $x_i$ gives $\sum_{i,j}\int_\Omega\partial_i u_i\,\partial_j v_j$.
Density proves the identity. Thus $a(v,v)\ge\nu|v|_1^2$ on all of $V$.
For $u\in Z$ we recover $\nu(\nabla u,\nabla v)$ from Lecture 10.
Lab 10 uses $2\nu=1$. The extra divergence term can survive discretization.

**The gradient test can violate the boundary condition.** Repeating the
Poisson construction would require $\phi\in H^2(\Omega)$ to obtain
$\nabla\phi\in H^1(\Omega)^d$. Even a smooth solution can fail the trace
requirement. On $(0,1)^2$ take

$$
\phi(x,y)=\sin(2\pi x)\sin(\pi y),\qquad
q=-\Delta\phi=5\pi^2\phi .
$$

Here $q$ has zero mean and $\phi$ vanishes on the whole boundary, yet
$\partial_x\phi(0,y)=2\pi\sin(\pi y)$. Thus the gradient solves the
divergence equation but is inadmissible as a Stokes test.

**External result used here.** The divergence maps $H^1_0(\Omega)^d$
onto $L^2_0(\Omega)$ under the domain assumptions above. We use the
$p=2$ case of {cite:ts}`ErnGuermond2004`, Lemma B.69 and Remark B.70,
without proof. By open mapping, for every $q\in Q$ we can choose $v_q\in V$
such that $\nabla\cdot v_q=-q$ and $|v_q|_1\le C_\Omega\|q\|_0$.
For $q\ne0$ this gives

$$
\sup_{v\ne0}\frac{|b(v,q)|}{|v|_1}
\ge\frac{\|q\|_0^2}{|v_q|_1}\ge C_\Omega^{-1}\|q\|_0 .
$$

The theorem now yields a unique velocity and mean-zero pressure for every
$f\in V'$. In particular $|u|_1\le\|f\|_{V'}/\nu$ and
$\|p\|_0\le 3 C_\Omega\|f\|_{V'}$.

## 4. Discretization changes the kernel

Take finite-dimensional conforming subspaces $V_h\subset V$, $Q_h\subset Q$.
Use exact restrictions of both forms and both loads. Define
$B_h v_h=(Bv_h)|_{Q_h}$ and

$$
\begin{aligned}
Z_h&=\{v_h\in V_h:b(v_h,q_h)=0\ \forall q_h\in Q_h\},\\
\beta_h&=\inf_{0\ne q_h\in Q_h}\ \sup_{0\ne v_h\in V_h}
\frac{|b(v_h,q_h)|}{\|v_h\|_V\|q_h\|_Q}.
\end{aligned}
$$

We always have $Z\cap V_h\subseteq Z_h$. For Stokes, $v_h\in Z_h$ means
that the $L^2$ projection of $\nabla\cdot v_h$ onto $Q_h$ vanishes.
If $\nabla\cdot V_h\subseteq Q_h$, we can test with the divergence itself.
For continuous Taylor–Hood pressures, derivatives of the velocity can
jump across edges, so this test is generally unavailable.

**Exercise for home (mixed Poisson).** Suppose a conforming flux space
satisfies $\nabla\cdot V_h=Q_h$. Prove $Z_h\subseteq Z$ and $\beta_h>0$
on each mesh. Identify the additional norm estimate on a discrete right
inverse needed to obtain a bound independent of $h$.

**Uniform stability.** Assume there are $\alpha_0,\beta_0>0$ independent of
$h$ such that

$$
a(z_h,z_h)\ge\alpha_0\|z_h\|_V^2\quad\forall z_h\in Z_h,\qquad
\beta_h\ge\beta_0 .
$$

For Stokes the first inequality follows on all of $V_h$. The second depends
on the pair. In matrix terms $\beta_h>0$ is equivalent to full row rank
of the divergence matrix in bases of $V_h$ and $Q_h$. This follows from
injectivity of $B_h^*$ and compactness of the unit sphere in $Q_h$.
Full row rank on each mesh alone gives no uniform lower bound.

**Quasi-optimality.** Apply Section 2 on $X_h=V_h\times Q_h$ with
arbitrary discrete data. Its estimates give
$\|\mathcal K_h^{-1}\|_{X_h'\to X_h}\le C_s$, with $C_s$ depending only
on $\alpha_0,\beta_0,\|A\|$. In particular, for every $y_h\in X_h$,

$$
\|y_h\|_X\le C_s\sup_{0\ne t_h\in X_h}
\frac{|\mathcal A(y_h,t_h)|}{\|t_h\|_X}.
$$

Let $x=(u,p)$ and $x_h=(u_h,p_h)$ be the continuous and discrete solutions.
For arbitrary $w_h\in X_h$ take $y_h=x_h-w_h$.
Galerkin orthogonality gives
$\mathcal A(x_h-w_h,t_h)=\mathcal A(x-w_h,t_h)$.
Thus $\|x_h-w_h\|_X\le C_s\|\mathcal K\|\|x-w_h\|_X$.
The off-diagonal operator $(u,p)\mapsto(B^*p,Bu)$ has norm at most
$\|B\|$ since $\|B^*\|=\|B\|$ and we use the Hilbert product norm.
Hence $\|\mathcal K\|\le\|A\|+\|B\|$. The triangle inequality gives

$$
\boxed{\displaystyle
\|x-x_h\|_X\le(1+C_s\|\mathcal K\|)\inf_{w_h\in X_h}\|x-w_h\|_X .}
$$

The trial and test spaces for this BNB argument are both $X_h$.
The dimensions of $V_h$ and $Q_h$ may differ. Working on the product
also avoids assuming that $u_h-v_h\in Z_h$ for an arbitrary approximant
$v_h$. For $g\ne0$ this would require $B_hv_h=g|_{Q_h}$.

## 5. Three pairs separate the two stability conditions

**Board exercise.** On $(0,1)$ take $V=H^1(0,1)$ with the full $H^1$
norm, $Q=L^2(0,1)$ and

$$
a(u,v)=\int_0^1 uv,\qquad b(v,q)=\int_0^1 v'q .
$$

Both endpoints of $v$ are free. The kernel consists of constants, so
$a(z,z)=\|z\|_{H^1}^2$ on $Z$. The primitive $v(x)=\int_0^x q(s)\,ds$
satisfies $v'=q$ and $\|v\|_{H^1}\le\sqrt2\|q\|_0$ by Cauchy–Schwarz.
Thus the continuous problem satisfies both hypotheses.

On a uniform partition $x_i=ih$, $h=1/N$, write $P_k^c$ for continuous
piecewise polynomials of degree at most $k$ and $P_k^d$ for the unrestricted
piecewise space. For each pair below, first find $Z_h$, then look for a
pressure invisible to all discrete derivatives.

**Pair 1. $P_1^c/P_1^c$ admits a spurious pressure.** Choose $q_h(x_i)=(-1)^i$.
The mean of $q_h$ on each interval is zero, while $v_h'$ is constant there.
Hence $b(v_h,q_h)=0$ for every $v_h$ and $\beta_h=0$.
In fact the derivative space is $P_0^d$, of dimension $N$, and the pressure
space has dimension $N+1$. The alternating mode exhibits the missing test.

For completeness, the cell averages of a continuous piecewise linear
pressure can be prescribed arbitrarily. Given averages $m_i$, choose
$q_0=0$ and $q_{i+1}=2m_i-q_i$. Taking $m_i=v_h'|_{(x_i,x_{i+1})}$
shows that $Z_h$ consists of constants.

**Pair 2. $P_1^c/P_0^d$ satisfies both bounds.** Now $v_h'\in Q_h$, so
testing with it proves $Z_h=Z$. The primitive of every $q_h\in P_0^d$
belongs to $P_1^c$. The continuous calculation gives $\beta_h\ge1/\sqrt2$
on every mesh, and the kernel coercivity constant is one.

**Pair 3. $P_2^c/P_0^d$ loses uniform kernel coercivity.** Enlarging
$V_h$ preserves the lower bound for $\beta_h$. The constraint now reads

$$
0=\int_{x_i}^{x_{i+1}}z_h'=z_h(x_{i+1})-z_h(x_i)
$$

on every cell. All vertex values agree, but the midpoints are free.
On one interval set $z_h=t(1-t)$, $t=(x-x_i)/h$, and extend by zero.
This continuous bubble lies in $Z_h$ and has

$$
\|z_h\|_0^2=h/30,\qquad \|z_h'\|_0^2=1/(3h),\qquad
\frac{a(z_h,z_h)}{\|z_h\|_{H^1}^2}=\frac{h^2}{h^2+10}.
$$

The optimal coercivity constant on $Z_h$ is at most this quotient.
Each discrete system is invertible, since the mass form is positive
definite in finite dimension. Uniform stability fails as well. If the
inverse were uniformly bounded, any load on $Z_h$ could be extended
to $V_h$ with the same norm by orthogonal projection. Solving with
$g=0$ would then give a uniformly bounded inverse of the mass form
on $Z_h$. Its smallest eigenvalue in the $H^1$ inner product tends to
zero by the bubble calculation.

## 6. Fortin's lemma transfers the pressure bound

**Lemma.** Suppose the continuous pressure inf–sup bound holds with
constant $\beta>0$. Assume there are linear maps $\Pi_h:V\to V_h$ with

$$
b(v-\Pi_hv,q_h)=0\quad\forall v\in V,\ q_h\in Q_h,\qquad
\|\Pi_hv\|_V\le C_F\|v\|_V
$$

for a common $C_F>0$. Then $\beta_h\ge\beta/C_F$.

**Proof.** Fix $q_h$ and denote by $S_h(q_h)$ the supremum of
$|b(w_h,q_h)|/\|w_h\|_V$ over nonzero $w_h\in V_h$. For every $v\in V$,

$$
|b(v,q_h)|=|b(\Pi_hv,q_h)|
\le S_h(q_h)\|\Pi_hv\|_V\le C_F S_h(q_h)\|v\|_V .
$$

This also holds when $\Pi_hv=0$. Take the continuous supremum to get
$\beta\|q_h\|_Q\le C_F S_h(q_h)$. See also {cite:ts}`BoffiEtAl2013`,
Proposition 5.4.2.

**A Fortin map in one dimension.** For pair 2 take the nodal interpolant
$I_hv$. Point values exist for $H^1(0,1)$ functions, and the integral
of $(v-I_hv)'$ on each cell vanishes by the endpoint conditions.
Moreover $(I_hv)'$ is the cell average of $v'$, so
$\|(I_hv)'\|_0\le\|v'\|_0$. Since $v-I_hv$ vanishes at each left endpoint,
$\|v-I_hv\|_0\le h\|(v-I_hv)'\|_0\le h\|v'\|_0$ by orthogonal projection.
These estimates give a uniform $H^1$ bound. The same map works for pair 3.
Fortin's lemma controls precisely the condition shared by these two pairs.

### A checkerboard pressure on the laboratory grid

On a uniform grid of squares of side $h$ in $(0,1)^2$, take continuous
bilinear pressure with nodal values $q_{ij}=(-1)^{i+j}$. On each cell in
unit coordinates $(s,t)$ it equals $\pm(1-2s)(1-2t)$ and has zero mean.
For bilinear velocity, $\partial_x v_1$ depends only on $t$ and
$\partial_y v_2$ only on $s$. Integrating in the other variable gives
$b(v_h,q_h)=0$ cell by cell. Removing the constant leaves this mode intact.

A continuous biquadratic velocity can detect it. On two horizontally
adjacent cells use coordinates $(x,y)\in(0,2)\times(0,1)$ scaled by $h$.
Let $\phi(x)=1-|x-1|$ and set $v_h=(0,\phi(x)y(1-y))$, extended by zero.
Up to sign the pressure is $(1-2\phi(x))(1-2y)$. The pairing has magnitude

$$
h\left|\int_0^2(1-2\phi)\phi\,dx\right|
\int_0^1(1-2y)^2\,dy=h/9 .
$$

Detecting this one mode still leaves a uniform estimate for **all**
pressures to prove. Section 7 supplies it for the grids of Lab 10.

### The smallest generalized eigenvalue gives the discrete constant

Let $\{\varphi_j\}$ be a basis of velocities with zero trace and
$\{\psi_i\}$ a basis of mean-zero pressures on the mesh.
Write $G$ for the velocity Gram matrix of $(\nabla u,\nabla v)$,
$M_p$ for the pressure mass matrix and $B_{ij}=b(\varphi_j,\psi_i)$.
For pressure coefficients $P$, the Riesz representative of
$v_h\mapsto b(v_h,p_h)$ has coefficients $G^{-1}B^\top P$.
Its squared norm gives

$$
\beta_h^2=\lambda_{\min}=\min_{P\ne0}
\frac{P^\top BG^{-1}B^\top P}{P^\top M_p P},
\qquad BG^{-1}B^\top P=\lambda M_pP .
$$

With a full pressure basis impose $P^\top M_p\mathbf 1=0$, where
$\mathbf 1$ represents the constant function. A point constraint from a
direct solve selects a different representative and changes the norm
unless the mean is removed. Count every remaining zero eigenvalue.
Using the symmetric-gradient stiffness in place of $G$ measures stability
in its energy norm. A finite list of positive eigenvalues gives evidence
on the sampled grids. A uniform estimate requires a bound valid for the
whole family.

## 7. Further reading — A Fortin map for square Taylor–Hood grids

We prove the result for the specific meshes of Lab 10. Divide the unit
square into $N\times N$ equal squares with $N$ even and $h=1/N$.
Take continuous $Q_2^2$ velocities with zero trace and continuous $Q_1$
pressures of mean zero. Here $Q_k$ has degree at most $k$ in each variable.
Group the cells into $2\times2$ blocks $D$ with disjoint interiors.
The construction corrects a coarse approximation separately inside each
block. For background on this family see {cite:ts}`ErnGuermond2004`,
Section 4.2.5, and {cite:ts}`BoffiEtAl2013`, Section 8.8.2.

**Step 1. Local pressure gradients.** On the reference block
$\widehat D=(0,2)^2$ of four unit cells, let $S$ be the continuous
piecewise bilinear space and $Y$ the continuous piecewise biquadratic
vector space with zero trace on the block boundary. We claim that

$$
\int_{\widehat D} w\cdot\nabla q=0\quad\forall w\in Y,\quad q\in S
\quad\Longrightarrow\quad q\text{ is constant}.
$$

Test in each coordinate direction with the cell bubble
$s(1-s)t(1-t)$ extended by zero. Each component of the gradient is
affine on a cell, so its bubble-weighted average equals its value at
the centre by symmetry. A bilinear polynomial with zero gradient at
the centre has the form $c_K+d_K(1-2s)(1-2t)$.
The edge averages are all $c_K$, so continuity gives one common $c$.
Matching the linear traces across each shared edge reverses the sign
of $d_K$. The only remaining variation is a checkerboard. The two-cell
test of Section 6, supported in the bottom row, forces its coefficient
to vanish.

**Step 2. A local moment correction.** Let $E=\nabla S$ and let
$P_E:Y\to E$ be the $L^2$ orthogonal projection restricted to $Y$.
Step 1 says that the orthogonal complement of its range in $E$ is zero.
Thus $P_E$ is onto. Invert it on the $L^2$ orthogonal complement of its
kernel in $Y$ and compose with the projection of arbitrary $L^2$ fields
onto $E$. This defines a linear map $\widehat R:L^2(\widehat D)^2\to Y$
preserving all moments against $E$. Its $L^2$ to $H^1$ bound follows
from boundedness of the projection and finite dimensionality of the
fixed inverse.

Transport by composition with $F_D(\hat x)=x_D+h\hat x$ from the
reference block to each physical block with lower left corner $x_D$.
The gradient moment acquires the same factor $h$ on both sides.
The $H^1$ seminorm is invariant in two dimensions and the $L^2$ norm
scales by $h$. Hence the transported correction satisfies

$$
\int_D R_D r\cdot\nabla q_h=\int_D r\cdot\nabla q_h,\qquad
|R_D r|_{1,D}\le C h^{-1}\|r\|_{0,D}
$$

for every $r\in L^2(D)^2$ and every pressure restriction $q_h|_D$.

**Step 3. A coarse approximation absorbs the factor $h^{-1}$.**
Let $Jv$ be continuous bilinear on the coarse blocks. Assign each
interior coarse vertex the average of $v$ over its incident blocks
and each boundary vertex zero, component by component. Write $\omega_D$
for the union of blocks sharing at least a vertex with $D$, including $D$.
We need

$$
\|v-Jv\|_{0,D}+h|Jv|_{1,D}\le Ch|v|_{1,\omega_D}.
$$

Each interior coefficient is bounded by $Ch^{-1}\|v\|_{0,\omega_D}$
by Cauchy–Schwarz. The four shape functions have $L^2$ norms bounded
by $Ch$ and $H^1$ seminorms bounded by $C$. Thus
$\|Jv\|_{0,D}+h|Jv|_{1,D}\le C\|v\|_{0,\omega_D}$.
For a block with all vertices interior, subtract the patch mean before
using this bound, since $J$ reproduces constants there. Patch Poincaré
gives the claim. If a vertex is on the boundary, $v$ has zero trace
on a full outer side of the rectangular patch. Integrating from that
side gives $\|v\|_{0,\omega_D}\le Ch|v|_{1,\omega_D}$ directly.
All patches have side lengths between $2h$ and $6h$ and bounded overlap.

**Step 4. Assembly.** Extend each correction by zero and define

$$
\Pi_hv=Jv+\sum_D R_D((v-Jv)|_D).
$$

It lies in $V_h$ because every correction has zero block trace.
Since $q_h$ is continuous and $v-\Pi_hv$ vanishes on the outer boundary,
global integration by parts gives
$b(v-\Pi_hv,q_h)=(v-\Pi_hv,\nabla q_h)=0$ by Step 2.
On each block $|\Pi_hv|_{1,D}\le C|v|_{1,\omega_D}$ by Steps 2–3.
Squaring and summing gives $|\Pi_hv|_1\le C_F|v|_1$ with $C_F$
independent of $N$. Fortin's lemma proves uniform stability.

**Error rates.** For $u\in H^3(\Omega)^2\cap V$ and $p\in H^2(\Omega)\cap Q$,
the estimate of Section 4 gives

$$
|u-u_h|_1+\|p-p_h\|_0\le Ch^2\big(|u|_3+|p|_2\big).
$$

Indeed the nodal interpolants on the reference square are bounded by
Sobolev embedding and reproduce all total-degree polynomials through
degrees two and one, respectively. The Bramble–Hilbert and scaling
argument of [Lecture 3](lecture-03.md), Sections 4–5, gives the two
$h^2$ bounds cell by cell. Subtracting the interpolated pressure mean
is orthogonal projection onto $Q$ and cannot increase its error.
The constant may depend on $\Omega$, $\nu$ and the fixed degrees.
The estimate assumes exact integration and solves. The refinement
experiment also includes quadrature and algebraic errors.
