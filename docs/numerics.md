# Acoustic discretisation and inverse methods

## Physical problem

For small perturbations around rest, constant density $\rho$ and bulk
modulus $B(x,z)$, linear momentum and compressibility give
$\rho \mathbf v_t=-\nabla u$ and $u_t=-B\nabla\cdot\mathbf v$ for
pressure $u$ and particle velocity $\mathbf v$. Differentiate the second
equation in time and insert the first. With $c^2=B/\rho$, divide by
$c^2$ and add prescribed forcing and a linear loss term,

$$
m u_{tt}+\eta u_t-\nabla^2u=s,\qquad m=c^{-2}>0,\qquad\eta\geq0 .
$$

The medium is isotropic, stationary during a shot and invariant out of plane.
This omits variable-density fluxes, elastic modes and nonlinear effects.
For length unit $L$, seconds and pressure unit $P$, $m$ has units
$\mathrm{s}^2/L^2$, $\eta$ has $\mathrm{s}/L^2$ and $s$ has $P/L^2$.
A two-dimensional point emitter describes a line in three dimensions.
Matching a synthetic trace cannot establish a physical source calibration.

## Derivation

Use $x_i=i h_x$, $z_j=j h_z$ including both ends, $t_n=n k$.
A symmetric second derivative has the form
$[a_0 u_i+\sum_{r=1}^R a_r(u_{i-r}+u_{i+r})]/h^2$.
Taylor expansion cancels odd powers. Constants require
$a_0+2\sum a_r=0$, curvature requires $\sum r^2 a_r=1$, and cancelling
the fourth moment requires $\sum r^4 a_r=0$. Hence

| Radius | Centre | First neighbours | Second neighbours | Leading derivative error |
|---|---:|---:|---:|---|
| 1 | −2 | 1 | 0 | $h^2 u^{(4)}/12$ |
| 2 | −5/2 | 4/3 | −1/12 | $-h^4 u^{(6)}/90$ |

Add independent x and z contributions to obtain $L_h$ with five or nine
points. The stencil has no diagonal neighbours. It needs one or two layers
of exterior data. Define $K=-L_h$. The centred acceleration has error
$k^2 u_{tttt}/12+O(k^4)$. For dissipation choose the forward velocity
$(u^{n+1}-u^n)/k$ so that the new increment sees the loss. The error
is $k u_{tt}/2+O(k^2)$, which reduces the time order wherever loss is
present. Multiplication by $k^2$ gives the local equation

$$
(m+k\eta)(u^{n+1}-u^n)=m(u^n-u^{n-1})+k^2(L_h u^n+s^n).
$$

All quantities on the right are available. Divide pointwise, then rotate
three planes. The differential residual is the sum of the time errors
weighted by $m,\eta$ minus the two spatial derivative errors. For smooth
solutions in the stable regime expect order two in time without loss,
one with loss and order two or four in space. A discontinuous material,
a singular emitter, a boundary closure or interpolation can dominate
these estimates. Measure them separately.

For initial displacement $g$ and velocity $b$, take $u^0=g$ and
$u^1=g+kb+k^2(L_hg+s^0-\eta b)/(2m)$ or supply two exact initial
planes to isolate propagation error. A quiet shot starts with two zero
planes. A pressure-release wall fixes both end nodes to zero and uses
odd exterior reflection, e.g. $u_{-1}=-u_1$. Sine modes are exact
eigenvectors of this discrete closure. Zero extension outside the grid
instead updates the edge nodes themselves. That closure reflects too,
with different effective wall positions. A quadratic sponge adds loss
inside the domain. Its finite width and the impedance change can both
leave reflections. Reflection must be measured for the chosen pulse.

## Stability, energy and dispersion

Consider first constant $c$, no forcing and no loss. For a plane wave with
$\theta_d=\xi_d h_d$ and $q_d=\sin^2(\theta_d/2)$, the symbol of $K$ is

$$
\lambda=4\sum_{d=x,z}\frac{q_d(1+\alpha q_d)}{h_d^2},
\qquad\alpha=0\ \text{or}\ 1/3
$$

for orders two and four respectively. The temporal characteristic polynomial
is $r^2-(2-c^2 k^2\lambda)r+1=0$. Unit-modulus roots require
$c^2k^2\lambda\le4$. Exclude equality because the repeated root $-1$
admits linear growth. Maximising over both directions gives the sufficient
restriction

$$
C=c_{\max} k\sqrt{h_x^{-2}+h_z^{-2}}
< (1+\alpha)^{-1/2} = 1 \ \text{or}\ \sqrt{3}/2.
$$

For heterogeneous media write the diagonal matrices $M,D$ for $m,\eta$,
$v^+=(u^{n+1}-u^n)/k$, $v^-=(u^n-u^{n-1})/k$,
$\bar v=(v^++v^-)/2$. Since $v^+=\bar v+k\delta_{tt}u/2$,
the update is centred in velocity with effective mass $\hat M=M+kD/2$.
Dot with $\bar v$ and use symmetry of $K$ to obtain

$$
E^{n+1/2}=\tfrac12\langle v^+,\hat M v^+\rangle+
\tfrac12\langle u^n,K u^{n+1}\rangle,\qquad
\frac{E^{n+1/2}-E^{n-1/2}}{k}
=\langle s^n,\bar v\rangle-\langle\bar v,D\bar v\rangle .
$$

The inner product includes cell area. Writing the potential term in terms
of the midpoint field replaces the kinetic matrix by
$\hat M-k^2 K/4$. Both closures are symmetric on the free nodes.
Odd-reflected Dirichlet modes obey the symbol bound. Zero extension
restricts the infinite stencil to a principal submatrix, with the same
upper bound by extending vectors by zero. Thus the maximum-speed criterion
makes the energy positive and loss dissipative even for variable $m$.
The finite-grid limit can be slightly larger. The check is conservative.

For a resolved Fourier component, $\omega_h=(2/k)\arcsin(ck\sqrt\lambda/2)$.
The phase speed is $\omega_h/|\boldsymbol\xi|$ and group velocity is its
frequency gradient with respect to wave vector. Axial and oblique waves
of equal wavelength see different symbols. At small wavenumbers the
negative spatial phase error competes with a positive time error.
A single fixed-CFL refinement can hide the spatial order or cancel errors.
Use exact modal frequencies to separate the effects.

## Acquisition

For fractional cell coordinates $(a,b)$ use the tensor product of
$(1-a,a)$ and $(1-b,b)$. The four weights sum to one, reproduce affine
fields and place the centroid at the requested position. At an upper end
use the last cell with fractional position one. Sampling is the transpose
of deposition for unweighted Euclidean products. For a point of fixed
integrated strength $Q(t)$, discretising a spatial delta requires
$s_{ij}=Q w_{ij}/(h_xh_z)$. Omitting that factor instead specifies a
grid load whose integrated strength changes with resolution. Dense
manufactured forcing uses the former update equation with physical
source density supplied at each node. Use a smooth Ricker pulse
$(1-2p^2)e^{-p^2}$, $p=\pi f(t-1.5/f)$, for the shot experiments.

Physical modelling error remains even in a converged solve. Truncation can
be measured by refinement against a smooth exact solution, implementation
error by independent stencil, mode and bookkeeping checks, and roundoff by
repeating the same discrete problem at two precisions. A backend comparison
alone cannot separate them.

## Survey convention

Use $d=\eta$ and $W_s$ for the sparse vector of the four source weights.
The dense right-hand side above is zero during a shot. The sparse kick
comes **after** the damped update, with no area factor. Relative to
a dense load of equal nodal amplitude, this increases the local kick by
$1+k\eta/m$ in a sponge. Each corner uses its own mass.

Collect the terms multiplying the new field. The resulting update,
including WaveSleuth's subsequent source injection and sampling, is

$$
\begin{aligned}
\tilde u^{n+1} &= u^n + \frac{m (u^n-u^{n-1})+k^2 L_h u^n}{m+kd},\\
u^{n+1} &= \tilde u^{n+1} + \frac{k^2}{m}\sum_s W_s q_s(nk),\\
r_p[n] &= W_p^T u^{n+1}.
\end{aligned}
$$

All divisions by spatial fields are pointwise. In particular, a source in
the sponge still uses $k^2/m$. The generated Devito code embeds the **construction**
value of $k^2$ as a float literal (`2.25e-6F` on the challenges), while
the stencil takes a runtime `dt`. A different time step requires rebuilding
the source samples and operator. The acceleration is second-order in time
for smooth fields. The damping difference is first-order wherever $d>0$.

* **Space and boundaries.** Every physical node, including an edge, gets
  updated. With interior sources, exterior halo values stay zero. The plain
  boundary therefore reflects waves. For `sponge`, let $b$ be the minimum
  node distance to the four edges and $w$ the requested integer width capped
  at $\lfloor\min(N_x,N_z)/2\rfloor-1$. For positive width and strength
  $A$, $d=A\max(0,1-b/w)^2$. All other cases give zero. This taper acts
  inside the physical grid and can still reflect. The circle and ellipse
  challenges use $w=5$, $A=12$. The mask challenge disables the sponge.

* **Indexing.** Start with $u^0=u^1=0$ and a zero receiver array. The
  operator runs $n=1,\ldots,N_t-2$ inclusive. Trace row $n$ is labelled
  $nk$ but samples the **newly injected field at index $n+1$**. Source
  samples 0 and $N_t-1$ are unused. Trace rows 0 and $N_t-1$ stay zero
  before observation noise. For `circle-easy` the final field is at index
  359 and the final computed receiver row is 358. This offset matters for
  arrival times and compatibility tests.

## Storage and shot semantics

Devito generated C with float32 fields, coordinates, arithmetic and scalar
parameters. The local compiler flags included `-O3 -march=native -ffast-math`
and the kernel enabled denormal flushing. Expect rounding differences across
compilers. The dense loop traverses `x` then contiguous `z`, followed by sparse
injection and receiver loops **every step**. The three loops correspond to
Devito profiler sections 0, 1 and 2.

| Devito buffer for one circle-easy shot | Allocated float32 shape | Bytes |
| --- | --- | ---: |
| `u` rolling or saved | (3,60,60) or (360,60,60) | 43,200 or 5,184,000 |
| `m` | (60,60) | 14,400 |
| `damp` | (52,52) | 10,816 |
| `src`, `rec` | (360,1), (360,10) | 1,440 + 14,400 |
| Point coordinates | (1,2), (10,2) | 8 + 80 |

These arrays alone total 84,344 or 5,225,144 bytes. The four-node halo on
each side of `m` and `u` exceeds the stencil radius of two. The wavefield
view has byte strides (14,400, 240, 4). With saving off, plane indices
wrap modulo three. With saving on, all times are allocated even though
only a copy of the last field and snapshots every `max(1, nt // 12)` steps
from index zero are returned.

`simulate_world` applies any observation errors after propagation using
a seeded NumPy generator, in order of multiplicative gains per shot/channel,
integer zero-filled shifts per trace, receiver dropout shared across shots
(at least one kept), then additive Gaussian noise scaled by global RMS.
The RMS for entirely zero input defaults to 1, otherwise the scale uses
a floor of $10^{-12}$. Dropped channels can therefore contain noise.
Direct engine calls used for candidate predictions stay clean.
[NPZ storage](../src/wavesleuth_devito/io.py) compresses float32 arrays,
using empty arrays for absent fields, plus the world JSON and shot mode.

### Two reproducible failures outside the canonical presets

The optional `--probe-limits` flag of [check_forward_contract.py](../tools/check_forward_contract.py) reports diagnostics separately from
the agreement checks.

1. **Upper-edge injection.** Validation allows a source at $(1,0.5)$ on
   a 17 × 17 unit grid. The sparse guard allows a neighbour one node beyond
   the domain. Even a zero-weight contribution can divide by the zero
   `m` halo there and contaminate the field. The probe returned 152
   nonfinite trace samples out of 160. Use interior sources for Devito. Native deposition at the upper
   endpoint uses the last legal cell with weight one.
2. **High-order instability.** Validation rejects
   $C=v_{\max} k\sqrt{h_x^{-2}+h_z^{-2}}>0.85$ irrespective of order.
   For a homogeneous undamped Fourier mode with $-L_h$ eigenvalue
   $\lambda$, the recurrence requires $k^2v^2\lambda\le4$.
   Evaluating each one-dimensional stencil at alternating signs gives
   $h^2\lambda_{\max}$ of $4$, $16/3$ and $272/45$ for orders 2, 4
   and 6 on the infinite grid. Hence the corresponding limits on $C$
   are 1, 0.8660 and 0.8135. In the 41 × 41 constant-velocity probe at
   $C=0.84$, peak receiver magnitude over 128 samples was 0.0002447 at
   order four and $1.60\times10^{13}$ at order six. Both passed the
   guard. The true challenge models use order four at $C=0.2380$
   (circle and ellipse) or 0.2473 (mask). Restrict comparisons to orders two and four.

## Derivatives with respect to squared slowness

Throughout a differentiation the acquisition, wavelet, grid, time step,
damping and set of free wave nodes are fixed. The model is a positive
array $m=c^{-2}$, independent of the wave state. A hard shape can supply
an initial field or generate synthetic observations. Its boundary is
never differentiated. We differentiate the real arithmetic of the
[implemented update](#survey-convention) at the stored coefficients.
Floating-point rounding, CFL rejection and clipping a trial model are
outside this map.

### From perturbation to a discrete tangent

Write $A(m)=m\partial_{tt}+\eta\partial_t-\nabla^2$. Inserting
$m+h v$ and $u+h z+O(h^2)$ into $A(m)u=s$ with fixed $s$ gives
$A(m)z=-v\,u_{tt}$. The incident field drives a scattered field
through a distributed source. Keeping just $h z$ neglects repeated
scattering by the perturbation, the first Born approximation. The
initial data for $z$ vanish because both starting planes are fixed.
At the receivers this gives $F(m+hv)=F(m)+hJ(m)v+O(h^2)$.

To obtain the actual Jacobian, restrict to the free wave nodes and put
$M=\mathrm{diag}(m)$, $E=k\,\mathrm{diag}(\eta)$, $D=M+E$ and
$L=L_h$. Let $a_n$ be the sum of the **post-step** source kicks
$k^2 W_s q_s(nk)/m$ in this gather. If $R$ samples receivers,
then for $1\le n\le S=N_t-2$,

$$
u^{n+1}=u^n+D^{-1}[M(u^n-u^{n-1})+k^2Lu^n]+a_n,\qquad
F(m)_n=R u^{n+1}.
$$

Differentiate the quotient and the source separately. At fixed input
states the local derivative times $D$ is the diagonal field

$$
H_n=(u^n-u^{n-1})-(u^{n+1}-u^n-a_n)-D M^{-1}a_n
    =(u^n-u^{n-1})-(u^{n+1}-u^n)-E M^{-1}a_n .
$$

The last correction accounts for differentiating the $1/m$ in each
sparse kick. Using only a second time difference misses this term
inside the sponge. Ordered coincident sources each contribute.
Define $A=I+D^{-1}(M+k^2 L)$ and $B=-D^{-1}M$. The tangent recurrence is

$$
z^0=z^1=0,\qquad
z^{n+1}=Az^n+Bz^{n-1}+D^{-1}(H_n\odot v),\qquad
(Jv)_n=R z^{n+1}.
$$

Both endpoint trace rows are constant zeros. A fixed nonzero observation
in either row adds loss but has zero derivative. Simultaneous acquisition
uses one incident field with all sources. Sequential shots have separate
fields and form consecutive blocks of $F$.

### Transposing the actual time loop

Use unweighted Euclidean sums over all model entries and over all
gather, time and receiver entries. These are the coordinates of the
least-squares problem. Using the energy inner product above would require
a corresponding conversion of the model gradient. The transpose of
bilinear sampling adds each residual into the same four nodes with the
same weights. Duplicated receivers add, including at a source node.

Let $p_n$ be the total cotangent of $z^{n+1}$ for data seed $w$.
Transposing each path from this state to future observations gives
$p_n=R^T w_n+A^T p_{n+1}+B^T p_{n+2}$ with
$p_{S+1}=p_{S+2}=0$. Zero extension is a symmetric stencil restriction.
At a fixed Dirichlet wall remove the endpoint rows and columns, drop
source and receiver contributions to those nodes and set the exterior
second neighbour to the negative of the adjacent interior node. This
changes a diagonal entry, preserving symmetry on the free subspace.
Thus $A^T=I+(M+k^2 L)D^{-1}$. The order matters since $L$ generally
does not commute with $D^{-1}$.

Set $\lambda_n=D^{-1}p_n$ and apply the transpose in descending $n$.
After this change of variables the verified homogeneous update can be
reused with reversed state indices,

$$
\lambda_n=A\lambda_{n+1}+B\lambda_{n+2}+D^{-1}R^Tw_n,\qquad
J^Tw=\sum_{\mathrm{gathers}}\sum_{n=1}^S H_n\odot\lambda_n .
$$

This derivation explains the different sparse load, the time alignment
and the scaling of the adjoint. A plain forward solve in reverse order
would use the wrong injection and correlation. No initial terms remain
because $z^0,z^1$ vanish. With $r=F(m)-d_{\rm obs}$, the objective
$\Phi=\tfrac12 r^Tr$ has gradient $J^Tr$. For fixed diagonal data
weights $W$, $\Phi_W=\tfrac12\|Wr\|^2$ uses the seed $W^TWr$.
The native sums use double precision for the loss. Fixing model entries
projects the resulting gradient onto the variable region. Waves still
propagate across that region's boundary.

## Conjugate gradients

Let $A$ be a real symmetric positive definite (SPD) map on the free
parameters, $Ax_*=b$, and $r=b-Ax$. Completing the square in the
quadratic energy gives

$$
q(x)=\tfrac12 x^TAx-b^Tx,\qquad q(x)-q(x_*)=\tfrac12\|x-x_*\|_A^2 .
$$

Start at $x_0=0$ with $p_0=r_0=b$. Minimising $q(x_k+\alpha p_k)$
gives $\alpha_k=p_k^Tr_k/(p_k^TAp_k)$ and the updates

$$
x_{k+1}=x_k+\alpha_k p_k,\qquad r_{k+1}=r_k-\alpha_k Ap_k .
$$

This makes $r_{k+1}$ orthogonal to $p_k$. Requiring $p_i^TAp_k=0$
for $i<k$ preserves orthogonality of the new residual to all earlier
directions. Thus the new iterate minimises energy on their combined
span. Write $p_k=r_k+\beta_{k-1}p_{k-1}$. Then $p_k^Tr_k=r_k^Tr_k$
and the directions span the residuals. To construct the next direction,
observe that $Ap_i=(r_i-r_{i+1})/\alpha_i$ is already orthogonal to
$r_{k+1}$ for $i<k$. Only the most recent direction needs removing in
the $A$ inner product. Substitution gives

$$
p_{k+1}=r_{k+1}+\beta_k p_k,\qquad
\beta_k=-\frac{r_{k+1}^TAp_k}{p_k^TAp_k}
       =\frac{r_{k+1}^Tr_{k+1}}{r_k^Tr_k}.
$$

Until convergence these independent directions span the growing Krylov
space generated by $b,Ab,\ldots,A^kb$. Exact arithmetic therefore needs
at most the dimension of the space. In an eigenbasis each error
component is multiplied by a polynomial $P_k$ of degree at most $k$
with $P_k(0)=1$. Minimising the energy norm does at least as well as
using the Chebyshev polynomial mapped to the spectral interval and
normalised at zero. This bounds the energy error ratio by
$2[(\sqrt\kappa-1)/(\sqrt\kappa+1)]^k$ for $\kappa=\lambda_{\max}/\lambda_{\min}$.
Clustered eigenvalues can give much faster convergence. The Euclidean
residual need not decrease on every step. For nonzero $b$ a relative
residual $\epsilon$ only guarantees relative Euclidean solution error
at most $\kappa\epsilon$, by applying $A^{-1}$ to $r$ and $A$ to $x_*$.

### Fixed preconditioning

For an SPD preconditioner $M=CC^T$ set $x=C^{-T}y$. Ordinary CG on
$C^{-1}AC^{-T}y=C^{-1}b$ uses the transformed residual $C^{-1}r$.
Pull its direction back to model coordinates and put $z=M^{-1}r$,
$\rho=r^Tz$. The transformed squared residual norm is $\rho$ and the
direction curvature is unchanged. This gives PCG with $p_0=z_0$,

$$
\alpha_k=\frac{\rho_k}{p_k^TAp_k},\qquad
\beta_k=\frac{\rho_{k+1}}{\rho_k},\qquad
p_{k+1}=z_{k+1}+\beta_k p_k.
$$

Only applications of $A$ and $M^{-1}$ are needed. With $M=I$ this is
the original recurrence. The transformed spectrum now controls the
bound. A variable inner solve stopped at its own tolerance generally
fails the fixed linear map assumption.

### Finite precision and stopping

The [CPU implementation](../native/src/krylov.cpp) uses FP64 products
and sums even with FP32 vectors. Updates round back to vector precision.
Recursive residuals can drift from $b-Ax$ and directions can lose
conjugacy. Check $\|b-Ax\|_2\le\max(\mathrm{atol},\mathrm{rtol}\|b\|_2)$
at predicted convergence and at exit. A failed convergence check
replaces the residual and starts a new search direction if budget
remains. The history preserves the recursive norms for diagnosis.
A zero right hand side requires no operator application. An update
that leaves the entire iterate unchanged signals stagnation unless the
explicit residual passes. Invalid curvature, nonpositive $r^Tz$ for
a nonzero residual or nonfinite recurrence values signal breakdown.
These checks cannot prove symmetry or definiteness of an arbitrary
supplied map.

## Regularised imaging of a change

Use a fixed, known baseline $m_0=c_0^{-2}$ and two aligned surveys.
Write $d=d_{\rm monitor}-d_{\rm baseline}$ and $J=F'(m_0)$. If receiver
noise in each survey is independent with variance $\sigma^2$, subtraction
doubles the variance. Shared bias cancels only when it is unchanged.
The Born approximation also leaves a deterministic error of order
$\|\delta m\|^2$. Reconstruct a **change in squared slowness**, with
no conversion to speed until $m_0+\delta m$ has been checked for
positivity. A signed change need not itself be positive.

Let $P$ extend the vector of free parameters $x$ by zero into fixed
cells. Define $G$ by oriented differences $(u_j-u_i)/h_{ij}$ across
nearest-neighbour faces. Let $D_f$ be a diagonal matrix of nonnegative
face weights, initially the identity. With $L=G^TD_fG$ and $u=Px$ set

$$
q(x)=\tfrac12\|Ju-d\|_2^2+
      \tfrac\lambda2\|D_f^{1/2}Gu\|_2^2+\tfrac\mu2\|u\|_2^2.
$$

For any direction $s$, differentiating each squared norm pairs its
residual with $JPs$, $D_f^{1/2}GPs$ or $Ps$, respectively. Setting the
coefficient of $s$ to zero gives the normal equations

$$
 Hx=b,\qquad H=P^T(J^TJ+\lambda L+\mu I)P,\qquad b=P^TJ^Td.
$$

Thus a product takes one tangent and one transpose plus a local stencil.
Never mask a propagating wavefield. A face next to a fixed model cell
penalises departure from zero change across that face. If the model
fills the grid there is no penalty beyond the outermost cells.

### Identifiability, conditioning and scale

Stack $B=[JP;\sqrt{\lambda}D_f^{1/2}GP;\sqrt{\mu}P]$ vertically and
use data $[d;0;0]$. A finite-dimensional least-squares minimiser always
exists by projection onto the range of $B$. The Hessian $B^TB$ is
symmetric and positive semidefinite. Uniqueness requires a trivial
common null space of the terms with nonzero weight. With $\mu=0$ and
$\lambda>0$, differences leave a constant on each connected component
of positive faces. An adjacent fixed cell can pin such a constant.
Without such pins the data must distinguish those modes. Poorly
illuminated modes can remain nearly invisible even with many receivers.
The production solver requires $\mu>0$, giving
$s^THs\ge\mu\|s\|^2$ on the active space. Uniqueness of this penalised
estimate does not imply that the measurements identify every cell.

For full column rank, $\kappa_2(H)=\kappa_2(B)^2$. Applying $B^TB$
implicitly avoids storing and rounding a dense Gram matrix, but retains
the squared singular-value ratio. Even a small relative residual can
give relative solution error up to that ratio times the residual.
With $D_f=I$ the largest eigenvalue of $L$ is bounded by
$4(h_x^{-2}+h_z^{-2})$ from the sum of absolute row entries.
Refining the grid increases the highest resolvable spatial frequency
and the stiffness of the smoothness term. For the magnitude penalty
alone each right singular component has signal gain
$\sigma_j^2/(\sigma_j^2+\mu)$ and noise gain
$\sigma_j/(\sigma_j^2+\mu)$. Smoothing also attenuates oscillatory
features, potentially merging distinct targets. Its eigenvectors need
not coincide with those of the data operator.

The implementation uses Euclidean sums of samples and cells. To model
continuous integrals with time weight $k$ and cell area $h_xh_z$, divide
the objective by $k$ and multiply both continuum penalty strengths by
$h_xh_z/k$ for the same sensors. Averaging instead over $n_d$ samples
and $n_m$ model cells gives the factor $n_d/n_m$. Include receiver
quadrature or noise weights separately if needed. Scaling both $J$ and
$d$ by $a$ requires multiplying both penalties by $a^2$. Retune after
changing the survey, wavelet or parameter units.

### Finite-volume regularisation

Assign one equal-area control volume centred on each model sample.
For this prior the outer faces are half a spacing beyond the first and
last acoustic nodes. This convention preserves symmetry in the same
Euclidean inner product as the imaging solver. For adjacent cells with
piecewise constant $D_i,D_j$, continuity of flux through the two half
cells gives resistance $h/(2D_i)+h/(2D_j)$. The outward flux density
from $i$ is $D_{ij}(u_i-u_j)/h$, with
$D_{ij}=2D_iD_j/(D_i+D_j)$, or zero if either side is impermeable.
Divide the face integral by the cell area to obtain

$$
 (Lu)_i=\sum_{j\sim i} w_{ij}(u_i-u_j),\qquad w_{ij}=D_{ij}/h_{ij}^2.
$$

Omit exterior fluxes. Every interior face contributes equal and
opposite values, so $\mathbf1^TL=0$, $L\mathbf1=0$ and
$u^TLu=\sum_{i<j}w_{ij}(u_i-u_j)^2\ge0$ over adjacent pairs.
A compressed sparse row assembly has diagonal $\sum_j w_{ij}$ and
off-diagonals $-w_{ij}$. The stencil uses the same face twice without
assembling those rows.

One backward Euler step for $\partial_t z=-Lz$ gives
$(I+\tau L)z=v$. It uniquely minimises
$\|z-v\|^2/2+\tau z^TLz/2$. Its eigenmode gains
$1/(1+\tau\ell)$ for $\ell\ge0$ preserve the mean and contract the
other modes for any $\tau>0$, up to solve error. Use this as a proximal
step on a **model increment**. For a data gradient step of length $s$
and both penalties, divide the trial by $1+s\mu$ and take
$\tau=s\lambda/(1+s\mu)$. This auxiliary step describes a prior during
optimisation. It has no physical transport time.

### Fixed preconditioners

On the active space let $R=P^T(\mu I+\lambda L)P=Q+E+E^T$ where $Q$
is diagonal and $E$ is strictly lower triangular in row-major order.
Approximate $H$ by this local part. Jacobi applies $Q^{-1}$.
Symmetric Gauss–Seidel (SSOR with relaxation one) applies

$$
 M^{-1}=(Q+E^T)^{-1}Q(Q+E)^{-1}.
$$

Compute a forward triangular solve and then its transposed sweep with
the diagonal factor between them. Positive diagonal entries make the
factors invertible and both maps fixed, symmetric positive definite.
Each skips fixed unknowns but keeps the full face sum in $Q$. The
preconditioners omit data curvature, so their usefulness depends on
the relative strengths of the data and prior. An inner CG solve stopped
by tolerance would generally depend nonlinearly on its right-hand side
and would not satisfy the fixed-map assumption of ordinary PCG.

## Separating acquisition errors from material changes

Write $d=JPx+B\theta+\epsilon$ for a repeat survey, with $B$ the
linearised response to instrumentation changes. Let $M$ be the
diagonal mask of samples available at both epochs. Missing samples
carry zero weight in the fit, even when the predicted trace there
is nonzero. For example, a common positive delay of $\theta_t$
sample intervals changes a smooth baseline trace $f(t)$ by
$-\theta_t k f'(t)$ to first order, where $k$ is the sampling interval.
A fractional gain $\theta_g$ contributes $\theta_g f(t)$. A travel
time change in the medium can have almost the same trace signature.

After subtracting any external calibration, minimise jointly over
$x$ and remaining nuisance parameters $\theta$,

$$
\tfrac12\|M(d-JPx-B\theta)\|^2+
\tfrac12\theta^T C\theta+\tfrac12 x^TRx,
\qquad R=P^T(\lambda L+\mu I)P.
$$

For $e=d-JPx$, stationarity in $\theta$ gives
$(B^TMB+C)\hat\theta=B^TMe$. Eliminate $\hat\theta$ to obtain a data
term $\frac12 e^T W e$ with

$$
W=M-MB(B^TMB+C)^\dagger B^TM,\qquad
H=P^T J^T W JP+R,\qquad H\hat x=P^T J^T W d.
$$

For a positive definite penalty $C$, factor
$MB C^{-1/2}=U^T\operatorname{diag}(s_i)V^T$ using only nonzero
singular values. Then $W=M-U^T\operatorname{diag}(a_i)U$ with
$a_i=s_i^2/(1+s_i^2)$. Equivalently use $a_i=s_i^2/(s_i^2+\gamma)$
for singular values of $MB$ and $C=\gamma I$. Scaling columns
requires adjusting their penalties to preserve the same problem.
For unpenalised nuisance fitting, project out the resolved range of
$MB$ with $a_i=1$. Use the pseudoinverse to choose the minimum norm
solution if the nuisance coefficients are ambiguous. Always form this
range **after** masking. Restricting a previously computed basis to
surviving samples generally destroys orthonormality.

The rows of $U$ are orthonormal and vanish on missing coordinates.
Consequently $W$ is symmetric, with eigenvalues $0$ on missing data,
$1-a_i$ on nuisance modes, and $1$ on remaining observed directions.
The native [change operator](../native/src/change.cpp) applies $W$
once to each trace vector before the transpose. Applying it twice
would square the partial weights. Only the trace mask, basis rows and
attenuation vector need be supplied. The reported prediction is the
physical response $JP\hat x$ before masking or nuisance correction.
The same operator supports a model right-hand side via `solve_normal`,
which returns $PH^{-1}P^Tf$ for probe field $f$, to solver tolerance.
If every observation is missing, $H=R$ and the recovered change is
zero solely because of the prior.

For any physical direction $v$ with observed signature $y=MJPv\ne0$,
the fraction of data curvature removed is
$\sum_i a_i(U_i y)^2/\|y\|^2$. At full projection this is the squared
cosine of the angle to the nuisance subspace. A value of one makes
this direction invisible even with perfect measurements. A positive
$\mu$ still guarantees uniqueness of the penalised solution in exact
arithmetic. It supplies no missing physical information. Finite
precision also limits how accurately a projection can cancel a
nearly coincident signature.

In the [one-cell test](../native/tests/test_regularisation.cpp),
the single informative trace sample has $J=-1/4$, $d=1$ and the
prior contributes $R=3/16$. Attenuating this mode by $1/2$ gives
$H=7/32$ and $b=-1/8$, so the fitted change is $-4/7$ and a unit
model probe returns $32/7$. Full projection removes all data
curvature. The [rectangular comparison](../tests/test_observation_operator.py)
checks a larger case with a missing receiver, sample gaps and three
dependent nuisance columns. It differences nonlinear forward runs,
keeps all three columns in a joint least-squares problem and checks
the reduced product, both solves and the unweighted prediction.

## Spatial domain decomposition

For a single large shot, [`SpatialSolver`](../native/include/wavesleuth/mpi/spatial.hpp)
splits the $x$ axis into contiguous slabs. Each rank holds all $z$
samples on its rows. Let $I_p$ be the half-open interval of global
rows owned by rank $p$. For stencil radius $r$, enlarge $I_p$ by $r$
rows on each side, clipped to the global domain, to obtain $H_p$.
An empty rank has $I_p=H_p=\varnothing$. Divide the $N_x$ rows as
evenly as possible, assigning one extra row to each of the first
$N_x\bmod P$ ranks.

Only $L_h u^n$ in the [recurrence](#survey-convention) needs remote
data. The other terms use the old time level, mass and damping at
the same node. Before each update, $p$ sends the rows of $u^n$ in
$I_p\cap H_q$ directly to each other rank $q$ needing them.
For slabs at least $r$ rows wide, this sends $2rN_z$ values per
interior rank per step. With order four, a single-row slab can force
a direct transfer to the second neighbour. There are no diagonal
messages. No timestep requires a global barrier.

The [blocking version](../native/src/spatial.cpp) pairs a send in
one direction with a receive from the other via `MPI_Sendrecv`.
The overlap version posts receives and sends and then computes
every row whose stencil depends only on owned values. It waits for
all requests before updating the remaining bands. For an interior
rank the overlap window has $\max(0,|I_p|-2r)$ rows. Nonblocking
calls permit progress during this work, but the MPI runtime may
defer transfers until the wait. The update overwrites $u^{n-1}$,
so the current plane remains intact while its sends are outstanding.

Both versions reuse the [CPU stencil](../native/src/stencil.hpp).
At a partition boundary the halo supplies actual neighbours. Odd
reflection or zero extension applies only beyond a **physical** edge.
The [sponge taper](../native/src/survey.hpp) uses distance to global
walls. Local velocity checks enforce the same CFL bound on every
slab. Since every node belongs to one owner, the conjunction of these
checks enforces the global bound.

Each source corner contributes only on its owner, with the nodal mass
and the same injection order as in serial. Apply each receiver weight
on its owner too. Linearity allows one sum reduction of the completed
partial traces to rank zero after all shots. This can regroup additions
for a receiver crossing a cut. The numerical workspace includes four
arrays of $|H_p|N_z$ values, one pulse, one full trace buffer and local
source and receiver corners. Saved snapshots and the final plane stay
distributed on $I_p$. Empty ranks still participate in the collectives.
This design suits large grids with sparse measurements. Each full trace
buffer and each individual message must fit an MPI `int` element count.

The [spatial tests](../native/tests/test_spatial.cpp) compare each
owned field and saved frame with the serial reference and check traces
on the communicator root. A one-update pulse straddles a partition
with speeds 1 and 2 on opposite sides. A colocated receiver has
weights $(3,9,1,3)/16$. The predicted sample at $k=1/8$ is
$(9+81+4(1+9))/(256\cdot64)$, independently of rank count. Other
tests cover repeated sources, wide rows, one-row partitions, both
precisions and a source overflow confined initially to one owner.
In that case all ranks complete the message schedule and reject the
result together.
