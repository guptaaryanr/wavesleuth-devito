# The serial acoustic scheme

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
