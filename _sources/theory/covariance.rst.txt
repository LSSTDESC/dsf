.. |dsflogo| image:: ../_static/dsf_logo.svg
   :alt: DSF logo
   :height: 40px
   :class: inline-dsf-logo

|dsflogo| Covariance
====================

DSF calculates theoretical Gaussian covariance matrices for
projected galaxy-matter and galaxy-galaxy observables.

The covariance combines physical power spectra, tomographic
redshift distributions, survey geometry, galaxy shot noise,
and source shape noise.

The physical spectra are described in :doc:`modelling`,
the observable in :doc:`data_vector`, and the unit conventions
in :doc:`conventions`.

Gaussian covariance
-------------------

For Gaussian fields, the covariance of two power spectra
follows from the disconnected contributions to the
four-point correlation function.

For fields labelled by :math:`a`, :math:`b`, :math:`c`,
and :math:`d`, the Gaussian covariance contains combinations
of the form

.. math::

   \operatorname{Cov}(P_{ab},P_{cd})
   \propto
   \widetilde{P}_{ac}\widetilde{P}_{bd}
   +
   \widetilde{P}_{ad}\widetilde{P}_{bc},

where :math:`\widetilde{P}` denotes a power spectrum
including the relevant noise contribution.

DSF projects these combinations into projected-radius
space using Hankel transforms and the appropriate
line-of-sight window factors.

The supported covariance blocks are

* Galaxy-matter auto-covariance.
* Galaxy-galaxy auto-covariance.
* Galaxy-matter and galaxy-galaxy cross-covariance.

The galaxy-galaxy statistic is a projected clustering
observable expressed in excess-surface-density-like units.
It is not the conventional projected correlation function
:math:`w_p(R)`.

Survey geometry
---------------

For survey area :math:`A` expressed in square degrees,
the corresponding solid angle is

.. math::

   \Omega_{\rm survey}
   =
   A\left(\frac{\pi}{180}\right)^2.

The sky fraction is

.. math::

   f_{\rm sky}
   =
   \frac{\Omega_{\rm survey}}{4\pi}.

The effective survey volume associated with lens bin
:math:`i` is determined by its nominal redshift boundaries,

.. math::

   V_i
   =
   \Omega_{\rm survey}
   \int_{z_i^-}^{z_i^+}
   \mathrm{d}z\,
   \frac{cD_M^2(z)}{H(z)}.

When distances are evaluated in native CCL units,
the numerical volume is multiplied by :math:`h^3`
to express it in :math:`(\mathrm{Mpc}/h)^3`.

The effective transverse comoving distance is

.. math::

   D_{M,i}^{\rm eff}
   =
   \frac{
       \int \mathrm{d}z_l\,
       n_{l,i}(z_l)D_M(z_l)
   }{
       \int \mathrm{d}z_l\,n_{l,i}(z_l)
   }.

The effective distance is expressed in
:math:`\mathrm{Mpc}/h` when used in the covariance.

Distances and cosmological volume elements are evaluated
using CCL.

Survey geometry enters through the survey area and
tomographic volume.
The detailed angular footprint and survey mask are not
included.

Tomographic averages
--------------------

For a quantity :math:`X(z_l)`, define the lens average

.. math::

   \langle X\rangle_i
   =
   \frac{
       \int \mathrm{d}z_l\,n_{l,i}(z_l)X(z_l)
   }{
       \int \mathrm{d}z_l\,n_{l,i}(z_l)
   }.

Similarly, for source bin :math:`j`,

.. math::

   \langle Y\rangle_j
   =
   \frac{
       \int \mathrm{d}z_s\,n_{s,j}(z_s)Y(z_s)
   }{
       \int \mathrm{d}z_s\,n_{s,j}(z_s)
   }.

The standard covariance uses the selected true-redshift
distributions of the lens and source populations.

Conditional photometric-redshift information enters
explicitly through the optional pair-weighted noise
correction described below.

Power spectra
-------------

The covariance requires the galaxy-galaxy, galaxy-matter,
and matter-matter power spectra,

.. math::

   P_{gg}(k,z),\qquad
   P_{gm}(k,z),\qquad
   P_{mm}(k,z).

For each lens bin, these spectra are averaged over the
lens redshift distribution,

.. math::

   \overline{P}_{ab,i}(k)
   =
   \left\langle P_{ab}(k,z_l)\right\rangle_i.

For native CCL power spectra, the corresponding numerical
conversion is

.. math::

   \overline{P}_{ab,i}(k)
   =
   h^3
   \left\langle
       P_{ab}^{\rm CCL}(hk,z_l)
   \right\rangle_i.

The resulting spectra are expressed in
:math:`(\mathrm{Mpc}/h)^3`.

The Gaussian covariance is constructed from products
of these averaged spectra, rather than redshift averages
of the individual power-spectrum products.

Galaxy bias
~~~~~~~~~~~

The galaxy-galaxy and galaxy-matter power spectra can
be supplied as native CCL ``Pk2D`` objects, including
spectra constructed by the DSF physical model.

Alternatively, DSF supports a linear galaxy-bias
prescription,

.. math::

   \overline{P}_{gg,i}(k)
   =
   b_i^2\overline{P}_{mm,i}(k),

.. math::

   \overline{P}_{gm,i}(k)
   =
   b_i\overline{P}_{mm,i}(k).

The default bias prescription is

.. math::

   b_i
   =
   \frac{b_0}{D(z_i)},

where :math:`D(z_i)` is the linear growth factor evaluated
at the lens-bin center and :math:`b_0` is a dimensionless
normalization.

The default normalization is :math:`b_0=1`.

Critical surface density
------------------------

The inverse comoving critical surface density is defined
in :doc:`data_vector`.

For the standard covariance, write

.. math::

   q(z_l,z_s)
   =
   \Sigma_{\rm crit}^{-1}(z_l,z_s).

The effective squared critical surface density for
lens-source bin pair :math:`(i,j)` is

.. math::

   S_{ij}
   =
   \left[
       \left\langle
           \left\langle q^2(z_l,z_s)\right\rangle_j
       \right\rangle_i
   \right]^{-1}.

This factor has units of
:math:`(hM_\odot/\mathrm{pc}^2)^2`.

It is the inverse of the averaged squared inverse
critical surface density, not the inverse square
of the averaged inverse critical surface density.

Sources at or in front of the lens contribute zero
lensing efficiency.

Line-of-sight projection
------------------------

The covariance includes correlations along the
line of sight through effective projection windows.

Let :math:`\chi(z)` denote the radial comoving distance
in :math:`\mathrm{Mpc}/h`, and let :math:`\Pi` denote
the comoving line-of-sight separation.

The displaced redshift :math:`z_\Pi` is defined by

.. math::

   \chi(z_\Pi)
   =
   \chi(z_l)+\Pi.

The dimensionless galaxy-matter lensing window is

.. math::

   W_{ij}^{gm}(\Pi)
   =
   \sqrt{S_{ij}}
   \left\langle
       \left\langle q(z_\Pi,z_s)\right\rangle_j
   \right\rangle_i.

The window vanishes outside the physical support
of the lensing efficiency.

DSF evaluates the source-averaged lensing efficiency
using CCL and interpolates it as a function of radial
comoving distance.

Galaxy-matter window
~~~~~~~~~~~~~~~~~~~~

The galaxy-matter auto-covariance uses the squared
window integral

.. math::

   L_{gm,ij}
   =
   \int \mathrm{d}\Pi\,
   \left[W_{ij}^{gm}(\Pi)\right]^2.

Galaxy-galaxy window
~~~~~~~~~~~~~~~~~~~~

The galaxy-galaxy auto-covariance uses the nominal
comoving depth of the lens bin,

.. math::

   L_{gg,i}
   =
   \chi(z_i^+)-\chi(z_i^-).

Cross-window
~~~~~~~~~~~~

The line-of-sight limits relative to the lens-bin
center are

.. math::

   \Pi_i^-
   =
   \chi(z_i^-)-\chi(z_i),

.. math::

   \Pi_i^+
   =
   \chi(z_i^+)-\chi(z_i).

The cross-covariance uses the window overlap

.. math::

   L_{\times,ij}
   =
   \int_{\Pi_i^-}^{\Pi_i^+}
   \mathrm{d}\Pi\,W_{ij}^{gm}(\Pi).

All three integrated window factors have units of
:math:`\mathrm{Mpc}/h`.

Noise contributions
-------------------

Galaxy shot noise
~~~~~~~~~~~~~~~~~

For a lens population with comoving number density
:math:`\bar{n}_{l,i}`, the galaxy shot-noise spectrum is

.. math::

   N_{g,i}
   =
   \frac{1}{\bar{n}_{l,i}}.

The comoving number density can be related to the
total lens count through

.. math::

   \bar{n}_{l,i}
   =
   \frac{N_{l,i}}{V_i}.

The shot-noise spectrum has units of
:math:`(\mathrm{Mpc}/h)^3`.

Source shape noise
~~~~~~~~~~~~~~~~~~

For per-component source ellipticity dispersion
:math:`\sigma_{e,j}` and effective angular source
number density :math:`n_{{\rm eff},j}^{\rm sr}`,
the angular shape-noise spectrum is

.. math::

   N_{\gamma,j}
   =
   \frac{\sigma_{e,j}^2}
        {n_{{\rm eff},j}^{\rm sr}}.

An angular number density expressed per square
arcminute is converted to a number density per
steradian through

.. math::

   n_{{\rm eff},j}^{\rm sr}
   =
   n_{{\rm eff},j}^{\rm arcmin^{-2}}
   \left(\frac{180\times60}{\pi}\right)^2.

The projected shape-noise amplitude is

.. math::

   N_{{\rm shape},ij}
   =
   N_{\gamma,j}
   (D_{M,i}^{\rm eff})^2
   S_{ij},

where the effective transverse comoving distance
is expressed in :math:`\mathrm{Mpc}/h`.

The resulting amplitude has units of

.. math::

   (\mathrm{Mpc}/h)^2
   (hM_\odot/\mathrm{pc}^2)^2.

The effective angular source density is used when
provided.
Otherwise, DSF obtains the angular density from the
available population statistics.

Population-density conventions are described in
:doc:`conventions`.

Radial projection
-----------------

Define the covariance projection operator

.. math::

   \mathcal{H}_\nu[F](R,R')
   =
   \int_0^\infty
   \frac{k\,\mathrm{d}k}{2\pi}
   J_\nu(kR)J_\nu(kR')F(k),

where :math:`J_\nu` is the Bessel function of the
first kind of order :math:`\nu`.

The default Bessel order for the projected
excess-surface-density-like covariance blocks is
:math:`\nu=2`.

DSF evaluates this projection numerically using
its Hankel-transform infrastructure.

The scale-dependent contributions are evaluated over
a finite wavenumber range.
Constant pure-noise contributions can be integrated
analytically over the full Fourier domain when
finite radial annuli are requested.

Smooth Fourier-space tapering can optionally be
applied to reduce ringing from abrupt spectral
cutoffs.

The transform settings and numerical methods are
described in :doc:`hankel`.

Covariance blocks
-----------------

For compactness, the lens and source bin indices
are suppressed below.

Define the density-weighted spectral combinations

.. math::

   P_g(k)
   =
   \overline{P}_{gg}(k),

.. math::

   P_{g\kappa}(k)
   =
   \rho_{\rm crit,0}\Omega_m
   \overline{P}_{gm}(k),

.. math::

   P_\kappa(k)
   =
   (\rho_{\rm crit,0}\Omega_m)^2
   L_{gm}\overline{P}_{mm}(k).

Here :math:`\rho_{\rm crit,0}` denotes the critical
density factor expressed consistently with the
projected covariance units.

The notation :math:`P_\kappa` denotes the
density-weighted projected spectral combination
used in the covariance, not an angular convergence
power spectrum.

Galaxy-matter auto-covariance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The standard galaxy-matter covariance is

.. math::

   C_{gm,gm}(R,R')
   =
   \frac{1}{V}
   \mathcal{H}_2
   \left[
       (P_g+N_g)(P_\kappa+N_{\rm shape})
       +
       L_{gm}P_{g\kappa}^2
   \right](R,R').

The first product contains contributions from

.. math::

   P_gP_\kappa
   +
   N_gP_\kappa
   +
   P_gN_{\rm shape}
   +
   N_gN_{\rm shape}.

These describe the coupled density and shear
fluctuations, including their noise contributions.

The remaining term,

.. math::

   L_{gm}P_{g\kappa}^2,

describes the contribution from the shared
galaxy-matter fluctuations.

The two Gaussian contributions can be tapered
independently during numerical projection.
Both are untapered by default.
Tapering can suppress noise contributions and should
only be enabled after checking numerical convergence.

Galaxy-galaxy auto-covariance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The galaxy-galaxy covariance is

.. math::

   C_{gg,gg}(R,R')
   =
   \frac{2L_{gg}\rho_{\rm crit,0}^2}{V}
   \mathcal{H}_2
   \left[
       (P_g+N_g)^2
   \right](R,R').

The factor of two follows from the two disconnected
Gaussian contractions of the galaxy auto-correlation.

The critical-density factor expresses the projected
clustering covariance in excess-surface-density-like
units.

Galaxy-matter and galaxy-galaxy cross-covariance
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The cross-covariance is

.. math::

   C_{gm,gg}(R,R')
   =
   \frac{2L_\times\rho_{\rm crit,0}}{V}
   \mathcal{H}_2
   \left[
       P_{g\kappa}(P_g+N_g)
   \right](R,R').

This term describes the correlations between the
two projected observables arising from their
shared lens density field.

Source shape noise does not enter this block
explicitly.

Pair-weighted shape noise
-------------------------

The standard covariance uses an effective lens
distance and a source-averaged critical surface
density factor.

DSF optionally replaces the independent-pair
noise contribution with a normalization derived
from the pair-weighted theoretical estimator.

This correction is enabled through
``pair_weighted_noise=True``.

Using the geometric factor and second lensing
moment defined in :doc:`data_vector`, define

.. math::

   Q_{ij}
   =
   \left\langle
       G_{\rm ref}(z_l)M_{2,j}(z_l)
   \right\rangle_i.

Here :math:`G_{\rm ref}` is evaluated using transverse
comoving distances in native Mpc.

The pair-weighted projected noise amplitude is

.. math::

   N_{{\rm pair},ij}
   =
   \frac{
       h^2\sigma_{e,j}^2
   }{
       n_{{\rm eff},j}^{\rm sr}Q_{ij}
   }.

The factor :math:`h^2` converts the projected area
to :math:`(\mathrm{Mpc}/h)^2`.

This expression accounts for the redshift dependence
of the angular annulus area and the conditional
photometric-redshift lensing weights.

The corrected galaxy-matter covariance is

.. math::

   C_{gm,gm}^{\rm pair}(R,R')
   =
   \frac{1}{V}
   \mathcal{H}_2
   \left[
       (P_g+N_g)P_\kappa
       +
       P_gN_{\rm shape}
       +
       N_gN_{\rm pair}
       +
       L_{gm}P_{g\kappa}^2
   \right](R,R').

Only the independent-pair contribution is replaced,

.. math::

   N_gN_{\rm shape}
   \longrightarrow
   N_gN_{\rm pair}.

The mixed galaxy-power and shape-noise contribution
retains the standard normalization.

The galaxy-galaxy and cross-covariance blocks are
unchanged.

Independent-pair limit
~~~~~~~~~~~~~~~~~~~~~~

For a radial annulus bounded by
:math:`R_a^-` and :math:`R_a^+`, its projected area is

.. math::

   A_a
   =
   \pi\left[(R_a^+)^2-(R_a^-)^2\right].

In the ideal independent-pair limit, the pure noise
contribution is diagonal,

.. math::

   C_{{\rm noise},ab}
   =
   \delta_{ab}
   \frac{N_{\rm pair}}{N_lA_a},

where :math:`N_l` is the total number of lenses.

This expression describes the continuous,
untapered limit.
DSF evaluates this contribution analytically by
default for supported annular covariance projections.

For explicitly tapered or pointwise projections,
the noise contribution is instead evaluated
numerically over the finite wavenumber range.

The optional correction is not a complete
pair-weighted Gaussian covariance.

Radial-bin averaging
--------------------

For finite radial annuli, the area-weighted
Bessel kernel is

.. math::

   \overline{J}_{\nu,a}(k)
   =
   \frac{2}{(R_a^+)^2-(R_a^-)^2}
   \int_{R_a^-}^{R_a^+}
   \mathrm{d}R\,R J_\nu(kR).

The corresponding continuous bin-averaged
covariance projection is

.. math::

   \overline{\mathcal{H}}_{\nu,ab}[F]
   =
   \int_0^\infty
   \frac{k\,\mathrm{d}k}{2\pi}
   \overline{J}_{\nu,a}(k)
   \overline{J}_{\nu,b}(k)
   F(k).

For Bessel orders :math:`\nu=0` and :math:`\nu=2`,
DSF evaluates the annular Bessel kernels analytically
and projects the covariance directly into the
requested radial bins.

This avoids constructing and subsequently averaging
a covariance matrix on the internal Hankel radial
grid.

Analytical radial-bin averaging is enabled by default
for the matrix-based Hankel backends.
Numerical radial-grid averaging remains available
through ``analytical_binning=False`` in the Hankel
configuration.

The covariance can also be returned directly
on the Hankel radial grid.

Analytical pure-noise integration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Gaussian covariance contains scale-dependent
spectral products and, in the auto-covariance blocks,
constant pure-noise contributions.

The galaxy-matter pure-noise amplitude is

.. math::

   F_{0,gm}
   =
   N_gN_{\rm shape},

or :math:`N_gN_{\rm pair}` when the optional
pair-weighted noise correction is enabled.

The galaxy-galaxy spectral product can be decomposed as

.. math::

   (P_g+N_g)^2
   =
   P_g(P_g+2N_g)+N_g^2.

Its pure-noise amplitude is therefore

.. math::

   F_{0,gg}=N_g^2.

The galaxy-matter and galaxy-galaxy cross-covariance
contains no constant pure-noise product.

The Bessel completeness relation is

.. math::

   \int_0^\infty
   \mathrm{d}k\,k
   J_\nu(kR)J_\nu(kR')
   =
   \frac{\delta_{\rm D}(R-R')}{R}.

Applying this relation to the area-weighted annular
kernels gives, for non-overlapping radial bins,

.. math::

   \overline{\mathcal{H}}_{\nu,ab}[F_0]
   =
   \frac{F_0}{A_a}\delta_{ab},

where

.. math::

   A_a
   =
   \pi\left[(R_a^+)^2-(R_a^-)^2\right].

The pure-noise contributions to the physical
covariance blocks are consequently

.. math::

   C_{gm,gm,ab}^{\rm noise}
   =
   \frac{N_gN_{\rm shape}}{VA_a}\delta_{ab},

and

.. math::

   C_{gg,gg,ab}^{\rm noise}
   =
   \frac{2L_{gg}\rho_{\rm crit,0}^2N_g^2}
        {VA_a}\delta_{ab}.

For the pair-weighted galaxy-matter covariance,
:math:`N_{\rm shape}` is replaced by
:math:`N_{\rm pair}` in the pure-noise contribution.

DSF separates these constant contributions from the
scale-dependent spectral products and evaluates
them analytically by default.

The remaining scale-dependent contributions are
projected numerically using the annular Bessel
kernels.

This separation removes the dependence of the
pure-noise contribution on Fourier sampling and
finite wavenumber boundaries.

Analytical pure-noise integration corresponds to
the full, untapered Fourier domain.
It is not equivalent to integrating a constant
spectrum over a finite wavenumber interval.

The finite-wavenumber numerical treatment remains
available through ``analytical_noise=False``.
It is also retained when analytical radial-bin
averaging is disabled, when the relevant noise
projection is explicitly tapered, or when the
requested projection does not support analytical
annular kernels.

Joint covariance
----------------

For a single lens-source bin pair, the joint
covariance is

.. math::

   \mathbf{C}_{\rm joint}
   =
   \begin{pmatrix}
       \mathbf{C}_{gm,gm} &
       \mathbf{C}_{gm,gg} \\
       \mathbf{C}_{gm,gg}^{\mathsf{T}} &
       \mathbf{C}_{gg,gg}
   \end{pmatrix}.

The galaxy-matter observable precedes the
galaxy-galaxy observable in the joint block.

Tomographic covariance
----------------------

For multiple selected lens-source bin pairs,
DSF constructs block-diagonal covariance matrices.

For the galaxy-matter observable,

.. math::

   \mathbf{C}_{gm}
   =
   \operatorname{blockdiag}
   \left(
       \mathbf{C}_{gm}^{i_1j_1},
       \ldots,
       \mathbf{C}_{gm}^{i_{N_{\rm pairs}}j_{N_{\rm pairs}}}
   \right).

The ordering follows the selected tomographic
bin pairs, with radial coordinates varying
within each pair.

For :math:`N_R` radial bins and
:math:`N_{\rm pairs}` selected bin pairs,
the galaxy-matter covariance has dimensions

.. math::

   (N_{\rm pairs}N_R)
   \times
   (N_{\rm pairs}N_R).

The joint covariance contains both projected
observables and their within-pair cross-covariance.

Correlations between distinct tomographic bin
pairs are not included.

Covariance diagnostics
----------------------

The diagonal uncertainty associated with
data-vector element :math:`a` is

.. math::

   \sigma_a
   =
   \sqrt{C_{aa}}.

The corresponding correlation matrix is

.. math::

   \mathcal{R}_{ab}
   =
   \frac{C_{ab}}
        {\sqrt{C_{aa}C_{bb}}}.

The covariance is expressed in

.. math::

   (hM_\odot/\mathrm{pc}^2)^2.

The correlation matrix is dimensionless.

Assumptions and limitations
---------------------------

The current covariance calculation adopts:

* Gaussian disconnected four-point correlations.
* Lens-redshift-averaged power spectra.
* Effective line-of-sight projection windows.
* Poisson galaxy shot noise.
* Constant per-component source ellipticity variance
  within each source bin.
* Survey geometry described by area and tomographic
  volume.
* Block-diagonal covariance across tomographic
  lens-source bin pairs.

The optional pair-weighted noise correction improves
the normalization of the independent-pair contribution
but does not propagate the complete estimator weighting
through all Gaussian covariance terms.

The current covariance does not include connected
non-Gaussian contributions, super-sample covariance,
detailed survey footprint geometry, or covariance
between distinct tomographic bin pairs.

Intrinsic alignments and lens magnification can enter
the theoretical data vector, but their additional
covariance contributions are not currently included.

Baryonic modifications can enter through the supplied
physical power spectra.

The signal is evaluated at the supplied projected
radii, whereas the covariance can be averaged over
finite radial annuli.

In parameter forecasts, the covariance is evaluated
at the fiducial model and held fixed.

DSF predicts theoretical covariance matrices from
population-level survey and cosmological information.
Individual galaxy catalogues, measured pair counts,
and empirical covariance estimates are not required.

For practical covariance calculations, see
:doc:`../examples/covariance`.
