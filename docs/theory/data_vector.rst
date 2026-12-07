.. |dsflogo| image:: ../_static/dsf_logo.svg
   :alt: DSF logo
   :height: 40px
   :class: inline-dsf-logo

|dsflogo| Data vector
=====================

DSF predicts the excess surface density measured through
galaxy-galaxy lensing.
The theoretical prediction combines physical power spectra,
tomographic redshift distributions, lensing geometry, and
photometric-redshift uncertainties.

The physical spectra are described in :doc:`modelling`, and
the unit conventions are summarized in :doc:`conventions`.

Excess surface density
----------------------

The excess surface density is defined as

.. math::

   \Delta\Sigma(R,z)
   =
   \overline{\Sigma}(<R,z)-\Sigma(R,z),

where :math:`\Sigma(R,z)` is the projected surface density and

.. math::

   \overline{\Sigma}(<R,z)
   =
   \frac{2}{R^2}
   \int_0^R \mathrm{d}R'\,R'\Sigma(R',z).

The gravitational galaxy-matter contribution is obtained from
the second-order Hankel transform

.. math::

   \Delta\Sigma_{\rm gm}(R,z)
   =
   \bar{\rho}_{m,0}
   \int_0^\infty
   \frac{k\,\mathrm{d}k}{2\pi}
   P_{gm}(k,z)J_2(kR),

where :math:`P_{gm}` is the galaxy-matter power spectrum,
:math:`\bar{\rho}_{m,0}` is the mean comoving matter density,
and :math:`J_2` is the Bessel function of the first kind
of order two.

DSF evaluates this integral using the density-weighted power
spectrum represented by a native CCL ``Pk2D`` object.
The resulting profile is expressed in
:math:`h M_\odot/\mathrm{pc}^2`.

The gravitational projection is independent of the galaxy
occupation prescription used to construct the underlying
galaxy-matter power spectrum.
Both the standard halo occupation distribution and the conditional
luminosity function model described in :doc:`modelling` use
the same excess surface density projection.

Critical surface density
------------------------

The gravitational tangential shear is related to the excess
surface density through

.. math::

   \gamma_t^{\rm G}(R,z_l,z_s)
   =
   \Sigma_{\rm crit}^{-1}(z_l,z_s)
   \Delta\Sigma_{\rm gm}(R,z_l).

In comoving coordinates, the inverse critical surface density is

.. math::

   \Sigma_{\rm crit}^{-1}(z_l,z_s)
   =
   \frac{4\pi G}{c^2}
   (1+z_l)^2
   \frac{D_lD_{ls}}{D_s},

for :math:`z_s>z_l`, and zero otherwise.

Here :math:`D_l`, :math:`D_s`, and :math:`D_{ls}` are angular
diameter distances.
DSF evaluates these distances using CCL.

The true and estimated inverse critical surface densities
are denoted by

.. math::

   q_{\rm true}(z_l,z_s)
   =
   \Sigma_{\rm crit}^{-1}
   (z_l,z_s;\mathcal{C}),

.. math::

   q_{\rm obs}(z_l,z_{\rm ph})
   =
   \Sigma_{\rm crit}^{-1}
   (z_l,z_{\rm ph};\mathcal{C}_{\rm ref}),

where :math:`\mathcal{C}` is the evaluated cosmology,
:math:`\mathcal{C}_{\rm ref}` is the reference cosmology,
and :math:`z_{\rm ph}` is the estimated source redshift.

Both inverse critical surface densities are expressed in
:math:`\mathrm{pc}^2/(h M_\odot)`.

Photometric-redshift selection
------------------------------

Let :math:`n_s(z_s)` denote the parent source redshift
distribution and :math:`p_j(z_{\rm ph}|z_s)` the conditional
photometric-redshift distribution used for source bin :math:`j`.

Binny provides the photometric-redshift model and tomographic
selection probabilities.

The conditional distribution can include a Gaussian core
and a Gaussian outlier population,

.. math::

   p_j(z_{\rm ph}|z_s)
   =
   (1-f_{{\rm out},j})p_{{\rm core},j}(z_{\rm ph}|z_s)
   +
   f_{{\rm out},j}p_{{\rm out},j}(z_{\rm ph}|z_s).

Each Gaussian component has a mean and scatter of the form

.. math::

   \mu(z_s)=s_z z_s-b_z,

.. math::

   \sigma(z_s)=\sigma_z(1+z_s),

where :math:`s_z` is the mean scaling,
:math:`b_z` is the mean offset, and
:math:`\sigma_z` is the scatter scale.

For photometric-redshift bin boundaries
:math:`z_{{\rm ph},j}^{-}` and :math:`z_{{\rm ph},j}^{+}`,
the selection probability is

.. math::

   S_j(z_s)
   =
   \int_{z_{{\rm ph},j}^{-}}^{z_{{\rm ph},j}^{+}}
   \mathrm{d}z_{\rm ph}\,
   p_j(z_{\rm ph}|z_s).

The selected source population has normalization

.. math::

   N_j
   =
   \int \mathrm{d}z_s\,n_s(z_s)S_j(z_s).

Its normalized true-redshift distribution is

.. math::

   n_{s,j}(z_s)
   =
   \frac{n_s(z_s)S_j(z_s)}{N_j}.

The conditional photometric-redshift distribution is retained
when calculating the lensing weights.
The selected true-redshift distribution alone does not
generally contain sufficient information to reconstruct
these weights.

Lensing-efficiency moments
--------------------------

The conditional first and second moments of the estimated
inverse critical surface density are

.. math::

   K_{m,j}(z_l,z_s)
   =
   \int_{z_{{\rm ph},j}^{-}}^{z_{{\rm ph},j}^{+}}
   \mathrm{d}z_{\rm ph}\,
   p_j(z_{\rm ph}|z_s)
   q_{\rm obs}^{m}(z_l,z_{\rm ph}),

for :math:`m=1,2`.

These moments include the photometric selection probability
and are not normalized separately at each true source redshift.

The source-averaged first and second moments are

.. math::

   M_{1,j}(z_l)
   =
   \frac{1}{N_j}
   \int \mathrm{d}z_s\,
   n_s(z_s)K_{1,j}(z_l,z_s),

.. math::

   M_{2,j}(z_l)
   =
   \frac{1}{N_j}
   \int \mathrm{d}z_s\,
   n_s(z_s)K_{2,j}(z_l,z_s).

The mixed true-reference moment is

.. math::

   M_{G,j}(z_l)
   =
   \frac{1}{N_j}
   \int \mathrm{d}z_s\,
   n_s(z_s)
   K_{1,j}(z_l,z_s)
   q_{\rm true}(z_l,z_s).

The second moment is generally different from the square
of the first moment,

.. math::

   M_{2,j}(z_l)\neq M_{1,j}^2(z_l).

DSF evaluates the conditional moments using Gauss-Legendre
quadrature and the redshift integrals using trapezoidal
integration.
Zero-scatter photometric-redshift components are evaluated
deterministically.

Reference geometry
------------------

The reference cosmology defines the projected coordinates
and estimated lensing efficiencies of the theoretical observable.

For a fixed reference comoving annulus, its angular area
is proportional to the geometric factor

.. math::

   G_{\rm ref}(z_l)
   =
   D_{M,\rm ref}^{-2}(z_l),

where :math:`D_M` is the transverse comoving distance.

The corresponding projected radius in the evaluated cosmology is

.. math::

   R_{\rm true}(R,z_l)
   =
   R
   \frac{D_{M,\rm true}(z_l)}
        {D_{M,\rm ref}(z_l)}.

Here :math:`R` denotes the reference projected radius.

When the evaluated and reference cosmologies coincide,
the radial remapping factor is unity.
The geometric weighting nevertheless remains redshift dependent.

Pair-weighted tomographic prediction
------------------------------------

For constant source ellipticity variance, the conventional
inverse-critical-surface-density weighting assigns a weight
proportional to :math:`q_{\rm obs}^2` to each lens-source pair.

The corresponding estimator has the schematic form

.. math::

   \widehat{\Delta\Sigma}
   =
   \frac{
       \sum_{ls}q_{\rm obs}^{ls}e_t^{ls}
   }{
       \sum_{ls}(q_{\rm obs}^{ls})^2
   },

where :math:`e_t^{ls}` is the tangential source ellipticity
in the adopted shear convention.

DSF predicts the continuous theoretical counterpart of this
estimator without constructing individual galaxy pairs.

For lens bin :math:`i` and source bin :math:`j`, define the
total weight

.. math::

   W_{ij}
   =
   \int \mathrm{d}z_l\,
   n_{l,i}(z_l)
   G_{\rm ref}(z_l)
   M_{2,j}(z_l),

where :math:`n_{l,i}` is the lens redshift distribution.

The gravitational contribution is

.. math::

   \Delta\Sigma_{\rm G}^{ij}(R)
   =
   \frac{1}{W_{ij}}
   \int \mathrm{d}z_l\,
   n_{l,i}(z_l)
   G_{\rm ref}(z_l)
   M_{G,j}(z_l)
   \Delta\Sigma_{\rm gm}(R_{\rm true},z_l).

The prediction therefore depends on both the lens and
source tomographic populations.

Even in the absence of photometric-redshift errors,
different source bins can produce different gravitational
profiles through their redshift-dependent lensing weights.

Intrinsic alignments
--------------------

Intrinsic alignments contribute to the tangential ellipticity
through correlations between lens galaxies and intrinsic
source shapes.

Under the Limber approximation, the direct galaxy-intrinsic
contribution is localized at equal true lens and source redshifts.

The corresponding source kernel is

.. math::

   M_{I,j}(z_l)
   =
   \frac{n_s(z_l)}{N_j}
   K_{1,j}(z_l,z_l).

The projected galaxy-intrinsic correlation is

.. math::

   w_{gI,j}(R,z)
   =
   \int_0^\infty
   \frac{k\,\mathrm{d}k}{2\pi}
   P_{gI,j}(k,z)J_2(kR),

where :math:`P_{gI,j}` includes the intrinsic-alignment
amplitude appropriate to source bin :math:`j`.

The projected correlation has dimensions of comoving length.
When expressed numerically in :math:`\mathrm{Mpc}/h`,
its conversion to a dimensionless intrinsic profile is

.. math::

   \mathcal{I}_j(R,z)
   =
   \frac{H(z)}{ch}
   w_{gI,j}(R,z).

Here :math:`H(z)` is evaluated in the model cosmology,
while :math:`h` defines the fixed reference units.

The resulting excess surface density contribution is

.. math::

   \Delta\Sigma_{\rm IA}^{ij}(R)
   =
   \frac{1}{W_{ij}}
   \int \mathrm{d}z_l\,
   n_{l,i}(z_l)
   G_{\rm ref}(z_l)
   M_{I,j}(z_l)
   \mathcal{I}_j(R_{\rm true},z_l).

For exact source redshifts,

.. math::

   K_{1,j}(z_l,z_l)=0,

and the direct galaxy-intrinsic contribution vanishes
under the adopted Limber and weighting approximations.

Photometric-redshift errors allow physically associated
sources to receive nonzero estimated lensing weights,
producing a nonzero intrinsic-alignment contribution.

Lens magnification
------------------

Magnification modifies the observed lens population and
introduces additional correlations with source shapes.

The source distribution weighted by the conditional first
lensing moment is

.. math::

   u_j(z_s;z_l)
   =
   \frac{n_s(z_s)}{N_j}
   K_{1,j}(z_l,z_s).

Its integral is the first source-averaged moment,

.. math::

   \int \mathrm{d}z_s\,u_j(z_s;z_l)
   =
   M_{1,j}(z_l).

For nonzero :math:`M_{1,j}`, the normalized weighted
source distribution is

.. math::

   \widetilde{u}_j(z_s;z_l)
   =
   \frac{u_j(z_s;z_l)}{M_{1,j}(z_l)}.

The angular separation corresponding to the reference
projected radius is

.. math::

   \vartheta(R,z_l)
   =
   \frac{R}{hD_{M,\rm ref}(z_l)},

where :math:`R` is expressed numerically in
:math:`\mathrm{Mpc}/h` and the distance is in Mpc.

DSF evaluates the angular magnification correlation using
CCL number-count and weak-lensing tracers.
A narrow redshift distribution represents each lens plane,
and the normalized weighted source distribution defines
the source tracer.

The angular correlation is projected using

.. math::

   \gamma_{t,j}^{\rm mag,unit}(\vartheta,z_l)
   =
   \int_0^\infty
   \frac{\ell\,\mathrm{d}\ell}{2\pi}
   C_{\ell,j}^{\rm mag,unit}(z_l)
   J_2(\ell\vartheta),

where the unit response corresponds to
:math:`\alpha_{\rm lens}=2`.

The angular spectrum includes the magnification-gravitational
correlation and, when intrinsic alignments are enabled,
the magnification-intrinsic correlation.

The weighted magnification contribution at each lens redshift is

.. math::

   \mathcal{M}_{ij}(R,z_l)
   =
   [\alpha_{{\rm lens},i}(z_l)-1]
   M_{1,j}(z_l)
   \gamma_{t,j}^{\rm mag,unit}(\vartheta,z_l).

The corresponding excess surface density contribution is

.. math::

   \Delta\Sigma_{\rm mag}^{ij}(R)
   =
   \frac{1}{W_{ij}}
   \int \mathrm{d}z_l\,
   n_{l,i}(z_l)
   G_{\rm ref}(z_l)
   \mathcal{M}_{ij}(R,z_l).

The magnification contribution vanishes when
:math:`\alpha_{\rm lens}=1`.

Combined prediction
-------------------

The complete tomographic prediction is

.. math::

   \Delta\Sigma^{ij}(R)
   =
   \Delta\Sigma_{\rm G}^{ij}(R)
   +
   \Delta\Sigma_{\rm IA}^{ij}(R)
   +
   \Delta\Sigma_{\rm mag}^{ij}(R),

with the intrinsic-alignment and magnification terms
included when enabled.

Baryonic modifications enter through the underlying
physical power spectra rather than as a separate
additive contribution.

Lens-averaged profiles
----------------------

DSF also supports a simpler lens-averaged gravitational profile,

.. math::

   \Delta\Sigma_{\rm avg}^{i}(R)
   =
   \frac{
       \int \mathrm{d}z_l\,
       n_{l,i}(z_l)\Delta\Sigma_{\rm gm}(R,z_l)
   }{
       \int \mathrm{d}z_l\,n_{l,i}(z_l)
   }.

This calculation does not include source-dependent pair
weighting and is distinct from the tomographic prediction.

For exact source redshifts and identical evaluated and
reference cosmologies,

.. math::

   M_{G,j}(z_l)=M_{2,j}(z_l).

The gravitational prediction then reduces to a weighted
lens average with weights proportional to

.. math::

   n_{l,i}(z_l)G_{\rm ref}(z_l)M_{2,j}(z_l).

The simple and pair-weighted lens averages coincide in
the narrow-lens-bin limit, provided the total lensing
weight remains nonzero.

Stellar point mass
------------------

A central stellar point mass contributes

.. math::

   \Delta\Sigma_\star(R)
   =
   \frac{M_\star}{\pi R^2}.

DSF provides this contribution as a separate calculation.
It is not automatically included in the stacked tomographic
prediction.

Data-vector construction
------------------------

For selected lens-source bin pairs
:math:`(i_1,j_1),\ldots,(i_{N_{\rm pairs}},j_{N_{\rm pairs}})`,
the data vector is constructed by concatenating the radial
profiles,

.. math::

   \boldsymbol{\mu}
   =
   \begin{pmatrix}
       \Delta\Sigma^{i_1j_1}(R_1) \\
       \vdots \\
       \Delta\Sigma^{i_1j_1}(R_{N_R}) \\
       \vdots \\
       \Delta\Sigma^{i_{N_{\rm pairs}}j_{N_{\rm pairs}}}(R_1) \\
       \vdots \\
       \Delta\Sigma^{i_{N_{\rm pairs}}j_{N_{\rm pairs}}}(R_{N_R})
   \end{pmatrix}.

The resulting vector has length

.. math::

   N_{\rm data}=N_{\rm pairs}N_R.

The ordering follows the selected tomographic bin pairs,
with radial coordinates varying within each pair.

Assumptions
-----------

The theoretical prediction adopts:

* Spectroscopic lens redshifts treated as true redshifts
  in the lensing geometry.
* Conditional source photometric-redshift distributions
  when available.
* Constant source ellipticity variance in the pair weighting.
* Uniform angular source density within each selected population.
* Fixed reference comoving radial coordinates.
* The Limber approximation for the intrinsic-alignment
  and magnification projections.

For source populations without conditional photometric-redshift
information, exact-redshift weighting can be explicitly assumed
through ``assume_perfect_redshifts=True``.
This preserves the selected true-redshift population while
using its true redshifts for the lensing weights.

DSF evaluates the theoretical observable at the supplied
projected radii rather than averaging the signal over
finite radial annuli.

The calculation predicts population-level observables and
does not require individual galaxy positions, ellipticities,
or measured lens-source pair counts.

For practical calculations, see :doc:`../examples/data_vector`.
