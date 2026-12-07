.. |dsflogo| image:: ../_static/dsf_logo.svg
   :alt: DSF logo
   :height: 40px
   :class: inline-dsf-logo

|dsflogo| Physical modelling
============================

DSF constructs the physical power spectra required for theoretical
galaxy-galaxy lensing predictions using native CCL halo-model components.
The physical model is independent of the subsequent observable
projection, covariance calculation, and parameter forecast.

Cosmology
---------

The cosmological background, growth of structure, matter power spectra,
and distance calculations are provided by CCL.

Cosmological parameters determine the expansion history, matter
distribution, and halo population.
The unit conventions used when evaluating different cosmologies are
described in :doc:`conventions`.

Halo model
----------

The halo model describes the matter and galaxy distributions through
contributions from within individual dark matter halos and correlations
between distinct halos.

The galaxy-matter and galaxy-galaxy power spectra are decomposed as

.. math::

   P_{gm}(k,z)
   =
   P_{gm}^{1\mathrm{h}}(k,z)
   +
   P_{gm}^{2\mathrm{h}}(k,z),

.. math::

   P_{gg}(k,z)
   =
   P_{gg}^{1\mathrm{h}}(k,z)
   +
   P_{gg}^{2\mathrm{h}}(k,z).

The one-halo terms describe correlations within the same halo,
while the two-halo terms describe correlations between distinct halos.

DSF delegates the evaluation and normalization of these contributions
to CCL.

The default halo-model configuration uses:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Component
     - Default prescription
   * - Halo mass definition
     - :math:`200\rho_{\rm crit}`
   * - Halo mass function
     - Tinker et al. (2010)
   * - Halo bias
     - Tinker et al. (2010)
   * - Concentration-mass relation
     - Duffy et al. (2008)
   * - Matter density profile
     - Navarro-Frenk-White (NFW)
   * - Galaxy occupation
     - CCL halo occupation distribution
   * - Galaxy two-point profile
     - CCL HOD two-point profile

Alternative prescriptions can be supplied through native CCL
halo-model components.

Halo occupation distribution
----------------------------

The halo occupation distribution (HOD) describes the statistical
relationship between galaxies and their host dark matter halos.

The central and satellite occupation functions in the default
CCL prescription are

.. math::

   N_c(M)
   =
   \frac{1}{2}
   \left[
   1+
   \operatorname{erf}
   \left(
   \frac{\ln(M/M_{\min})}{\sigma_{\ln M}}
   \right)
   \right],

.. math::

   N_s(M)
   =
   \Theta(M-M_0)
   \left(
   \frac{M-M_0}{M_1}
   \right)^\alpha,

where :math:`\Theta` is the Heaviside step function.

The characteristic masses :math:`M_{\min}`, :math:`M_0`, and
:math:`M_1` control central occupation and satellite abundance.
The parameter :math:`\sigma_{\ln M}` controls the width of the
central occupation transition, and :math:`\alpha` controls the
satellite occupation slope.

The full galaxy profile, central-satellite prescription, satellite
spatial distribution, and galaxy two-point moments are evaluated
by CCL.

Redshift evolution
~~~~~~~~~~~~~~~~~~

The CCL HOD prescription supports scale-factor-dependent parameters
of the form

.. math::

   X(a)
   =
   X_0 + X_p(a-a_{\rm pivot}),

where :math:`X_0` is the parameter value at the pivot scale factor
and :math:`X_p` controls its evolution.

For logarithmic mass parameters, this evolution is applied to the
logarithmic mass rather than the mass itself.

DSF preserves the native CCL parameterization while converting
logarithmic mass inputs to native CCL units.

Baryonic effects
----------------

Baryonic processes can redistribute matter within dark matter halos
and modify their internal density profiles.

DSF provides a phenomenological concentration-rescaling prescription,

.. math::

   c_{\rm modified}(M,z)
   =
   f_c\,c_{\rm baseline}(M,z),

where :math:`f_c` is a dimensionless parameter.

The baseline model is recovered when :math:`f_c=1`.
The modified concentration relation is supplied to the halo profiles
constructed by DSF.

This prescription modifies halo structure through concentration
rescaling and is not a complete hydrodynamical feedback model.

Intrinsic alignments
--------------------

Intrinsic alignments arise from correlations between galaxy shapes
and the surrounding matter distribution.

DSF uses a nonlinear alignment (NLA) prescription for the
galaxy-intrinsic power spectrum,

.. math::

   P_{gI}(k,z)
   =
   -b_g(z) A_{\rm IA}(z)
   C_1\rho_{\rm crit,0}
   \frac{\Omega_m}{D(z)}
   P_{mm}^{\rm NL}(k,z),

where :math:`b_g` is the effective galaxy bias,
:math:`A_{\rm IA}` is the intrinsic-alignment amplitude,
:math:`D(z)` is the linear growth factor normalized at redshift zero,
and :math:`P_{mm}^{\rm NL}` is the nonlinear matter power spectrum.

The default normalization is

.. math::

   C_1\rho_{\rm crit,0}=0.0134.

The effective galaxy bias can be supplied explicitly or calculated
from the large-scale limit of the halo-model galaxy profile.

The intrinsic-alignment amplitude can depend on redshift and
tomographic bin.
Its contribution to the excess surface density is described in
:doc:`data_vector`.

Lens magnification
------------------

Gravitational magnification modifies the observed lens population
through flux magnification and angular-area distortion.

The magnification contribution is controlled by the lens number-count
slope :math:`\alpha_{\rm lens}`, with the response proportional to

.. math::

   \alpha_{\rm lens}-1.

The contribution vanishes for :math:`\alpha_{\rm lens}=1`.

DSF evaluates the corresponding angular correlations using CCL.
Their conversion into an excess surface density contribution is
described in :doc:`data_vector`.

Power spectra
-------------

The physical model provides the galaxy-matter and galaxy-galaxy
power spectra,

.. math::

   P_{gm}(k,z), \qquad P_{gg}(k,z),

and, when intrinsic alignments are enabled, the galaxy-intrinsic
power spectrum :math:`P_{gI}(k,z)`.

For the gravitational excess surface density projection, DSF
constructs the density-weighted spectrum

.. math::

   P_{\Delta\Sigma}(k,z)
   =
   \bar{\rho}_{m,0}P_{gm}(k,z),

where :math:`\bar{\rho}_{m,0}` is the present-day mean comoving
matter density.

These spectra are represented by native CCL ``Pk2D`` objects.
The density-weighted spectrum is used for the excess surface density
projection, while the galaxy-matter and galaxy-galaxy spectra enter
the covariance calculation.

For practical model configuration and parameter variation, see
:doc:`../examples/modelling`.
