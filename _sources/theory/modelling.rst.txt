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

Conditional luminosity function
-------------------------------

An alternative to the standard halo occupation distribution is to
describe the galaxy population through its conditional luminosity
function (CLF).

The CLF specifies the expected number of galaxies per unit luminosity
in a halo of mass :math:`M`,

.. math::

   \Phi(L|M)
   =
   \Phi_c(L|M)+\Phi_s(L|M),

where the central and satellite contributions describe distinct
galaxy populations.

DSF implements the Cacciato-style CLF occupation prescription
described in :cite:t:`van_den_Bosch_2013` and
:cite:t:`Cacciato_2013` through
:class:`~dsf.modelling.clf_hod.HaloProfileCacciato`.
The luminosity functions and their integrals are evaluated by
`LFKit <https://cosmology-kit.github.io/lfkit/>`_, while the spatial
halo profiles and power spectra are evaluated by CCL.

Central galaxies
~~~~~~~~~~~~~~~~

The central conditional luminosity function is lognormal in
luminosity,

.. math::

   \Phi_c(L|M)
   =
   \frac{1}{\sqrt{2\pi}\ln(10)\sigma_c L}
   \exp\left[
       -\frac{
           [\log_{10}L-\log_{10}L_c(M)]^2
       }{2\sigma_c^2}
   \right],

where :math:`\sigma_c` is the scatter in logarithmic luminosity.

The characteristic central luminosity is

.. math::

   L_c(M)
   =
   L_0
   \frac{(M/M_1)^{\gamma_1}}
        {(1+M/M_1)^{\gamma_1-\gamma_2}}.

The parameters :math:`\gamma_1` and :math:`\gamma_2` control the
low-mass and high-mass slopes, respectively.
The parameters :math:`M_1` and :math:`L_0` set the characteristic
halo mass and luminosity scales.

The central CLF is normalized such that

.. math::

   \int_0^\infty \mathrm{d}L\,\Phi_c(L|M)=1.

Satellite galaxies
~~~~~~~~~~~~~~~~~~

The satellite conditional luminosity function is described by a
modified Schechter function,

.. math::

   \Phi_s(L|M)
   =
   \frac{\phi_s^*(M)}{L_s^*(M)}
   \left(\frac{L}{L_s^*(M)}\right)^{\alpha_s}
   \exp\left[
       -\left(\frac{L}{L_s^*(M)}\right)^2
   \right].

The characteristic satellite luminosity is related to the central
luminosity through

.. math::

   L_s^*(M)=f_L L_c(M),

with :math:`f_L=0.562` in the original prescription.

The satellite normalization depends on halo mass,

.. math::

   \log_{10}\phi_s^*(M)
   =
   b_0+b_1 x+b_2 x^2,

where

.. math::

   x=\log_{10}
   \left(\frac{M}{10^{12}M_\odot/h}\right).

The parameters :math:`b_0`, :math:`b_1`, and :math:`b_2` control
the mass dependence of the satellite abundance, while
:math:`\alpha_s` controls the faint-end luminosity slope.

Magnitude representation
~~~~~~~~~~~~~~~~~~~~~~~~

LFKit evaluates the conditional luminosity functions per unit
absolute magnitude.

For an absolute magnitude :math:`\mathcal{M}` and reference
magnitude :math:`\mathcal{M}_{\rm ref}`, the numerical luminosity
in the corresponding reference luminosity units is

.. math::

   L(\mathcal{M})
   =
   10^{0.4(\mathcal{M}_{\rm ref}-\mathcal{M})}.

The luminosity and magnitude representations are related by

.. math::

   \Phi_{\mathcal{M}}(\mathcal{M}|M)
   =
   0.4\ln(10)L(\mathcal{M})
   \Phi_L(L(\mathcal{M})|M).

The reference magnitude and luminosity units must be consistent
with the adopted CLF parameter calibration.

Occupation numbers
~~~~~~~~~~~~~~~~~~

For a galaxy sample selected within absolute magnitude limits
:math:`\mathcal{M}_{\rm bright}` and
:math:`\mathcal{M}_{\rm faint}`, the central and satellite
occupation numbers are

.. math::

   N_c(M)
   =
   \int_{\mathcal{M}_{\rm bright}}^{\mathcal{M}_{\rm faint}}
   \mathrm{d}\mathcal{M}\,
   \Phi_c(\mathcal{M}|M),

.. math::

   N_s(M)
   =
   \int_{\mathcal{M}_{\rm bright}}^{\mathcal{M}_{\rm faint}}
   \mathrm{d}\mathcal{M}\,
   \Phi_s(\mathcal{M}|M).

Here the conditional luminosity functions are expressed per unit
absolute magnitude.

The central occupation satisfies :math:`0\leq N_c\leq 1`,
while the satellite occupation is a non-negative expected count.

The satellite occupation is not multiplied by the probability
that the central galaxy lies within the same magnitude interval.
A halo can therefore contain selected satellite galaxies even
when its central galaxy is outside the sample selection.

The total expected occupation is

.. math::

   N_g(M)=N_c(M)+N_s(M).

The occupation integrals are evaluated by LFKit and supplied
to the native CCL halo occupation profile.

Galaxy population statistics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Let :math:`n_h(M,z)=\mathrm{d}n_h/\mathrm{d}M` denote the
differential halo mass function.

The central and satellite comoving number densities are

.. math::

   \bar{n}_c(z)
   =
   \int \mathrm{d}M\,n_h(M,z)N_c(M),

.. math::

   \bar{n}_s(z)
   =
   \int \mathrm{d}M\,n_h(M,z)N_s(M).

The total galaxy number density and satellite fraction are

.. math::

   \bar{n}_g(z)=\bar{n}_c(z)+\bar{n}_s(z),

.. math::

   f_{\rm sat}(z)
   =
   \frac{\bar{n}_s(z)}{\bar{n}_g(z)}.

The effective galaxy bias is

.. math::

   b_g(z)
   =
   \frac{1}{\bar{n}_g(z)}
   \int \mathrm{d}M\,
   n_h(M,z)b_h(M,z)N_g(M),

where :math:`b_h(M,z)` is the halo bias.

The luminosity function of the full galaxy population is related
to the conditional luminosity function through

.. math::

   \Phi(L,z)
   =
   \int \mathrm{d}M\,n_h(M,z)\Phi(L|M).

These relations describe the population implied by the CLF and
halo model.
They do not automatically replace the tomographic population
densities supplied to the DSF covariance calculation.

Halo-model power spectra
~~~~~~~~~~~~~~~~~~~~~~~~

The CLF determines the occupation numbers, while CCL determines
the spatial distribution of galaxies within halos and evaluates
the halo-model power spectra.

For central galaxies located at the halo centre and a normalized
satellite Fourier profile :math:`u_s(k|M,z)`, the galaxy Fourier
kernel is

.. math::

   U_g(k|M,z)
   =
   N_c(M)+N_s(M)u_s(k|M,z).

For a normalized matter Fourier profile :math:`u_m(k|M,z)`,
the corresponding matter kernel is

.. math::

   U_m(k|M,z)=M u_m(k|M,z).

The one-halo galaxy-matter power spectrum is

.. math::

   P_{gm}^{1\mathrm{h}}(k,z)
   =
   \frac{1}{\bar{n}_g(z)\bar{\rho}_{m,0}}
   \int \mathrm{d}M\,
   n_h(M,z)U_g(k|M,z)U_m(k|M,z).

Assuming independent central selection and Poisson satellite
counts, the galaxy pair kernel is

.. math::

   U_{gg}(k|M,z)
   =
   2N_c(M)N_s(M)u_s(k|M,z)
   +
   N_s^2(M)u_s^2(k|M,z).

The corresponding one-halo galaxy-galaxy power spectrum is

.. math::

   P_{gg}^{1\mathrm{h}}(k,z)
   =
   \frac{1}{\bar{n}_g^2(z)}
   \int \mathrm{d}M\,
   n_h(M,z)U_{gg}(k|M,z).

The self-pair contribution is excluded from this expression.

For the standard separable two-halo prescription, define

.. math::

   I_g(k,z)
   =
   \frac{1}{\bar{n}_g(z)}
   \int \mathrm{d}M\,
   n_h(M,z)b_h(M,z)U_g(k|M,z),

.. math::

   I_m(k,z)
   =
   \frac{1}{\bar{\rho}_{m,0}}
   \int \mathrm{d}M\,
   n_h(M,z)b_h(M,z)U_m(k|M,z).

The two-halo contributions are then

.. math::

   P_{gm}^{2\mathrm{h}}(k,z)
   =
   I_g(k,z)I_m(k,z)P_{\rm lin}(k,z),

.. math::

   P_{gg}^{2\mathrm{h}}(k,z)
   =
   I_g^2(k,z)P_{\rm lin}(k,z).

These expressions describe the underlying halo-model
prescription.
The numerical mass integration and normalization corrections
are handled by CCL.

Implementation and assumptions
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The CLF occupation model uses the following assumptions:

* Central galaxies are located at the halo centre.
* Central selection and satellite occupation are independent.
* Satellite counts follow Poisson statistics at fixed halo mass.
* Satellite spatial profiles follow the native CCL HOD
  prescription.
* The CLF parameters are redshift independent in the current
  implementation.
* Halo mass functions, halo bias, concentration relations,
  and matter profiles are supplied through CCL.

The Cacciato CLF parameters are defined using halo masses in
:math:`M_\odot/h`.
DSF converts the native CCL halo masses to these units before
evaluating the occupation integrals.

The CLF occupation prescription does not require a particular
CCL halo mass definition, but the adopted definition must be
consistent with the calibration of the CLF parameters.
The original Cacciato calibration uses halos defined relative
to 200 times the mean matter density :cite:p:`Cacciato_2013`.

The implementation reproduces the Cacciato central and satellite
occupation prescription within the native CCL halo model.
It does not reproduce all ingredients of the original
Cacciato power-spectrum calculation, including its specific
halo-exclusion and scale-dependent halo-bias prescriptions
described in :cite:t:`van_den_Bosch_2013`.

Both the standard HOD and CLF occupation models provide the same
physical power-spectrum interface to the subsequent DSF
data-vector and covariance calculations.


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
