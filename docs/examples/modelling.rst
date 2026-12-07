.. |dsflogo| image:: ../_static/dsf_logo.svg
   :alt: DSF logo
   :height: 40px
   :class: inline-dsf-logo

|dsflogo| Physical modelling
============================

The :class:`~dsf.modelling.model.Model` class configures the physical
ingredients of galaxy-galaxy lensing predictions.

DSF uses native CCL halo-model components to construct galaxy-matter
and galaxy-galaxy power spectra, with optional baryonic modifications,
intrinsic alignments, and lens magnification.

Basic physical model
--------------------

A physical model requires a wavenumber grid and a scale-factor grid.

.. code-block:: python

   import numpy as np
   import pyccl as ccl

   from dsf import Model

   cosmo = ccl.CosmologyVanillaLCDM(
       transfer_function="eisenstein_hu",
       matter_power_spectrum="halofit",
   )

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
   )

   spectra = model.power_spectra(cosmo)

The input wavenumbers are expressed in
:math:`h\,\mathrm{Mpc}^{-1}`.
The returned power spectra are native CCL ``Pk2D`` objects.

By default, the reference little-h is taken from the supplied cosmology.
For cosmological parameter variation, a fixed reference value can be
provided through ``h_ref``.

Cosmological parameterization
-----------------------------

DSF accepts native CCL cosmologies.

The :func:`~dsf.modelling.cosmology.make_ccl_cosmology` utility also
supports parameterizations in terms of :math:`\Omega_m` and :math:`S_8`.

.. code-block:: python

   from dsf.modelling import make_ccl_cosmology

   cosmo = make_ccl_cosmology(
       Omega_m=0.3,
       Omega_b=0.05,
       h=0.7,
       S8=0.8,
       n_s=0.96,
       transfer_function="eisenstein_hu",
       matter_power_spectrum="halofit",
   )

The amplitude parameter is defined as

.. math::

   S_8 = \sigma_8 \sqrt{\frac{\Omega_m}{0.3}}.

The total matter density includes cold dark matter, baryons, and
massive neutrinos.

A fiducial cosmology can also be supplied when varying parameters.

.. code-block:: python

   varied_cosmo = make_ccl_cosmology(
       cosmo,
       Omega_m=0.32,
       S8=0.82,
   )

Halo prescriptions
------------------

The default halo-model configuration is:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Component
     - Default
   * - Mass definition
     - ``200c``
   * - Mass function
     - ``Tinker10``
   * - Halo bias
     - ``Tinker10``
   * - Concentration
     - ``Duffy08``
   * - Matter profile
     - CCL NFW
   * - Galaxy profile
     - CCL HOD
   * - Galaxy two-point profile
     - CCL Profile2ptHOD

Alternative compatible CCL prescriptions can be supplied through
the ``halo`` configuration.

.. code-block:: python

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       halo={
           "mass_def": "200m",
           "mass_function": "Tinker10",
           "halo_bias": "Tinker10",
           "concentration": "Duffy08",
       },
   )

   spectra = model.power_spectra(cosmo)

The halo prescriptions must support the chosen mass definition
and cosmology.

Galaxy occupation
-----------------

Galaxy populations are described by CCL's halo occupation distribution
(HOD) model by default.

HOD parameters can be supplied through ``galaxy_parameters``.

.. code-block:: python

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       galaxy_parameters={
           "log10Mmin_0": 12.5,
           "log10M0_0": 12.0,
           "log10M1_0": 13.5,
           "siglnM_0": 0.4,
           "alpha_0": 1.0,
       },
   )

   spectra = model.power_spectra(cosmo)

Logarithmic HOD mass parameters are expressed in
:math:`\log_{10}[M/(\mathrm{M}_{\odot}/h)]`.
Unspecified HOD parameters retain their native CCL defaults.

Physical parameters can be varied without constructing a new model.

.. code-block:: python

   varied_spectra = model.power_spectra(
       cosmo,
       log10Mmin_0=12.7,
       h_ref=cosmo["h"],
   )

Parameter overrides do not modify the original model configuration.

Redshift-dependent galaxy occupation
------------------------------------

The native CCL HOD model supports scale-factor-dependent parameters
through a linear expansion around a pivot scale factor,

.. math::

   X(a) = X_0 + X_p(a-a_*).

The intercept, slope, and pivot are specified through the corresponding
CCL profile parameters.

.. code-block:: python

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       galaxy_parameters={
           "log10Mmin_0": 12.5,
           "log10Mmin_p": -0.5,
           "log10M1_0": 13.5,
           "log10M1_p": -0.3,
           "alpha_0": 1.0,
           "alpha_p": 0.2,
           "a_pivot": 0.7,
       },
   )

   spectra = model.power_spectra(cosmo)

The mass intercepts follow the DSF reference mass convention.
The slopes describe changes in logarithmic mass per unit scale factor.

The HOD width ``siglnM_0`` follows CCL's natural-logarithm convention.

See the `CCL documentation <https://ccl.readthedocs.io/>`_
for the complete HOD parameterization.


Baryonic modifications
----------------------

DSF supports a multiplicative rescaling of halo concentration,

.. math::

   c_{\rm modified}(M,z) = f_c\,c(M,z).

The dimensionless parameter :math:`f_c` must be positive.
A value of unity recovers the original concentration prescription.

.. code-block:: python

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       baryons={"f_c": 1.0},
   )

   spectra = model.power_spectra(cosmo)

   modified_spectra = model.power_spectra(
       cosmo,
       f_c=0.8,
   )

The concentration rescaling is applied to the configured matter and
galaxy profiles.
It provides a phenomenological description of baryonic effects,
rather than a full baryonic feedback model.

The baryonic parameter ``f_c`` is distinct from the HOD parameters
``fc_0`` and ``fc_p``, which describe the observed fraction of
central galaxies.

Intrinsic alignments
--------------------

Intrinsic alignments are described using the nonlinear alignment
(NLA) model.

Enable intrinsic alignments through the ``intrinsic_alignments``
configuration.

.. code-block:: python

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       intrinsic_alignments={
           "A_IA": 1.0,
           "C1rhocrit": 0.0134,
       },
   )

The dimensionless amplitude ``A_IA`` controls the strength of
intrinsic alignments.
Setting ``A_IA=0`` removes the intrinsic alignment contribution.

The galaxy-intrinsic power spectrum is constructed using the
nonlinear matter power spectrum and galaxy bias.

Lens magnification
------------------

Magnification changes the observed lens galaxy density through
gravitational lensing by foreground matter.

Enable lens magnification through the ``magnification`` configuration.

.. code-block:: python

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       magnification={
           "alpha_lens": 2.0,
       },
   )

The magnification contribution scales with
:math:`\alpha_{\rm lens}-1`.
Setting ``alpha_lens=1`` removes lens magnification.

Unlike baryonic modifications, lens magnification is a projected
contribution rather than a modification of the three-dimensional
galaxy-matter power spectrum.

Combined physical effects
-------------------------

Multiple physical effects can be enabled simultaneously.

.. code-block:: python

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       baryons={"f_c": 1.0},
       intrinsic_alignments={"A_IA": 1.0},
       magnification={"alpha_lens": 2.0},
   )

The physical model configures the available contributions.
The data-vector calculation combines them with the appropriate
tomographic populations, lensing geometry, and pair weights.

Tomographic physical parameters
-------------------------------

Intrinsic alignment amplitudes can vary between source bins,
while magnification slopes can vary between lens bins.

A scalar parameter applies to every corresponding tomographic bin.
Bin-dependent values can be supplied as dictionaries keyed by
the actual tomographic bin indices.

For example, for two source bins and one lens bin:

.. code-block:: python

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       intrinsic_alignments={
           "A_IA": {0: 1.0, 1: 1.5},
       },
       magnification={
           "alpha_lens": {0: 2.0},
       },
   )

Bin-dependent parameters are resolved using the supplied tomography.
Use ``tomographic_power_spectra()`` rather than ``power_spectra()``
when constructing spectra for bin-dependent intrinsic alignments.

The tomographic spectrum construction uses a unit-amplitude
galaxy-intrinsic spectrum, with the corresponding amplitudes
applied during the data-vector calculation.

See :doc:`data_vector` for predictions including these physical effects.


Power-spectrum outputs
----------------------

The physical model returns a dictionary of CCL ``Pk2D`` objects.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Key
     - Quantity
   * - ``pk_gm``
     - Galaxy-matter power spectrum.
   * - ``pk_gg``
     - Galaxy-galaxy power spectrum.
   * - ``pk_deltasigma``
     - Density-weighted galaxy-matter power spectrum.
   * - ``pk_gi``
     - Galaxy-intrinsic alignment power spectrum, when constructed.

The density-weighted spectrum is defined as

.. math::

   P_{\Delta\Sigma}(k,z)
   = \overline{\rho}_{m,0}\,P_{gm}(k,z),

where :math:`\overline{\rho}_{m,0}` is the present-day mean matter
density in comoving units.

The returned spectra use native CCL units.
In particular, ``pk_gm``, ``pk_gg``, and ``pk_gi`` are expressed in
:math:`\mathrm{Mpc}^3`, while ``pk_deltasigma`` is expressed in
:math:`\mathrm{M}_{\odot}`.

These spectra provide the physical inputs for the theoretical data
vector and covariance calculations.

See :doc:`data_vector` and :doc:`covariance` for their use.

Physical parameter variation
----------------------------

The following example compares galaxy-matter and galaxy-galaxy power
spectra for different minimum halo masses.

.. plot::
   :include-source: True

   import numpy as np
   import matplotlib.pyplot as plt
   import pyccl as ccl

   from dsf import Model, palette

   cosmo = ccl.CosmologyVanillaLCDM(
       transfer_function="eisenstein_hu",
       matter_power_spectrum="halofit",
   )

   h_ref = cosmo["h"]
   k = np.geomspace(1e-3, 1e1, 200)
   a = 0.7

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       galaxy_parameters={
           "log10Mmin_0": 12.5,
           "log10M0_0": 12.0,
           "log10M1_0": 13.5,
       },
   )

   fig, axes = plt.subplots(1, 2, figsize=(12, 5))

   for mass, color in zip([12.0, 12.5, 13.0], palette):
       spectra = model.power_spectra(
           cosmo,
           h_ref=h_ref,
           log10Mmin_0=mass,
       )

       pk_gm = spectra["pk_gm"](k * h_ref, a) * h_ref**3
       pk_gg = spectra["pk_gg"](k * h_ref, a) * h_ref**3

       label = rf"$\log_{{10}} M_{{\rm min}} = {mass}$"

       axes[0].loglog(k, pk_gm, color=color, label=label)
       axes[1].loglog(k, pk_gg, color=color, label=label)

   axes[0].set_ylabel(
       r"$P_{gm}(k)\;[(\mathrm{Mpc}/h)^3]$"
   )
   axes[1].set_ylabel(
       r"$P_{gg}(k)\;[(\mathrm{Mpc}/h)^3]$"
   )

   for ax in axes:
       ax.set_xlabel(r"$k\;[h/\mathrm{Mpc}]$")
       ax.legend()

   fig.tight_layout()
   plt.show()

The spectra are evaluated at a fixed scale factor and converted from
native CCL units to the DSF reference unit convention.

Advanced physical models
------------------------

DSF also supports alternative CCL galaxy profile classes through
``galaxy_profile_class`` and ``galaxy_2pt_class``.

Custom galaxy profiles require an explicit two-point profile class.
Continuous parameters intended for forecasting can be declared through
``forecast_parameters``, while logarithmic mass parameters can be
identified through ``log_mass_parameters``.

Alternatively, users can supply a complete set of native CCL
halo-model components:

- ``hmc``
- ``matter_profile``
- ``galaxy_profile``
- ``galaxy_2pt``

All four components must be supplied together.
This mode does not support DSF physical parameter overrides or
additional model configuration.

Externally constructed CCL power spectra can also be supplied directly
to the data-vector and covariance calculations.

See :doc:`data_vector` and :doc:`covariance` for these workflows.
