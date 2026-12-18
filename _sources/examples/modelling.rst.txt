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

The following example constructs the default physical model and
evaluates the galaxy-matter and galaxy-galaxy power spectra at
different redshifts.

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

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
   )

   spectra = model.power_spectra(cosmo)

   fig, axes = plt.subplots(1, 2, figsize=(12, 5))

   for z, color in zip([0.0, 0.25, 0.5, 1.0, 2.0], palette):
       a = 1.0 / (1.0 + z)

       pk_gm = spectra["pk_gm"](k * h_ref, a) * h_ref**3
       pk_gg = spectra["pk_gg"](k * h_ref, a) * h_ref**3

       label = rf"$z={z:g}$"

       axes[0].loglog(k, pk_gm, color=color, label=label)
       axes[1].loglog(k, pk_gg, color=color, label=label)

   axes[0].set_ylabel(r"$P_{gm}(k)\;[(\mathrm{Mpc}/h)^3]$")
   axes[1].set_ylabel(r"$P_{gg}(k)\;[(\mathrm{Mpc}/h)^3]$")

   for ax in axes:
       ax.set_xlabel(r"$k\;[h/\mathrm{Mpc}]$")
       ax.legend()

   fig.tight_layout()
   plt.show()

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

The amplitude parameter is defined as

.. math::

   S_8 = \sigma_8 \sqrt{\frac{\Omega_m}{0.3}}.

The total matter density includes cold dark matter, baryons, and
massive neutrinos.

A fiducial cosmology can be supplied when varying parameters.
The following example varies the matter density and fluctuation
amplitude independently while retaining fixed reference units.

.. plot::
   :include-source: True

   import numpy as np
   import matplotlib.pyplot as plt

   from dsf import Model, palette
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

   h_ref = cosmo["h"]
   k = np.geomspace(1e-3, 1e1, 200)
   a = 0.7

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
   )

   baseline = model.power_spectra(cosmo, h_ref=h_ref)

   variations = [
       ("Omega_m", [0.26, 0.28, 0.30, 0.32, 0.34]),
       ("S8", [0.72, 0.76, 0.80, 0.84, 0.88]),
   ]

   fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)

   for row, (parameter, values) in enumerate(variations):
       for value, color in zip(values, palette):
           parameters = {"Omega_m": 0.3, "S8": 0.8}
           parameters[parameter] = value

           varied_cosmo = make_ccl_cosmology(
               cosmo,
               **parameters,
           )

           spectra = model.power_spectra(
               varied_cosmo,
               h_ref=h_ref,
           )

           for col, key in enumerate(["pk_gm", "pk_gg"]):
               pk = spectra[key](k * h_ref, a)
               pk_ref = baseline[key](k * h_ref, a)

               axes[row, col].semilogx(
                   k,
                   100 * (pk / pk_ref - 1),
                   color=color,
                   label=f"{parameter} = {value:.2f}",
               )

   axes[0, 0].set_title(r"$P_{gm}$")
   axes[0, 1].set_title(r"$P_{gg}$")

   for ax in axes.flat:
       ax.axhline(0, color="gray", linestyle=":")
       ax.set_ylabel("Relative change [%]")
       ax.legend()

   for ax in axes[-1]:
       ax.set_xlabel(r"$k\;[h/\mathrm{Mpc}]$")

   fig.tight_layout()
   plt.show()

The fractional changes are calculated relative to the fiducial
cosmology at a fixed scale factor.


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

Sensitivity to occupation parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following example varies each of the five principal HOD
parameters independently around a fiducial model.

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
           "siglnM_0": 0.4,
           "alpha_0": 1.0,
       },
   )

   baseline = model.power_spectra(cosmo, h_ref=h_ref)

   variations = [
       ("log10Mmin_0", r"\log_{10}M_{\rm min}", [12.0, 12.5, 13.0]),
       ("log10M0_0", r"\log_{10}M_0", [11.5, 12.0, 12.5]),
       ("log10M1_0", r"\log_{10}M_1", [13.0, 13.5, 14.0]),
       ("siglnM_0", r"\sigma_{\ln M}", [0.2, 0.4, 0.6]),
       ("alpha_0", r"\alpha", [0.8, 1.0, 1.2]),
   ]

   fig, axes = plt.subplots(5, 2, figsize=(12, 16), sharex=True)

   for row, (parameter, symbol, values) in enumerate(variations):
       for value, color in zip(values, palette):
           spectra = model.power_spectra(
               cosmo,
               h_ref=h_ref,
               **{parameter: value},
           )

           for col, key in enumerate(["pk_gm", "pk_gg"]):
               pk = spectra[key](k * h_ref, a)
               pk_ref = baseline[key](k * h_ref, a)

               axes[row, col].semilogx(
                   k,
                   100 * (pk / pk_ref - 1),
                   color=color,
                   label=rf"${symbol}={value:g}$",
               )

   axes[0, 0].set_title(r"$P_{gm}$")
   axes[0, 1].set_title(r"$P_{gg}$")

   for ax in axes.flat:
       ax.axhline(0, color="gray", linestyle=":")
       ax.set_ylabel("Relative change [%]")
       ax.legend()

   for ax in axes[-1]:
       ax.set_xlabel(r"$k\;[h/\mathrm{Mpc}]$")

   fig.tight_layout()
   plt.show()

Each row isolates the effect of a single occupation parameter.
The remaining parameters are held fixed at their fiducial values.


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


Sensitivity to redshift evolution
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The evolution parameters modify the galaxy occupation away from
the pivot scale factor.

The following example compares different evolution slopes for the
central occupation threshold, satellite mass scale, and satellite
power-law slope.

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
   z = np.linspace(0.0, 2.0, 100)
   a = 1.0 / (1.0 + z)
   k = 0.5

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       galaxy_parameters={
           "log10Mmin_0": 12.5,
           "log10M0_0": 12.0,
           "log10M1_0": 13.5,
           "alpha_0": 1.0,
           "log10Mmin_p": 0.0,
           "log10M1_p": 0.0,
           "alpha_p": 0.0,
           "a_pivot": 0.7,
       },
   )

   baseline = model.power_spectra(cosmo, h_ref=h_ref)

   variations = [
       ("log10Mmin_p", [-0.5, 0.0, 0.5]),
       ("log10M1_p", [-0.5, 0.0, 0.5]),
       ("alpha_p", [-0.3, 0.0, 0.3]),
   ]

   fig, axes = plt.subplots(3, 2, figsize=(12, 10), sharex=True)

   for row, (parameter, values) in enumerate(variations):
       for value, color in zip(values, palette):
           spectra = model.power_spectra(
               cosmo,
               h_ref=h_ref,
               **{parameter: value},
           )

           for col, key in enumerate(["pk_gm", "pk_gg"]):
               pk = np.array([
                   spectra[key](k * h_ref, ai) for ai in a
               ])

               pk_ref = np.array([
                   baseline[key](k * h_ref, ai) for ai in a
               ])

               axes[row, col].plot(
                   z,
                   100 * (pk / pk_ref - 1),
                   color=color,
                   label=f"{parameter} = {value:g}",
               )

   axes[0, 0].set_title(r"$P_{gm}$")
   axes[0, 1].set_title(r"$P_{gg}$")

   for ax in axes.flat:
       ax.axhline(0, color="gray", linestyle=":")
       ax.axvline(1.0 / 0.7 - 1.0, color="gray", linestyle="--")
       ax.set_ylabel("Relative change [%]")
       ax.legend()

   for ax in axes[-1]:
       ax.set_xlabel("Redshift")

   fig.suptitle(r"$k=0.5\,h/\mathrm{Mpc}$")
   fig.tight_layout()
   plt.show()

The vertical dashed line indicates the pivot redshift.
The reference model has zero occupation evolution slopes, although
its power spectra still evolve through the underlying cosmology
and halo population.


Conditional luminosity function
-------------------------------

Galaxy occupation can alternatively be described using a conditional
luminosity function (CLF).

The :class:`~dsf.modelling.clf_hod.HaloProfileCacciato` profile
implements the central and satellite occupation prescription of
:cite:t:`Cacciato_2013`.

LFKit evaluates the conditional luminosity functions and their
magnitude integrals, while CCL evaluates the spatial halo profiles
and halo-model power spectra.

See :doc:`../theory/modelling` for the theoretical prescription.

Luminosity-selected galaxy populations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The central and satellite occupation numbers are obtained by
integrating their conditional luminosity functions over the
specified absolute magnitude interval.

The following example compares galaxy populations selected using
different absolute magnitude limits.

.. plot::
   :include-source: True

   import numpy as np
   import matplotlib.pyplot as plt
   import pyccl as ccl

   from dsf import Model, palette
   from dsf.modelling import HaloProfileCacciato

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
       halo={"mass_def": "200m"},
       galaxy_profile_class=HaloProfileCacciato,
       galaxy_2pt_class=ccl.halos.Profile2ptHOD,
       galaxy_parameters={
           "m_bright": -24.0,
           "m_faint": -19.0,
           "m_reference": 4.76,
       },
   )

   fig, axes = plt.subplots(1, 2, figsize=(12, 5))

   for m_faint, color in zip(
       [-18.0, -19.0, -20.0, -21.0, -22.0],
       palette,
   ):
       spectra = model.power_spectra(
           cosmo,
           h_ref=h_ref,
           m_faint=m_faint,
       )

       pk_gm = spectra["pk_gm"](k * h_ref, a) * h_ref**3
       pk_gg = spectra["pk_gg"](k * h_ref, a) * h_ref**3

       label = rf"$-24 < \mathcal{{M}} < {m_faint:g}$"

       axes[0].loglog(k, pk_gm, color=color, label=label)
       axes[1].loglog(k, pk_gg, color=color, label=label)

   axes[0].set_ylabel(r"$P_{gm}(k)\;[(\mathrm{Mpc}/h)^3]$")
   axes[1].set_ylabel(r"$P_{gg}(k)\;[(\mathrm{Mpc}/h)^3]$")

   for ax in axes:
       ax.set_xlabel(r"$k\;[h/\mathrm{Mpc}]$")
       ax.legend()

   fig.tight_layout()
   plt.show()

Changing the magnitude selection changes the central and satellite
occupation numbers and consequently the halo populations contributing
to the power spectra.

The example adopts the 200m halo mass definition and an illustrative
SDSS r-band reference magnitude of 4.76.

The reference little-h is passed automatically to the CLF profile.
The profile converts native CCL halo masses before evaluating the
occupation integrals.

The magnitude selection must be consistent with the adopted
luminosity-function calibration.


Sensitivity to CLF parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The CLF parameters control the relation between galaxy luminosity
and halo mass, the satellite abundance, and the luminosity
distributions of central and satellite galaxies.

The following example varies the nine principal CLF parameters
independently around their fiducial values.

.. plot::
   :include-source: True

   import numpy as np
   import matplotlib.pyplot as plt
   import pyccl as ccl

   from dsf import Model, palette
   from dsf.modelling import HaloProfileCacciato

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
       halo={"mass_def": "200m"},
       galaxy_profile_class=HaloProfileCacciato,
       galaxy_2pt_class=ccl.halos.Profile2ptHOD,
       galaxy_parameters={
           "m_bright": -24.0,
           "m_faint": -19.0,
           "m_reference": 4.76,
           "log_m1": 11.24,
           "log_l0": 9.95,
           "gamma1": 3.18,
           "gamma2": 0.245,
           "sigma_c": 0.157,
           "alpha_s": -1.18,
           "b0": -1.17,
           "b1": 1.53,
           "b2": -0.217,
       },
   )

   baseline = model.power_spectra(cosmo, h_ref=h_ref)

   groups = {
       "Central luminosity relation": [
           ("log_m1", r"\log_{10}M_1", 11.24, 0.2),
           ("log_l0", r"\log_{10}L_0", 9.95, 0.1),
           ("gamma1", r"\gamma_1", 3.18, 0.3),
           ("gamma2", r"\gamma_2", 0.245, 0.05),
       ],
       "Satellite abundance": [
           ("b0", r"b_0", -1.17, 0.2),
           ("b1", r"b_1", 1.53, 0.2),
           ("b2", r"b_2", -0.217, 0.05),
       ],
       "Luminosity distributions": [
           ("sigma_c", r"\sigma_c", 0.157, 0.03),
           ("alpha_s", r"\alpha_s", -1.18, 0.2),
       ],
   }

   for title, variations in groups.items():
       fig, axes = plt.subplots(
           len(variations),
           2,
           figsize=(12, 3.5 * len(variations)),
           sharex=True,
           squeeze=False,
       )

       for row, (parameter, symbol, fiducial, step) in enumerate(variations):
           values = [fiducial - step, fiducial, fiducial + step]

           for value, color in zip(values, palette):
               spectra = model.power_spectra(
                   cosmo,
                   h_ref=h_ref,
                   **{parameter: value},
               )

               for col, key in enumerate(["pk_gm", "pk_gg"]):
                   pk = spectra[key](k * h_ref, a)
                   pk_ref = baseline[key](k * h_ref, a)

                   axes[row, col].semilogx(
                       k,
                       100 * (pk / pk_ref - 1),
                       color=color,
                       label=rf"${symbol}={value:g}$",
                   )

       axes[0, 0].set_title(r"$P_{gm}$")
       axes[0, 1].set_title(r"$P_{gg}$")

       for ax in axes.flat:
           ax.axhline(0, color="gray", linestyle=":")
           ax.set_ylabel("Relative change [%]")
           ax.legend()

       for ax in axes[-1]:
           ax.set_xlabel(r"$k\;[h/\mathrm{Mpc}]$")

       fig.suptitle(title)
       fig.tight_layout()
       plt.show()

The parameter variations are illustrative and are not intended to
represent observational confidence intervals.

The CLF parameters can be varied through ``power_spectra()``
without constructing a new model.

For parameter forecasts, the desired continuous CLF parameters
must additionally be declared through ``forecast_parameters``.
See :doc:`forecast` for a CLF forecasting example.


Baryonic modifications
----------------------

DSF supports a multiplicative rescaling of halo concentration,

.. math::

   c_{\rm modified}(M,z) = f_c\,c(M,z).

The dimensionless parameter :math:`f_c` must be positive.
A value of unity recovers the original concentration prescription.

The following example compares the galaxy-matter and galaxy-galaxy
power spectra for different concentration-rescaling amplitudes.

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
       baryons={"f_c": 1.0},
   )

   baseline = model.power_spectra(cosmo, h_ref=h_ref)

   fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex="col")

   for fc, color in zip([0.6, 0.8, 1.0, 1.2, 1.4], palette):
       spectra = model.power_spectra(cosmo, h_ref=h_ref, f_c=fc)

       for i, key in enumerate(["pk_gm", "pk_gg"]):
           pk = spectra[key](k * h_ref, a)
           pk_ref = baseline[key](k * h_ref, a)

           axes[0, i].loglog(
               k, pk * h_ref**3,
               color=color,
               label=rf"$f_c={fc}$",
           )

           axes[1, i].semilogx(
               k, 100 * (pk / pk_ref - 1),
               color=color,
           )

   axes[0, 0].set_ylabel(r"$P_{gm}(k)\;[(\mathrm{Mpc}/h)^3]$")
   axes[0, 1].set_ylabel(r"$P_{gg}(k)\;[(\mathrm{Mpc}/h)^3]$")

   for ax in axes[0]:
       ax.legend()

   for ax in axes[1]:
       ax.axhline(0, color="gray", linestyle=":")
       ax.set_xlabel(r"$k\;[h/\mathrm{Mpc}]$")
       ax.set_ylabel("Relative change [%]")

   fig.tight_layout()
   plt.show()

The upper panels show the power spectra, while the lower panels
show the percentage change relative to the unmodified concentration
prescription.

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

Alignment amplitude
~~~~~~~~~~~~~~~~~~~

The dimensionless amplitude ``A_IA`` controls the strength of
intrinsic alignments.
Setting ``A_IA=0`` removes the intrinsic alignment contribution.

The following example compares positive, negative, and vanishing
alignment amplitudes.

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
       intrinsic_alignments={
           "A_IA": 1.0,
           "C1rhocrit": 0.0134,
       },
   )

   fig, axes = plt.subplots(1, 2, figsize=(12, 5))

   for amplitude, color in zip([-2.0, -1.0, 0.0, 1.0, 2.0], palette):
       spectra = model.power_spectra(
           cosmo,
           h_ref=h_ref,
           A_IA=amplitude,
       )

       pk_gm = spectra["pk_gm"](k * h_ref, a)

       if "pk_gi" in spectra:
           pk_gi = spectra["pk_gi"](k * h_ref, a)
       else:
           pk_gi = np.zeros_like(k)

       label = rf"$A_{{\rm IA}}={amplitude:g}$"

       axes[0].semilogx(
           k, pk_gi * h_ref**3,
           color=color, label=label,
       )

       axes[1].semilogx(
           k, pk_gi / pk_gm,
           color=color, label=label,
       )

   axes[0].set_yscale("symlog", linthresh=1.0)
   axes[0].set_ylabel(r"$P_{gI}(k)\;[(\mathrm{Mpc}/h)^3]$")
   axes[1].set_ylabel(r"$P_{gI}(k)/P_{gm}(k)$")

   for ax in axes:
       ax.axhline(0, color="gray", linestyle=":")
       ax.set_xlabel(r"$k\;[h/\mathrm{Mpc}]$")
       ax.legend()

   fig.tight_layout()
   plt.show()

The galaxy-intrinsic power spectrum is constructed using the
nonlinear matter power spectrum and galaxy bias.
The signed spectrum is shown using a symmetric logarithmic scale.

Redshift dependence
~~~~~~~~~~~~~~~~~~~

Even for a constant intrinsic alignment amplitude, the
galaxy-intrinsic power spectrum evolves with redshift.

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

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       intrinsic_alignments={"A_IA": 1.0},
   )

   spectra = model.power_spectra(cosmo, h_ref=h_ref)

   fig, axes = plt.subplots(1, 2, figsize=(12, 5))

   for z, color in zip([0.0, 0.25, 0.5, 1.0, 2.0], palette):
       a = 1.0 / (1.0 + z)

       pk_gi = spectra["pk_gi"](k * h_ref, a)
       pk_gm = spectra["pk_gm"](k * h_ref, a)

       axes[0].loglog(
           k, np.abs(pk_gi) * h_ref**3,
           color=color, label=rf"$z={z:g}$",
       )

       axes[1].semilogx(
           k, pk_gi / pk_gm,
           color=color, label=rf"$z={z:g}$",
       )

   axes[0].set_ylabel(r"$|P_{gI}(k)|\;[(\mathrm{Mpc}/h)^3]$")
   axes[1].set_ylabel(r"$P_{gI}(k)/P_{gm}(k)$")

   for ax in axes:
       ax.set_xlabel(r"$k\;[h/\mathrm{Mpc}]$")
       ax.legend()

   fig.tight_layout()
   plt.show()

The redshift dependence includes the evolution of the matter
power spectrum, the alignment normalization, and the galaxy bias.


Redshift-dependent alignment amplitude
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The alignment amplitude can also be supplied as a tuple containing
redshifts and amplitude values.

DSF interpolates the supplied values linearly in redshift and uses
constant continuation outside the tabulated interval.

The following example compares constant, increasing, and decreasing
alignment amplitudes.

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
   z = np.linspace(0.0, 2.0, 100)
   a = 1.0 / (1.0 + z)
   k = 0.5

   z_grid = np.array([0.0, 0.5, 1.0, 1.5, 2.0])

   histories = {
       "Constant": np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
       "Increasing": np.array([0.5, 1.0, 1.5, 2.0, 2.5]),
       "Decreasing": np.array([2.5, 2.0, 1.5, 1.0, 0.5]),
       "Intermediate peak": np.array([0.5, 1.0, 2.0, 1.0, 0.5]),
   }

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       intrinsic_alignments={"A_IA": 1.0},
   )

   fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

   for (label, values), color in zip(histories.items(), palette):
       spectra = model.power_spectra(
           cosmo,
           h_ref=h_ref,
           A_IA=(z_grid, values),
       )

       pk_gi = np.array([
           spectra["pk_gi"](k * h_ref, ai)
           for ai in a
       ])

       pk_gm = np.array([
           spectra["pk_gm"](k * h_ref, ai)
           for ai in a
       ])

       axes[0].plot(
           z_grid, values,
           marker="o", color=color, label=label,
       )

       axes[1].plot(
           z, pk_gi * h_ref**3,
           color=color,
       )

       axes[2].plot(
           z, pk_gi / pk_gm,
           color=color,
       )

   axes[0].set_ylabel(r"$A_{\rm IA}(z)$")
   axes[1].set_ylabel(r"$P_{gI}(k,z)\;[(\mathrm{Mpc}/h)^3]$")
   axes[2].set_ylabel(r"$P_{gI}(k,z)/P_{gm}(k,z)$")

   axes[0].legend()

   for ax in axes:
       ax.set_xlabel("Redshift")

   fig.suptitle(r"$k=0.5\,h/\mathrm{Mpc}$")
   fig.tight_layout()
   plt.show()

The first panel shows the supplied alignment histories.
The remaining panels show their effect on the galaxy-intrinsic
power spectrum and its relative amplitude with respect to the
galaxy-matter power spectrum.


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

Magnification slope dependence
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The projected magnification contribution can be evaluated directly
using :func:`~dsf.modelling.mag_bias.magnification_shear`.

The following example compares different magnification slopes for
fixed lens and source redshift distributions.

.. plot::
   :include-source: True

   import numpy as np
   import matplotlib.pyplot as plt
   import pyccl as ccl

   from dsf import nz_model, palette
   from dsf.modelling import magnification_shear

   cosmo = ccl.CosmologyVanillaLCDM(
       transfer_function="eisenstein_hu",
       matter_power_spectrum="halofit",
   )

   z_lens = np.linspace(0.2, 0.8, 101)
   z_source = np.linspace(0.1, 2.5, 241)

   nz_lens = nz_model(
       "smail", z_lens,
       z0=0.3, alpha=2.0, beta=1.0,
       normalize=True,
   )

   nz_source = nz_model(
       "smail", z_source,
       z0=0.5, alpha=2.0, beta=1.0,
       normalize=True,
   )

   theta = np.geomspace(0.01, 1.0, 100)

   fig, ax = plt.subplots(figsize=(8, 5))

   for alpha, color in zip([0.0, 0.5, 1.0, 1.5, 2.0], palette):
       shear = magnification_shear(
           cosmo,
           theta=theta,
           z_lens=z_lens,
           nz_lens=nz_lens,
           z_source=z_source,
           nz_source=nz_source,
           alpha_lens=alpha,
       )

       ax.semilogx(
           theta * 60,
           shear,
           color=color,
           label=rf"$\alpha_{{\rm lens}}={alpha:g}$",
       )

   ax.axhline(0, color="gray", linestyle=":")
   ax.set_xlabel(r"$\theta\;[\mathrm{arcmin}]$")
   ax.set_ylabel(r"$\gamma_t^{\rm mag}$")
   ax.legend()

   fig.tight_layout()
   plt.show()

The magnification contribution changes sign around
:math:`\alpha_{\rm lens}=1`, where it vanishes.

See :doc:`data_vector` for its contribution to the full
tomographic excess surface density.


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
