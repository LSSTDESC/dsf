.. |dsflogo| image:: ../_static/dsf_logo.svg
   :alt: DSF logo
   :height: 40px
   :class: inline-dsf-logo

|dsflogo| Data vector
=====================

The :class:`~dsf.data_vector.calculator.DataVector` class calculates
the theoretical galaxy-galaxy lensing excess surface density,
:math:`\Delta\Sigma`, from a physical model or a precomputed CCL
power spectrum.

DSF supports single-redshift profiles, lens-redshift averaging,
and pair-weighted tomographic predictions.

See :doc:`modelling` for physical model configuration and
:doc:`tomography` for lens and source populations.

Single-redshift prediction
--------------------------

The excess surface density at a given lens redshift is

.. math::

   \Delta\Sigma(R,z_l)
   = \overline{\Sigma}(<R,z_l) - \Sigma(R,z_l).

The following example calculates the gravitational contribution
at a single lens redshift using the default halo model.

.. plot::
   :include-source:
   :context: reset

   import matplotlib.pyplot as plt
   import numpy as np
   import pyccl as ccl

   from dsf import DataVector, Model, palette, style

   cosmo = ccl.CosmologyVanillaLCDM(
       transfer_function="eisenstein_hu",
       matter_power_spectrum="halofit",
   )

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
   )

   calculator = DataVector(model=model)

   r = np.geomspace(0.2, 30.0, 50)
   z_lens = 0.55

   delta_sigma = calculator.delta_sigma(
       r=r,
       a=1.0 / (1.0 + z_lens),
       cosmo=cosmo,
   )

   style.apply()

   fig, ax = plt.subplots()

   ax.loglog(r, delta_sigma, color=palette[0])
   ax.set(
       xlabel=r"$R\;[\mathrm{Mpc}/h]$",
       ylabel=r"$\Delta\Sigma\;[hM_\odot/\mathrm{pc}^2]$",
       title=rf"Lens redshift $z_l={z_lens}$",
   )

   fig.tight_layout()
   plt.show()

Projected radii are comoving and expressed in
:math:`\mathrm{Mpc}/h`.
The returned excess surface density is expressed in
:math:`h\mathrm{M}_{\odot}/\mathrm{pc}^2`.

The reference little-h defaults to the little-h of the supplied cosmology.

Luminosity-selected galaxy populations
--------------------------------------

A conditional luminosity function can be used to predict
the excess surface density for galaxies selected by absolute
magnitude.

The CLF-derived halo occupation is configured through ``Model``
and passed directly to ``DataVector``.

The projection interface is identical to that of the standard
halo occupation model.

.. plot::
   :include-source:
   :context: close-figs

   from dsf.modelling import HaloProfileCacciato

   clf_model = Model(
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

   clf_calculator = DataVector(model=clf_model)

   fig, ax = plt.subplots()

   for m_faint, color in zip([-19.0, -20.0, -21.0], palette):
       prediction = clf_calculator.delta_sigma(
           r=r,
           a=1.0 / (1.0 + z_lens),
           cosmo=cosmo,
           m_faint=m_faint,
       )

       ax.loglog(
           r, prediction,
           color=color,
           label=rf"$-24 < m < {m_faint:g}$",
       )

   ax.set(
       xlabel=r"$R\;[\mathrm{Mpc}/h]$",
       ylabel=r"$\Delta\Sigma\;[hM_\odot/\mathrm{pc}^2]$",
       title=rf"Lens redshift $z_l={z_lens}$",
   )
   ax.legend()

   fig.tight_layout()
   plt.show()

The magnitude selection changes the central and satellite
occupations and therefore the galaxy-matter power spectrum.

The same physical model can be used for lens-redshift averaging,
tomographic predictions, covariance calculations, and forecasts.

For tomographic applications, the lens redshift distribution,
number density, and magnitude selection must describe a
consistent galaxy population.

See :doc:`modelling` for the CLF parameterization.


Lens-redshift averaging
-----------------------

The gravitational profile can also be averaged over a lens redshift
distribution,

.. math::

   \langle\Delta\Sigma(R)\rangle_l =
   \frac{
       \int \mathrm{d}z_l\,n_l(z_l)\Delta\Sigma(R,z_l)
   }{
       \int \mathrm{d}z_l\,n_l(z_l)
   }.

This calculation does not include source-dependent lensing weights.

.. plot::
   :include-source:
   :context: close-figs

   z = np.linspace(0.35, 0.75, 101)
   nz = np.exp(-0.5 * ((z - z_lens) / 0.08)**2)

   averaged = calculator.delta_sigma_lens_bin(
       r=r,
       lens_dndz=(z, nz),
       cosmo=cosmo,
   )

   fig, (ax, ax_res) = plt.subplots(
       2, 1,
       sharex=True,
       gridspec_kw={"height_ratios": [3, 1]},
   )

   ax.loglog(
       r, delta_sigma,
       color=palette[0],
       label="Single redshift",
   )
   ax.loglog(
       r, averaged,
       color=palette[1],
       linestyle="--",
       label="Lens-redshift average",
   )

   ax.set_ylabel(
       r"$\Delta\Sigma\;[hM_\odot/\mathrm{pc}^2]$"
   )
   ax.legend()

   ax_res.semilogx(
       r, averaged / delta_sigma - 1,
       color=palette[1],
   )
   ax_res.axhline(0, color="gray", linestyle="--")
   ax_res.set(
       xlabel=r"$R\;[\mathrm{Mpc}/h]$",
       ylabel="Fractional difference",
   )

   fig.tight_layout()
   plt.show()

For tomographic galaxy-galaxy lensing predictions, use the
source-dependent calculation described below.

Tomographic data vectors
------------------------

The tomographic observable includes lens and source redshift
distributions, inverse-critical-surface-density weighting,
photometric-redshift uncertainties, and the geometry of the
projected radial annuli.

The following example constructs synthetic spectroscopic lenses
and photometric sources.

.. plot::
   :include-source:
   :context: close-figs

   from dsf import Tomography, nz_model

   z_lens = np.linspace(0.2, 0.8, 51)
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

   tomo = Tomography(
       lens={
           "z": z_lens,
           "nz": nz_lens,
           "config": {
               "kind": "specz",
               "bins": {
                   "scheme": "equipopulated",
                   "n_bins": 1,
               },
               "sample_properties": {
                   "number_density": {
                       "n_gal_comoving_h3_mpc3": 3e-4,
                   },
               },
           },
       },
       source={
           "z": z_source,
           "nz": nz_source,
           "config": {
               "kind": "photoz",
               "bins": {
                   "scheme": "equipopulated",
                   "n_bins": 2,
               },
               "uncertainties": {
                   "scatter_scale": 0.1,
                   "mean_offset": 0.0,
               },
               "sample_properties": {
                   "number_density": {
                       "n_gal_arcmin2": 20.0,
                       "fraction_mode": "parent",
                   },
               },
           },
       },
       overlap_threshold=1.0,
       source_behind_lens=True,
   )

   inputs = tomo.prepare_bins()

   r = np.geomspace(0.5, 30.0, 30)

   stacked = calculator.stacked_delta_sigma(
       r=r,
       tomography=inputs,
       cosmo=cosmo,
   )

   pairs = inputs["bin_pairs"]
   profiles = stacked.reshape(len(pairs), r.size)

   fig, ax = plt.subplots()

   for (i, j), profile, color in zip(pairs, profiles, palette):
       ax.loglog(
           r, profile,
           color=color,
           label=f"Lens {i + 1}, source {j + 1}",
       )

   ax.set(
       xlabel=r"$R\;[\mathrm{Mpc}/h]$",
       ylabel=r"$\Delta\Sigma\;[hM_\odot/\mathrm{pc}^2]$",
   )
   ax.legend()

   fig.tight_layout()
   plt.show()

The returned data vector is one-dimensional, with length equal to
the number of selected lens-source pairs multiplied by the number
of projected radii.

Each pair occupies a contiguous block, following the order of
``inputs["bin_pairs"]``.

The example deliberately permits overlapping lens and source
populations to illustrate source-dependent lensing contributions.

Baryonic effects
----------------

Baryonic modifications are configured through ``Model`` and propagated
into the gravitational excess surface density.

The following example varies the halo concentration rescaling
parameter while keeping the remaining physical parameters fixed.

.. plot::
   :include-source:
   :context: close-figs

   baryonic_model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       baryons={"f_c": 1.0},
   )

   baryonic_calculator = DataVector(model=baryonic_model)

   a = 1.0 / (1.0 + 0.55)

   baseline = baryonic_calculator.delta_sigma(
       r=r,
       a=a,
       cosmo=cosmo,
   )

   fig, (ax, ax_res) = plt.subplots(
       2, 1,
       sharex=True,
       gridspec_kw={"height_ratios": [3, 1]},
   )

   for f_c, color in zip([0.6, 0.8, 1.0, 1.2, 1.4], palette):
       prediction = baryonic_calculator.delta_sigma(
           r=r,
           a=a,
           cosmo=cosmo,
           f_c=f_c,
       )

       ax.loglog(
           r, prediction,
           color=color,
           label=rf"$f_c={f_c}$",
       )

       ax_res.semilogx(
           r, prediction / baseline - 1,
           color=color,
       )

   ax.set_ylabel(
       r"$\Delta\Sigma\;[hM_\odot/\mathrm{pc}^2]$"
   )
   ax.legend()

   ax_res.axhline(0, color="gray", linestyle="--")
   ax_res.set(
       xlabel=r"$R\;[\mathrm{Mpc}/h]$",
       ylabel="Fractional difference",
   )

   fig.tight_layout()
   plt.show()

Intrinsic alignments and lens magnification
-------------------------------------------

Intrinsic alignments and lens magnification contribute to the
source-dependent tomographic observable.

Both effects are configured through the physical model and
evaluated using ``stacked_delta_sigma()``.

.. plot::
   :include-source:
   :context: close-figs

   systematic_model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
       intrinsic_alignments={"A_IA": 1.0},
       magnification={"alpha_lens": 2.0},
   )

   systematic_calculator = DataVector(model=systematic_model)

   configurations = {
       "Gravitational": (0.0, 1.0),
       "With IA": (1.0, 1.0),
       "With magnification": (0.0, 2.0),
       "With IA and magnification": (1.0, 2.0),
   }

   predictions = {}

   for label, (amplitude, slope) in configurations.items():
       predictions[label] = systematic_calculator.stacked_delta_sigma(
           r=r,
           tomography=inputs,
           cosmo=cosmo,
           A_IA=amplitude,
           alpha_lens=slope,
       ).reshape(len(pairs), r.size)

   fig, axes = plt.subplots(
       len(pairs), 1,
       sharex=True,
       squeeze=False,
       figsize=(9, 4 * len(pairs)),
   )

   baseline = predictions["Gravitational"]

   for index, (i, j) in enumerate(pairs):
       ax = axes[index, 0]

       for (label, prediction), color in zip(
           predictions.items(), palette
       ):
           ax.semilogx(
               r,
               prediction[index] / baseline[index] - 1,
               color=color,
               label=label,
           )

       ax.set(
           ylabel="Fractional difference",
           title=f"Lens {i + 1}, source {j + 1}",
       )
       ax.legend()

   axes[-1, 0].set_xlabel(
       r"$R\;[\mathrm{Mpc}/h]$"
   )

   fig.tight_layout()
   plt.show()

Setting ``A_IA=0`` removes intrinsic alignments.
Setting ``alpha_lens=1`` removes lens magnification.

The combined prediction also includes the correlation between
lens magnification and source intrinsic alignments.

The galaxy-intrinsic contribution vanishes for exact source
redshifts under the Limber approximation and the adopted
inverse-critical-surface-density weighting.

The magnification contribution does not generally vanish in
this limit.

Bin-dependent systematic parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Intrinsic alignment amplitudes can be specified independently
for each source population, while magnification slopes can be
specified independently for each lens population.

The following example compares shared and bin-dependent
intrinsic alignment amplitudes.

.. plot::
   :include-source:
   :context: close-figs

   source_indices = list(inputs["source_result"].bin_indices)

   configurations = {
       "No IA": 0.0,
       "Shared IA": 1.0,
       "Bin-dependent IA": {
           index: 0.5 + position
           for position, index in enumerate(source_indices)
       },
   }

   fig, axes = plt.subplots(
       len(pairs), 1,
       sharex=True,
       squeeze=False,
       figsize=(9, 4 * len(pairs)),
   )

   baseline = systematic_calculator.stacked_delta_sigma(
       r=r,
       tomography=inputs,
       cosmo=cosmo,
       A_IA=0.0,
       alpha_lens=1.0,
   ).reshape(len(pairs), r.size)

   for (label, amplitude), color in zip(
       configurations.items(), palette
   ):
       prediction = systematic_calculator.stacked_delta_sigma(
           r=r,
           tomography=inputs,
           cosmo=cosmo,
           A_IA=amplitude,
           alpha_lens=1.0,
       ).reshape(len(pairs), r.size)

       for index, (i, j) in enumerate(pairs):
           ax = axes[index, 0]

           ax.semilogx(
               r,
               100 * (prediction[index] / baseline[index] - 1),
               color=color,
               label=label,
           )

           ax.set_title(f"Lens {i + 1}, source {j + 1}")

   for ax in axes[:, 0]:
       ax.axhline(0, color="gray", linestyle=":")
       ax.set_ylabel("Relative change [%]")
       ax.legend()

   axes[-1, 0].set_xlabel(r"$R\;[\mathrm{Mpc}/h]$")

   fig.tight_layout()
   plt.show()

The dictionaries use the actual tomographic bin indices.
The same interface supports bin-dependent magnification slopes
through ``alpha_lens``.


Reference cosmology
-------------------

The physical cosmology determines the gravitational signal.
The reference cosmology determines the estimated lensing geometry
and the conversion between angular and projected radial separations.

By default, both cosmologies are identical.

For cosmological parameter variation, the reference cosmology
and reference little-h can be held fixed.

.. code-block:: python

   from dsf.modelling import make_ccl_cosmology

   varied_cosmo = make_ccl_cosmology(
       cosmo,
       h=0.72,
   )

   varied = calculator.stacked_delta_sigma(
       r=r,
       tomography=inputs,
       cosmo=varied_cosmo,
       reference_cosmo=cosmo,
   )

This preserves the reference radial coordinate and lensing-weight
conventions while varying the physical prediction.

Precomputed power spectra
-------------------------

A density-weighted CCL ``Pk2D`` object can be supplied directly,
without configuring a physical model inside the calculator.

.. code-block:: python

   spectra = model.power_spectra(cosmo)

   calculator = DataVector(
       pk2d=spectra["pk_deltasigma"],
   )

   delta_sigma = calculator.delta_sigma(
       r=r,
       a=0.7,
       cosmo=cosmo,
   )

The supplied spectrum must represent

.. math::

   P_{\Delta\Sigma}(k,z)
   = \overline{\rho}_{m,0}P_{gm}(k,z),

in native CCL units.

A dimensionless-density galaxy-matter power spectrum cannot be
substituted directly for the density-weighted spectrum.

Standalone projection
---------------------

The :class:`~dsf.data_vector.projection.Projection` class provides
direct access to the projected gravitational profile.

.. code-block:: python

   from dsf import Projection

   projection = Projection(
       pk2d=spectra["pk_deltasigma"],
   )

   delta_sigma = projection.delta_sigma(
       cosmo=cosmo,
       r=r,
       a=0.7,
   )

The projection uses a second-order Hankel transform.
A custom projection wavenumber grid can be supplied through ``k``.
Both ``Projection`` and ``DataVector`` use ``fftlog`` by default. To use
direct matrix quadrature, pass a backend configuration to either constructor.

.. code-block:: python

   hankel = {
       "backend": "matrix_direct",
       "r_min": 0.1,
       "r_max": 100.0,
       "n_r": 512,
       "n_k": 1024,
   }
   calculator = DataVector(pk2d=spectra["pk_deltasigma"], hankel=hankel)

Set the matrix backend's radial bounds to cover the requested radii.
You can also pass an existing ``HankelTransform`` configured for order two.

See :doc:`hankel` for numerical transform methods and
:doc:`../theory/data_vector` for the theoretical formulation.
