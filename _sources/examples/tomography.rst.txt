.. |dsflogo| image:: ../_static/dsf_logo.svg
   :alt: DSF logo
   :height: 40px
   :class: inline-dsf-logo

|dsflogo| Tomography
====================

DSF uses `Binny <https://binny-org.github.io/binny/main/index.html>`_
to construct theoretical lens and source populations from survey presets,
parent redshift distributions, or predefined tomographic bins.

The :class:`~dsf.tomography.builder.Tomography` class configures both
populations and selects lens-source bin pairs.

Default tomography
------------------

By default, DSF uses DESI LRG lenses and LSST Y1 sources.

.. code-block:: python

   from dsf import Tomography

   tomo = Tomography()
   inputs = tomo.prepare_bins()

   lens = inputs["lens_result"]
   source = inputs["source_result"]
   bin_pairs = inputs["bin_pairs"]

The returned distributions describe the true redshift populations
within the selected tomographic bins.

A cosmology is not required to construct the redshift distributions
or select lens-source pairs.

Survey tomography
-----------------

This example uses the `survey presets provided by Binny
<https://binny-org.github.io/binny/main/examples/surveys/survey_presets.html>`_
to construct three DESI LRG lens bins and LSST Y1 source bins.
Lens-source pairs are selected by requiring the mean source redshift
to exceed the mean lens redshift, with at most 10% fractional overlap.

Lens distributions are shown as unfilled outlines, while source
distributions are filled.

.. plot::
   :include-source:

   from itertools import cycle

   import matplotlib.pyplot as plt
   import numpy as np

   from dsf import palette, Tomography, style

   tomo = Tomography(
       lens={
           "survey": "desi",
           "sample": "lrg_sgc",
           "role": "lens",
           "overrides": {
               "bins": {"edges": [0.4, 0.6, 0.8, 1.0]},
           },
       },
       source={
           "survey": "lsst",
           "fraction_mode": "selected",
           "year": "1",
           "role": "source",
       },
       overlap_threshold=0.10,
       source_behind_lens=True,
   )

   inputs = tomo.prepare_bins()
   lens = inputs["lens_result"]
   source = inputs["source_result"]

   style.apply()

   fig, ax = plt.subplots()

   for (key, nz), color in zip(
       sorted(lens.bins.items()), cycle(palette)
   ):
       z = np.asarray(lens.z).reshape(-1)
       nz = np.asarray(nz).reshape(-1)

       ax.fill_between(
           z, 0, nz,
           facecolor=color,
           edgecolor=color,
           alpha=0.8,
           zorder=2,
           label=f"Lens bin {key + 1}",
       )

   for (key, nz), color in zip(
       sorted(source.bins.items()), cycle(palette)
   ):
       z = np.asarray(source.z).reshape(-1)
       nz = np.asarray(nz).reshape(-1)

       ax.fill_between(
           z, 0, nz,
           facecolor="none",
           edgecolor=color,
           zorder=3,
           label=f"Source bin {key + 1}",
       )

   ax.set(
       xlabel=r"Redshift $z$",
       ylabel=r"Normalized $n_i(z)$",
       title="DESI LRG and LSST Y1 tomography",
   )
   ax.set_ylim(bottom=0)
   ax.legend(ncol=2)
   fig.tight_layout()
   plt.show()

   print("Selected lens-source pairs:")
   for lens_bin, source_bin in inputs["bin_pairs"]:
       print(f"  Lens {lens_bin + 1} - Source {source_bin + 1}")

Synthetic tomography
--------------------

DSF constructs two spectroscopic lens bins and four photometric source
bins from Smail redshift distributions using Binny internally.
The lenses include spectroscopic uncertainties, while the sources include
photometric scatter, mean-redshift offsets, and 5% outliers.
Population fractions are calculated from the resulting tomography.

Spectroscopic uncertainties affect the lens population selection.
The subsequent lensing calculation assumes known lens redshifts.
Photometric source uncertainties also enter the lensing weights.

.. plot::
   :include-source:

   from itertools import cycle

   import matplotlib.pyplot as plt
   import numpy as np

   from dsf import Tomography, nz_model, palette, style

   z_lens = np.linspace(0.1, 1.5, 500)
   z_source = np.linspace(0.0, 4.0, 500)

   nz_lens = nz_model(
       "smail", z_lens,
       z0=0.18, alpha=2.0, beta=1.5,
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
               "bins": {"scheme": "equipopulated", "n_bins": 2},
               "uncertainties": {
                   "completeness": [0.99] * 2,
                   "catastrophic_frac": 0.01,
                   "leakage_model": "neighbor",
                   "specz_scatter": 0.03,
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
               "bins": {"scheme": "equipopulated", "n_bins": 4},
               "uncertainties": {
                   "scatter_scale": [0.02, 0.03, 0.035, 0.04],
                   "mean_offset": 0.005,
                   "outlier_frac": 0.05,
                   "outlier_scatter_scale": 0.15,
               },
               "sample_properties": {
                   "number_density": {
                       "n_gal_arcmin2": 20.0,
                       "fraction_mode": "parent",
                   },
               },
           },
       },
       overlap_threshold=0.10,
       source_behind_lens=True,
   )

   inputs = tomo.prepare_bins()
   lens = inputs["lens_result"]
   source = inputs["source_result"]

   style.apply()

   fig, ax = plt.subplots()

   for (key, nz), color in zip(
       sorted(lens.bins.items()), cycle(palette)
   ):
       z = np.asarray(lens.z).reshape(-1)
       nz = np.asarray(nz).reshape(-1)

       ax.fill_between(
           z, 0, nz,
           facecolor=color,
           edgecolor=color,
           alpha=0.8,
           zorder=2,
           label=f"Lens bin {key + 1}",
       )

   for (key, nz), color in zip(
       sorted(source.bins.items()), cycle(palette)
   ):
       z = np.asarray(source.z).reshape(-1)
       nz = np.asarray(nz).reshape(-1)

       ax.fill_between(
           z, 0, nz,
           facecolor="none",
           edgecolor=color,
           zorder=3,
           label=f"Source bin {key + 1}",
       )

   ax.set(
       xlabel=r"Redshift $z$",
       ylabel=r"Normalized $n_i(z)$",
       title="Synthetic lens and source tomography",
   )
   ax.set_ylim(bottom=0)
   ax.legend(ncol=2)
   fig.tight_layout()
   plt.show()

   print("Selected lens-source pairs:")
   for lens_bin, source_bin in inputs["bin_pairs"]:
       print(f"  Lens {lens_bin + 1} - Source {source_bin + 1}")

Distance-based binning
----------------------

Tomographic boundaries can be defined using equal intervals in
comoving distance rather than redshift.

.. code-block:: python

   import numpy as np
   import pyccl as ccl

   from dsf import (
       Tomography,
       comoving_distance_h,
       equidistant_chi_edges,
   )

   cosmo = ccl.CosmologyVanillaLCDM(transfer_function="bbks")
   z = np.linspace(0.4, 1.0, 1000)

   chi = comoving_distance_h(cosmo, z)
   edges = equidistant_chi_edges(z, chi, n_bins=3)

   tomo = Tomography(
       lens={
           "survey": "desi",
           "sample": "lrg_sgc",
           "role": "lens",
           "overrides": {
               "bins": {"edges": edges.tolist()},
           },
       },
   )

   inputs = tomo.prepare_bins()

The returned boundaries are expressed in redshift.
Equal comoving-distance intervals do not generally enclose equal
galaxy populations or equal comoving volumes.

For cosmological forecasts, construct the boundaries using the
fiducial cosmology and keep them fixed during parameter variation.

DSF also exposes ``generalized_tomographic_edges`` for more general
binning prescriptions.


Configuration
-------------

``Tomography`` accepts separate ``lens`` and ``source`` dictionaries.
For survey presets, the supported entries include:

* ``survey``: Survey name, such as ``"desi"`` or ``"lsst"``.
* ``sample``: Galaxy sample, such as ``"lrg_sgc"``.
* ``year``: Survey observing year.
* ``role``: Sample role, ``"lens"`` or ``"source"``.
* ``scenario``: Optional survey scenario.
* ``overrides``: Modifications to the Binny preset.
* ``fraction_mode``: Population fractions relative to the parent
  or selected population.

When omitted, the lens and source configurations default to DESI LRG
and LSST Y1, respectively.

For custom redshift distributions, provide:

* ``z``: Redshift grid.
* ``nz``: Parent redshift distribution.
* ``config``: Binny tomography specification containing the binning
  scheme and optional uncertainty parameters.

For predefined bins, provide ``z``, ``bins``, and ``config`` instead.

The ``config`` entry can be a Python dictionary or a path to a YAML
configuration file following the Binny specification.

Lens-source pair selection is controlled by:

* ``overlap_threshold``: Maximum fractional redshift-distribution overlap
  (default ``0.10``).
* ``source_behind_lens``: Require the mean source-bin redshift to exceed
  the mean lens-bin redshift (default ``True``).

Bin centers are calculated from the mean redshift of each distribution.


Tomography products
-------------------

``prepare_bins()`` returns a dictionary with the following entries:

* ``lens_result``, ``source_result``: Binny ``Tomography`` objects.
* ``lens_bin_centers``, ``source_bin_centers``: Mean bin redshifts.
* ``lens_population_stats``, ``source_population_stats``: Population
  statistics, including number densities.
* ``lens_shape_stats``, ``source_shape_stats``: Shape statistics.
* ``lens_metadata``, ``source_metadata``: Tomographic metadata.
* ``bin_pairs``: Selected lens-source index pairs.

Each Binny ``Tomography`` result provides ``z``, ``nz``, ``bins``,
``metadata``, ``spec``, and ``survey_metadata`` attributes.

For example:

.. code-block:: python

   inputs = tomo.prepare_bins()

   bin_pairs = inputs["bin_pairs"]
   lens_density = inputs["lens_population_stats"]["comoving_density_per_bin"]
   lens_metadata = inputs["lens_result"].metadata

Bin indices are zero-based and correspond to the Binny bin dictionary keys.

See :doc:`../theory/conventions` for the number-density conventions.

Population statistics
---------------------

Providing a cosmology and survey area allows DSF to calculate
theoretical comoving volumes, galaxy counts, and number densities.

.. code-block:: python

   import pyccl as ccl

   from dsf import Tomography

   cosmo = ccl.CosmologyVanillaLCDM(transfer_function="bbks")

   tomo = Tomography()

   inputs = tomo.prepare_bins(
       cosmo=cosmo,
       area_deg2=1000.0,
   )

   population = inputs["lens_population_stats"]

   volumes = population["volume_per_bin"]
   counts = population["total_count_per_bin"]
   angular_density = population["angular_density_per_bin"]
   comoving_density = population["comoving_density_per_bin"]

The population statistics include:

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Quantity
     - Units
   * - ``volume_per_bin``
     - :math:`(\mathrm{Mpc}/h)^3`
   * - ``total_count_per_bin``
     - Dimensionless
   * - ``angular_density_per_bin``
     - :math:`\mathrm{arcmin}^{-2}`
   * - ``comoving_density_per_bin``
     - :math:`h^3\,\mathrm{Mpc}^{-3}`

Volumes are calculated using the nominal redshift boundaries of each
bin and the supplied survey area.

When comoving number densities are supplied, DSF uses them together
with the theoretical volumes to calculate galaxy counts.
Otherwise, supplied counts or angular densities are used.

Original population statistics are retained in
``input_population_stats``.

An effective angular number density can be supplied through
``sample_properties.number_density.n_eff_arcmin2``.
The corresponding per-bin values are available through
``effective_angular_density_per_bin`` when supplied.

The reference little-h defaults to the value of the supplied
cosmology and can be specified explicitly through ``h_ref``.
Theoretical volumes and completed comoving number densities
use this reference convention.

The comoving unit convention is described in
:doc:`../theory/conventions`.

For supplied comoving densities, ``h_input`` can be specified within
``sample_properties.number_density`` to identify their original
little-h convention.

These are theoretical population quantities, not counts measured
from individual galaxy catalogues.


Predefined tomographic bins
---------------------------

Precomputed tomography requires:

* ``z``: Redshift grid.
* ``bins``: Dictionary of bin-indexed redshift distributions.
* ``config``: Binny metadata containing ``sample_properties`` and
  ``population_fractions``, and optionally ``bin_edges``.

The sample properties must provide number-density information. Population
fractions must be finite and nonnegative. Their sum need not equal
one: incomplete selections can retain less than the parent population,
while overlapping selections can count galaxies more than once.

Population fraction keys must match the supplied bin indices.
Nominal ``bin_edges`` are required when calculating theoretical
survey volumes with a cosmology and survey area.

Predefined source distributions do not by themselves specify a
conditional photometric-redshift error model.

See the `Binny documentation
<https://binny-org.github.io/binny/main/index.html>`_ for additional
survey presets and tomography configuration options.
