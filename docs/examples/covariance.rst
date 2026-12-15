.. |dsflogo| image:: ../_static/dsf_logo.svg
   :alt: DSF logo
   :height: 40px
   :class: inline-dsf-logo

|dsflogo| Analytical covariance
===============================

DSF constructs Gaussian covariance matrices for theoretical
galaxy-galaxy lensing and projected galaxy-clustering observables.

The covariance combines cosmological power spectra, tomographic
populations, survey volume, galaxy shot noise, and source shape noise.

Basic covariance
----------------

Construct the physical power spectra and tomographic populations
before evaluating the covariance.

.. plot::
   :include-source:
   :context: close-figs

   import matplotlib.pyplot as plt
   import numpy as np

   from dsf import Covariance, Model, Tomography, cmap, style
   from dsf.modelling import make_ccl_cosmology

   style.apply()

   cosmo = make_ccl_cosmology(
       transfer_function="eisenstein_hu",
       matter_power_spectrum="halofit",
   )

   model = Model(
       k_array=np.geomspace(1e-4, 1e2, 256),
       a_array=np.linspace(0.3, 1.0, 32),
   )

   tomography = Tomography(
       overlap_threshold=1.0,
       source_behind_lens=True,
   )
   inputs = tomography.prepare_bins()

   spectra = model.power_spectra(cosmo)

   rp_bin_edges = np.geomspace(2.0, 20.0, 6)

   hankel_config = {
       "r_min": 0.5,
       "r_max": 25.0,
       "n_zeros": 5000,
       "taper": False,
   }

   covariance = Covariance(
       cosmo=cosmo,
       tomography=inputs,
       rp_bin_edges=rp_bin_edges,
       area_deg2=5000.0,
       sigma_e=0.26,
       pk_gg=spectra["pk_gg"],
       pk_gm=spectra["pk_gm"],
       k=np.geomspace(1e-3, 30.0, 5000),
       hankel=hankel_config,
   )

   pairs, cov_gm = covariance.gm_block_diagonal()
   corr = covariance.correlation_matrix(cov_gm)

   fig, ax = plt.subplots()

   image = ax.imshow(
       corr,
       cmap=cmap,
       vmin=-1.0,
       vmax=1.0,
       origin="lower",
   )

   ax.set_xlabel("Data-vector index")
   ax.set_ylabel("Data-vector index")
   fig.colorbar(image, ax=ax, label="Correlation")

   plt.show()

The example uses the default DESI LRG lens and LSST Year 1 source
populations.
Redshift overlap is permitted to illustrate multiple covariance
blocks, while requiring the mean source redshift to exceed
the mean lens redshift.

The numerical Hankel configuration is restricted to the radial
range required by this example.
Numerical convergence should be checked for the intended analysis.

The default backend is ``matrix_zeros``. To use direct matrix
integration, pass ``hankel={"backend": "matrix_direct"}``. To
use Levin integration, pass ``hankel={"backend": "levin"}``.

Tomographic covariance
----------------------

The covariance uses the selected lens-source pairs returned by
``Tomography.prepare_bins()``.

.. code-block:: python

   print(pairs)
   print(cov_gm.shape)

For :math:`N_{\rm pair}` selected lens-source pairs and
:math:`N_R` radial bins, the covariance has shape

.. math::

   (N_{\rm pair}N_R,\;N_{\rm pair}N_R).

Each tomographic pair contributes one radial covariance block.
The ordering follows the returned list of lens-source pairs,
with radial bins ordered within each pair.

The block-diagonal approximation retains correlations between
radial bins but neglects correlations between different
tomographic pairs.

A subset of the selected pairs can be requested without
modifying the tomography inputs.

.. code-block:: python

   selected_pairs, selected_cov = covariance.gm_block_diagonal(
       bin_pairs=pairs[:1],
   )

Covariance components
---------------------

Individual covariance components can be evaluated for a selected
lens-source pair.

.. code-block:: python

   lens_bin, source_bin = pairs[0]

   blocks = covariance.covariance_for_pair(
       lens_bin,
       source_bin,
   )

   cov_gm_gm = blocks["cov_gm_gm"]
   cov_gg_gg = blocks["cov_gg_gg"]
   cov_gm_gg = blocks["cov_gm_gg"]
   cov_joint = blocks["cov_joint"]

The available covariance blocks are:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Output
     - Description
   * - ``cov_gm_gm``
     - Galaxy-galaxy lensing auto-covariance.
   * - ``cov_gg_gg``
     - Projected galaxy-clustering auto-covariance.
   * - ``cov_gm_gg``
     - Cross-covariance between lensing and clustering.
   * - ``cov_joint``
     - Joint lensing and clustering covariance.

The projected clustering contribution is expressed in
:math:`\Delta\Sigma`-like units rather than as the conventional
projected correlation function :math:`w_p`.

Within each joint covariance block, the galaxy-matter contribution
precedes the galaxy-galaxy contribution.

Block-diagonal matrices can also be constructed for the clustering,
cross-covariance, and joint contributions.

.. code-block:: python

   pairs_gg, cov_gg = covariance.gg_block_diagonal()
   pairs_cross, cov_cross = covariance.cross_block_diagonal()
   pairs_joint, cov_joint = covariance.joint_block_diagonal()

The standard DSF forecast uses the galaxy-galaxy lensing covariance
because its data vector contains :math:`\Delta\Sigma` predictions.

Statistical uncertainties
-------------------------

The diagonal uncertainties and correlation matrix are obtained
directly from the covariance.

.. code-block:: python

   errors = covariance.diagonal_error(cov_gm)
   corr = covariance.correlation_matrix(cov_gm)

The diagonal uncertainties are defined as

.. math::

   \sigma_i = \sqrt{C_{ii}},

and the correlation coefficients as

.. math::

   \mathcal{R}_{ij}
   =
   \frac{C_{ij}}{\sqrt{C_{ii}C_{jj}}}.

For the galaxy-galaxy lensing covariance, the uncertainties have
units of :math:`hM_\odot/\mathrm{pc}^2`, and the covariance
has the corresponding squared units.

Pair-weighted shape noise
-------------------------

By default, DSF evaluates the projected shape-noise contribution
using an effective lens distance and critical surface density.

The optional pair-weighted normalization accounts for the
redshift-dependent angular area of projected radial bins and
the second moment of the estimated inverse critical surface density.

.. plot::
   :include-source:
   :context: close-figs

   from dsf import palette

   weighted_covariance = Covariance(
       cosmo=cosmo,
       tomography=inputs,
       rp_bin_edges=rp_bin_edges,
       area_deg2=5000.0,
       sigma_e=0.26,
       pk_gg=spectra["pk_gg"],
       pk_gm=spectra["pk_gm"],
       k=covariance.k,
       hankel=hankel_config,
       pair_weighted_noise=True,
   )

   lens_bin, source_bin = pairs[0]

   standard = covariance.gm_covariance_for_pair(
       lens_bin,
       source_bin,
   )

   weighted = weighted_covariance.gm_covariance_for_pair(
       lens_bin,
       source_bin,
   )

   standard_errors = covariance.diagonal_error(
       standard["cov_gm_gm"],
   )

   weighted_errors = weighted_covariance.diagonal_error(
       weighted["cov_gm_gm"],
   )

   fig, ax = plt.subplots()

   ax.plot(
       standard["r"],
       standard_errors,
       color=palette[0],
       label="Standard",
   )

   ax.plot(
       weighted["r"],
       weighted_errors,
       color=palette[1],
       linestyle="--",
       label="Pair-weighted",
   )

   ax.set_xscale("log")
   ax.set_xlabel(r"$R\;[\mathrm{Mpc}/h]$")
   ax.set_ylabel(
       r"$\sigma_{\Delta\Sigma}\;[hM_\odot/\mathrm{pc}^2]$"
   )
   ax.legend()

   plt.show()

The correction replaces only the independent-pair contribution
formed by galaxy shot noise and source shape noise.
The remaining Gaussian covariance terms retain their original
normalization.

Photometric-redshift uncertainties are included in the
pair-weighted normalization when the source tomography provides
the corresponding calibration model.

Setting ``assume_perfect_redshifts=True`` uses true source
redshifts for the pair-weighted calculation while preserving
the selected source populations.

Alternative power spectra
-------------------------

The galaxy-matter and galaxy-galaxy power spectra can be supplied
as native CCL ``Pk2D`` objects through ``pk_gm`` and ``pk_gg``.
Both spectra must be supplied together.

If neither spectrum is supplied, DSF constructs them from the
nonlinear matter power spectrum using linear galaxy bias.

.. code-block:: python

   linear_covariance = Covariance(
       cosmo=cosmo,
       tomography=inputs,
       rp_bin_edges=rp_bin_edges,
       area_deg2=5000.0,
       sigma_e=0.26,
       galaxy_bias=1.5,
       k=covariance.k,
       hankel=hankel_config,
   )

Galaxy bias can be supplied as a shared scalar or separately
for each lens bin.

If omitted, DSF uses its default growth-dependent linear
galaxy-bias prescription.

Survey properties and numerical configuration
---------------------------------------------

The main covariance inputs are:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Parameter
     - Description
   * - ``area_deg2``
     - Survey overlap area in square degrees.
   * - ``sigma_e``
     - Per-component source ellipticity dispersion.
   * - ``rp_bin_edges``
     - Comoving projected-radius bin edges in
       :math:`\mathrm{Mpc}/h`.
   * - ``h_ref``
     - Reference little-h, defaulting to the value of
       the supplied cosmology.
   * - ``k``
     - Covariance wavenumber grid in
       :math:`h/\mathrm{Mpc}`.
   * - ``projection``
     - Optional line-of-sight projection settings.
   * - ``hankel``
     - Optional Hankel configuration or existing transform.
   * - ``pair_weighted_noise``
     - Enable the independent-pair shape-noise correction.

Lens number densities and effective source number densities
are obtained from the tomography inputs.

Nominal lens redshift bin edges are required to calculate
the comoving survey volumes.

The ellipticity dispersion can be supplied as a shared scalar
or separately for each source bin.

Radial averaging and noise integration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, DSF evaluates the covariance directly in the
requested radial annuli using analytical Bessel kernels
for orders zero and two.

Constant pure-noise contributions are integrated exactly
over the full, untapered Fourier domain.
The remaining scale-dependent contributions are evaluated
numerically over the configured wavenumber range.

These defaults reduce sensitivity to Fourier boundaries
and avoid constructing an intermediate covariance matrix
on the internal Hankel radial grid.

To retain analytical radial averaging but integrate all
noise contributions numerically, use

.. code-block:: python

   finite_noise_config = {
       **hankel_config,
       "analytical_noise": False,
   }

To recover numerical radial-grid averaging and
finite-wavenumber noise integration, use

.. code-block:: python

   numerical_hankel_config = {
       **hankel_config,
       "analytical_binning": False,
       "analytical_noise": False,
       "radial_weight_method": "voronoi",
   }

These configurations can be supplied through the
``hankel`` argument of ``Covariance``.

The available covariance-specific Hankel settings are:

.. list-table::
   :header-rows: 1
   :widths: 30 15 55

   * - Setting
     - Default
     - Description
   * - ``analytical_binning``
     - ``True``
     - Direct analytical annular averaging for supported
       Bessel orders and matrix backends.
   * - ``analytical_noise``
     - ``True``
     - Exact integration of constant pure-noise terms
       for supported untapered annular projections.
   * - ``radial_weight_method``
     - ``"voronoi"``
     - Weighting method used for numerical radial-grid
       averaging.
   * - ``taper``
     - ``False``
     - Apply Fourier-space tapering to the input spectra.

Explicitly selecting a radial weighting method does not
disable analytical binning.
Set ``analytical_binning=False`` to use numerical
radial-grid averaging.

Analytical pure-noise integration is not applied to
explicitly tapered noise projections.

Numerical convergence should still be checked for the
scale-dependent covariance contributions.

For numerical transform settings, see :doc:`hankel`.
For the analytical noise derivation, see
:doc:`../theory/covariance`.

Assumptions and limitations
---------------------------

The covariance uses a Gaussian approximation with lens-averaged
power spectra and effective line-of-sight projection factors.

The current implementation does not include:

- Cross-covariances between different tomographic bin pairs.
- Connected non-Gaussian covariance.
- Super-sample covariance.
- Detailed survey footprint geometry.
- Full intrinsic-alignment and lens-magnification covariance.
- A complete pair-weighted treatment of all Gaussian terms.

See :doc:`../theory/covariance` for the theoretical formulation.
