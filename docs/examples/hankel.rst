.. |dsflogo| image:: ../_static/dsf_logo.svg
   :alt: DSF logo
   :height: 40px
   :class: inline-dsf-logo

|dsflogo| Hankel transforms
===========================

A Hankel transform converts a Fourier-space power spectrum into a
real-space correlation statistic.

DSF provides four numerical backends through the ``HankelTransform``
class: ``fftlog``, ``matrix_zeros``, ``matrix_direct``, and ``levin``.

The examples below demonstrate projected and spherical correlation
functions, interpolation onto user-defined radial grids, projected
covariance in radial bins, and backend selection. Mathematical conventions and derivations are covered
separately in :doc:`../theory/hankel`.


Available backends
------------------

The ``backend`` argument selects the numerical implementation:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Backend
     - Supported operations
     - Practical considerations
   * - ``fftlog``
     - Projected and spherical correlation functions
     - Efficient for one-dimensional transformations.
   * - ``matrix_zeros``
     - Projected correlation functions and covariance matrices
     - Uses a Bessel-zero-based integration grid.
       Requires suitable Bessel-zero and radial sampling.
   * - ``matrix_direct``
     - Projected correlation functions and covariance matrices
     - Uses a direct matrix operator.
       Requires suitable wavenumber and radial sampling.
   * - ``levin``
     - Projected correlation functions and projected covariance matrices
     - Uses Levin integration implemented through the pylevin package.
       Particularly useful for repeated evaluations.

All three backends are accessed through the same public class:

.. code-block:: python

   from dsf import HankelTransform

   hankel = HankelTransform()

FFTLog is the default backend, so ``HankelTransform()`` is equivalent to
``HankelTransform(backend="fftlog")``.


Projected correlation functions
-------------------------------

Projected Hankel transforms are commonly used to convert angular or
transverse Fourier-space spectra into real-space correlation functions.

The Bessel order determines the type of projected statistic. For example,
order zero is used for isotropic projected correlations, while order two
appears in tangential-shear calculations.

Here we use a smooth Gaussian spectrum in arbitrary units, with a
dimensionless input grid, to illustrate the effect of changing the
Bessel order.

.. plot::
   :include-source:
   :context: close-figs

   import matplotlib.pyplot as plt
   import numpy as np

   from dsf import HankelTransform, palette, style

   k = np.geomspace(1.0e-3, 1.0e2, 512)
   spectrum = np.exp(-k**2)

   hankel = HankelTransform()

   r0, xi0 = hankel.projected_correlation(
       radial_input=k,
       spectrum=spectrum,
       order=0,
   )

   r2, xi2 = hankel.projected_correlation(
       radial_input=k,
       spectrum=spectrum,
       order=2,
   )

   style.apply()

   fig, ax = plt.subplots()

   ax.plot(
       r0,
       xi0,
       color=palette[0],
       label="Order 0",
   )

   ax.plot(
       r2,
       xi2,
       color=palette[1],
       label="Order 2",
   )

   ax.set_xscale("log")
   ax.set_xlim(0.1, 10.0)
   ax.set_xlabel(r"$R$")
   ax.set_ylabel(r"Projected correlation")
   ax.legend()

   fig.tight_layout()
   plt.show()

Both curves are obtained from the same input spectrum. The difference
arises from the Bessel order used in the transformation.

The returned radial grid is determined internally by the selected
backend and has inverse units relative to the input Fourier-space grid.


Interpolating onto a requested radial grid
------------------------------------------

In applications such as galaxy-galaxy lensing, predictions are often
required at specific projected radii rather than on the internal
transform grid.

DSF provides ``projected_correlation_interpolated`` for this purpose.

.. plot::
   :include-source:
   :context: close-figs

   import matplotlib.pyplot as plt
   import numpy as np

   from dsf import HankelTransform, palette, style

   k = np.geomspace(1.0e-3, 1.0e2, 512)
   spectrum = np.exp(-k**2)

   r_requested = np.geomspace(0.2, 10.0, 24)

   hankel = HankelTransform()

   r_full, xi_full = hankel.projected_correlation(
       radial_input=k,
       spectrum=spectrum,
       order=0,
   )

   r, xi = hankel.projected_correlation_interpolated(
       theta=r_requested,
       radial_input=k,
       spectrum=spectrum,
       order=0,
   )

   style.apply()

   fig, ax = plt.subplots()

   ax.plot(
       r_full,
       xi_full,
       color=palette[0],
       label="Internal transform grid",
   )

   ax.plot(
       r,
       xi,
       "o",
       color=palette[1],
       label="Requested radial grid",
   )

   ax.set_xscale("log")
   ax.set_xlim(0.1, 12.0)
   ax.set_xlabel(r"$R$")
   ax.set_ylabel(r"Projected correlation")
   ax.legend()

   fig.tight_layout()
   plt.show()

The interpolated method returns the requested radial coordinates together
with the corresponding correlation values. This is convenient when
constructing data vectors on a fixed radial grid.

The default interpolation uses linear spacing. Logarithmic interpolation
is also available through ``grid_spacing="log"`` when the interpolated
values are strictly positive.


Spherical correlation functions
-------------------------------

DSF also supports spherical Hankel transforms, which convert
three-dimensional power spectra into real-space correlation functions.

The spherical interface is available through
``spherical_correlation`` and ``spherical_correlation_interpolated``.

The following example uses a Gaussian spectrum in arbitrary units.

.. plot::
   :include-source:
   :context: close-figs

   import matplotlib.pyplot as plt
   import numpy as np

   from dsf import HankelTransform, palette, style

   k = np.geomspace(1.0e-3, 1.0e2, 512)
   pk = np.exp(-k**2)

   hankel = HankelTransform()

   r, xi = hankel.spherical_correlation(
       k_pk=k,
       pk=pk,
       order=0,
   )

   style.apply()

   fig, ax = plt.subplots()

   ax.plot(
       r,
       xi,
       color=palette[0],
   )

   ax.set_xscale("log")
   ax.set_xlim(0.1, 10.0)
   ax.set_xlabel(r"$r$")
   ax.set_ylabel(r"$\xi(r)$")

   fig.tight_layout()
   plt.show()

Unlike the projected transform, the spherical transform uses spherical
Bessel functions and the three-dimensional Fourier-space integration
measure.

For a power spectrum in units of :math:`\mathrm{Mpc}^3` and wavenumbers
in :math:`\mathrm{Mpc}^{-1}`, the resulting correlation function is
dimensionless.


Projected covariance in radial bins
-----------------------------------

The ``matrix_zeros``, ``matrix_direct`` and ``levin`` backends
support covariance projections into finite radial annuli.

For Bessel orders zero and two, supplying radial bin edges
through ``r_bins`` enables analytical annular averaging.

The following example uses a Gaussian spectrum in arbitrary
units and projects its covariance into logarithmically spaced
radial bins.

.. plot::
   :include-source:
   :context: close-figs

   import matplotlib.pyplot as plt
   import numpy as np

   from dsf import HankelTransform, cmap, style

   k = np.geomspace(1.0e-3, 1.0e2, 512)
   spectrum = np.exp(-k**2)

   r_bins = np.geomspace(0.2, 10.0, 21)

   hankel = HankelTransform(
       backend="matrix_direct",
       k_min=1.0e-3,
       k_max=1.0e2,
       r_min=0.1,
       r_max=12.0,
       n_k=2000,
       n_r=200,
       orders=(2,),
   )

   r, covariance = hankel.projected_covariance(
       k_pk=k,
       pk1=spectrum,
       pk2=spectrum,
       order=2,
       r_bins=r_bins,
   )

   style.apply()

   fig, ax = plt.subplots()

   image = ax.pcolormesh(
       r_bins,
       r_bins,
       covariance,
       cmap=cmap,
       shading="flat",
   )

   ax.set_xscale("log")
   ax.set_yscale("log")
   ax.set_xlabel(r"$R$")
   ax.set_ylabel(r"$R'$")

   fig.colorbar(image, ax=ax, label="Projected covariance")

   fig.tight_layout()
   plt.show()

The returned radial coordinates correspond to the bin
centres, and the covariance matrix has one row and column
per radial bin.

The radial integration is analytical, while the Fourier
integration remains numerical.

Omitting ``r_bins`` returns the covariance on the internal
radial grid instead.

Numerical radial-grid averaging remains available through
``bin_radial_matrix``.

Direct annular projection avoids constructing the
intermediate pointwise covariance matrix.
The pointwise Bessel kernels are constructed only when
required, and annular kernels are cached for repeated
projections using the same radial bins.

The low-level Hankel projection integrates spectral products
over the configured finite wavenumber range.
The exact integration of constant pure-noise contributions
is handled separately by ``Covariance``.

See :doc:`../theory/hankel` for the analytical kernel
derivations and :doc:`covariance` for the physical
covariance calculation.


Choosing a backend
------------------

FFTLog is generally the preferred choice for one-dimensional correlation
functions. Levin may provide a speedup for repeated evaluations on the
same Fourier grid (though this will vary depending on the specific
settings being used). Levin, and the matrix backends, additionally support
projected covariance calculations, with different numerical sampling requirements.

When modeling the :doc:`data_vector` and :doc:`covariance`, it is easy to
enable different backends using the API:

.. code-block:: python

   import numpy as np
   from dsf import DataVector, Covariance, Model, Tomography
   from dsf.modelling import make_ccl_cosmology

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
   model = Model(
       k_array=np.geomspace(1e-6, 1e6, 256),
       a_array=np.linspace(0.3, 1.0, 16),
   )
   spectra = model.power_spectra(cosmo)

   calculator = DataVector(model=model, hankel={"backend": "fftlog"})
   covariance = Covariance(
       cosmo=cosmo,
       tomography=inputs,
       rp_bin_edges=np.geomspace(2.0, 20.0, 6),
       area_deg2=5000.0,
       sigma_e=0.26,
       pk_gg=spectra["pk_gg"],
       pk_gm=spectra["pk_gm"],
       k=np.geomspace(1e-3, 30.0, 5000),
       hankel={"backend": "levin"},
   )

For supported backends, covariance-related methods include
``projected_covariance``, ``bin_radial_matrix``,
``correlation_matrix``, and ``diagonal_error``.

See :doc:`covariance` for their use in the DSF covariance pipeline.
