.. |dsflogo| image:: ../_static/dsf_logo.svg
   :alt: DSF logo
   :height: 40px
   :class: inline-dsf-logo

|dsflogo| Hankel transforms
===========================

Hankel transforms relate Fourier-space spectra to real-space
statistics under radial symmetry.

DSF uses Hankel transforms to calculate projected correlation
functions, spherical correlation functions, and projected
covariance matrices.

Projected Hankel transforms
---------------------------

The projected radial statistic of Bessel order :math:`n` is

.. math::

   \xi_n(R)
   =
   \int_0^\infty
   \frac{k\,\mathrm{d}k}{2\pi}
   P(k)J_n(kR),

where :math:`P(k)` is the Fourier-space spectrum and
:math:`J_n` is the Bessel function of the first kind.

The Bessel order depends on the observable.
For example, :math:`J_0` appears in isotropic projected
correlations, while :math:`J_2` arises in tangential shear
and excess surface density.

For angular statistics, the corresponding transformation is

.. math::

   \xi_n(\theta)
   =
   \int_0^\infty
   \frac{\ell\,\mathrm{d}\ell}{2\pi}
   C_\ell J_n(\ell\theta),

where :math:`\theta` is expressed in radians.

Spherical Hankel transforms
---------------------------

The spherical radial statistic is

.. math::

   \xi_n(r)
   =
   \int_0^\infty
   \frac{k^2\,\mathrm{d}k}{2\pi^2}
   P(k)j_n(kr),

where :math:`j_n` is the spherical Bessel function of
order :math:`n`.

The isotropic three-dimensional correlation function
corresponds to :math:`n=0`.

Covariance transformations
--------------------------

The projected covariance transformation used by DSF
takes the product of two Fourier-space spectra,

.. math::

   K_n(R,R')
   =
   \int_0^\infty
   \frac{k\,\mathrm{d}k}{2\pi}
   P_1(k)P_2(k)
   J_n(kR)J_n(kR').

This is a single wavenumber integral with two radial
coordinates and a common Bessel order.

The matrix backends evaluate this transformation as

.. math::

   \mathbf{K}
   =
   \mathbf{J}
   \operatorname{diag}(\mathbf{w}\odot\mathbf{P}_1
   \odot\mathbf{P}_2)
   \mathbf{J}^{\mathsf{T}},

where

.. math::

   J_{ai}=J_n(k_iR_a),

and :math:`\mathbf{w}` contains the numerical quadrature
weights.

The symbol :math:`\odot` denotes element-wise multiplication.

Survey-volume normalization, density factors, projection
windows, and noise contributions are supplied by the
physical covariance calculation described in
:doc:`covariance`.

Numerical backends
------------------

DSF provides four numerical backends through the
:class:`~dsf.hankel.transform.HankelTransform` interface.

.. list-table::
   :header-rows: 1
   :widths: 30 23 23 24

   * - Backend
     - Projected correlation
     - Spherical correlation
     - Projected covariance
   * - ``fftlog``
     - Yes
     - Yes
     - No
   * - ``levin``
     - Yes
     - Yes
     - Yes
   * - ``matrix_zeros``
     - Yes
     - No
     - Yes
   * - ``matrix_direct``
     - Yes
     - No
     - Yes

FFTLog
~~~~~~

The ``fftlog`` backend uses logarithmic sampling and
FFT-based transformations.

It is the default backend of ``HankelTransform`` and
is suitable for one-dimensional projected and spherical
correlation calculations.

Levin
~~~~~~

The ``levin`` backend uses the Levin method, which is a
special adaptive technique based on FFTLog. We use the
implementation from the ``pylevin`` package
:cite:p:`Reischke2025`.

This backend is suitable for one-dimensional projected and spherical
correlation calculations, and because it precomputes and caches some
elements of the transformation, it can be particularly useful for
repeated transforms using the same geometry (e.g., when Monte Carlo
sampling). The ``levin`` backend is also compatible with the projected
matrix transformation, which is used for covariance calculations.

Matrix transform using Bessel zeros
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``matrix_zeros`` backend constructs quadrature grids
from the positive zeros :math:`x_{n,i}` of :math:`J_n`.

For :math:`N` zeros and an upper wavenumber limit
:math:`k_{\max}`, the grids are

.. math::

   k_i
   =
   k_{\max}\frac{x_{n,i}}{x_{n,N}},

.. math::

   R_i
   =
   \frac{x_{n,i}}{k_{\max}}.

The quadrature weights are

.. math::

   w_i
   =
   \frac{k_{\max}^2}
        {\pi x_{n,N}^2 J_{n+1}^2(x_{n,i})}.

The backend adjusts the number of zeros and the upper
wavenumber limit to cover the requested radial and
wavenumber ranges.

The radial grid can subsequently be restricted and pruned.

Matrix transform using direct quadrature
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``matrix_direct`` backend constructs logarithmically
spaced wavenumber and radial grids.

Using

.. math::

   k\,\mathrm{d}k
   =
   k^2\,\mathrm{d}\ln k,

the quadrature weights are

.. math::

   w_i
   =
   \frac{k_i^2\Delta\ln k_i}{2\pi},

with trapezoidal endpoint weights.

The accuracy depends on the wavenumber range, radial
range, and sampling resolution.

Radial-bin averaging
--------------------

For a projected radial statistic, the annular average
over radial bin :math:`a` is

.. math::

   \overline{\xi}_a
   =
   \frac{
       \int_{R_a^-}^{R_a^+}
       \mathrm{d}R\,R\,\xi(R)
   }{
       \int_{R_a^-}^{R_a^+}
       \mathrm{d}R\,R
   }.

Analytical annular kernels
~~~~~~~~~~~~~~~~~~~~~~~~~~

For a radial bin bounded by :math:`R_a^-` and
:math:`R_a^+`, define the area-weighted Bessel kernel

.. math::

   \overline{J}_{n,a}(k)
   =
   \frac{2}{(R_a^+)^2-(R_a^-)^2}
   \int_{R_a^-}^{R_a^+}
   \mathrm{d}R\,R J_n(kR).

Introduce the dimensionless variables

.. math::

   x_a=kR_a^-,
   \qquad
   y_a=kR_a^+.

For Bessel order zero, the identity

.. math::

   \frac{\mathrm{d}}{\mathrm{d}x}
   \left[xJ_1(x)\right]
   =
   xJ_0(x)

gives the analytical annular kernel

.. math::

   \overline{J}_{0,a}(k)
   =
   \frac{
       2\left[y_aJ_1(y_a)-x_aJ_1(x_a)\right]
   }{
       y_a^2-x_a^2
   }.

For Bessel order two, the recurrence relation

.. math::

   J_2(x)
   =
   \frac{2J_1(x)}{x}-J_0(x)

gives

.. math::

   \int \mathrm{d}x\,xJ_2(x)
   =
   -2J_0(x)-xJ_1(x).

Defining

.. math::

   F_2(x)=-2J_0(x)-xJ_1(x),

the corresponding annular kernel is

.. math::

   \overline{J}_{2,a}(k)
   =
   \frac{
       2\left[F_2(y_a)-F_2(x_a)\right]
   }{
       y_a^2-x_a^2
   }.

Small-argument stabilization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Direct evaluation of these expressions can suffer from
numerical cancellation at small arguments.

DSF uses Taylor expansions in this regime.
The leading terms for order zero are

.. math::

   \overline{J}_{0,a}(k)
   =
   1
   -\frac{x_a^2+y_a^2}{8}
   +\frac{x_a^4+x_a^2y_a^2+y_a^4}{192}
   +\mathcal{O}(y_a^6).

For order two,

.. math::

   \overline{J}_{2,a}(k)
   =
   \frac{x_a^2+y_a^2}{16}
   -\frac{x_a^4+x_a^2y_a^2+y_a^4}{288}
   +\mathcal{O}(y_a^6).

The numerical implementation retains additional
higher-order terms.

The kernels satisfy the limiting relations

.. math::

   \overline{J}_{0,a}(0)=1,
   \qquad
   \overline{J}_{2,a}(0)=0.

Direct annular covariance projection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The matrix covariance transformation can be evaluated
directly in the requested radial bins,

.. math::

   \overline{\mathbf{K}}
   =
   \overline{\mathbf{J}}
   \operatorname{diag}
   \left(
       \mathbf{w}\odot\mathbf{P}_1\odot\mathbf{P}_2
   \right)
   \overline{\mathbf{J}}^{\mathsf{T}},

where

.. math::

   \overline{J}_{ai}
   =
   \overline{J}_{n,a}(k_i).

Both matrix backends support this transformation for
Bessel orders zero and two.

The Levin backend uses the same analytical annular kernels. It expands
each kernel into edge terms proportional to :math:`J_1(kr)/k` for order
zero, and :math:`J_1(kr)/k` and :math:`J_0(kr)/k^2` for order two.
Products of these terms are integrated with the double-Bessel Levin solver
and combined into the binned covariance. At low wavenumbers the full
annular kernel is integrated numerically over Fourier space, avoiding
cancellation between individually divergent edge integrals.

The radial integration is analytical, while the
Fourier integration uses the numerical quadrature
weights of the selected backend.

This approach avoids constructing an intermediate
covariance matrix on the internal radial grid.

For :math:`N_R` internal radial samples,
:math:`N_b` requested radial bins, and
:math:`N_k` Fourier samples, the Bessel kernel
storage is reduced from

.. math::

   \mathcal{O}(N_RN_k)

to

.. math::

   \mathcal{O}(N_bN_k).

The pointwise Bessel matrices are constructed lazily
when required by a pointwise transformation.

For repeated annular covariance projections, each
matrix backend caches the most recently requested
annular kernel for each Bessel order.

The exact integration of constant pure-noise
contributions is performed separately by the
physical covariance calculation described in
:doc:`covariance`.

Numerical radial-grid averaging
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The matrix backends also support numerical averaging of radial
vectors, matrices, and higher-dimensional tensors.

For a covariance matrix, averaging is applied independently
along both radial axes,

.. math::

   \overline{\mathbf{C}}
   =
   \mathbf{B}\mathbf{C}\mathbf{B}^{\mathsf{T}},

where :math:`\mathbf{B}` is the normalized radial-bin
averaging operator.

Three radial weighting methods are available:

* ``voronoi``: integrates the annular measure over
  midpoint cells clipped to the radial-bin boundaries.
* ``gradient``: estimates radial sample spacing using
  numerical gradients.
* ``polynomial``: estimates radial sample spacing using
  local polynomial regression through DerivKit.

Within numerical radial-grid averaging, the default
Voronoi method assigns a piecewise-constant value to
each radial cell.

For the intersection of radial cell :math:`i` with
annulus :math:`a`, the weight is

.. math::

   W_{ai}
   =
   \frac{1}{2}
   \left(U_{ai}^2-L_{ai}^2\right),

where :math:`L_{ai}` and :math:`U_{ai}` are the clipped
lower and upper cell boundaries.

Non-overlapping cells receive zero weight.

The normalized averaging operator is

.. math::

   B_{ai}
   =
   \frac{W_{ai}}{\sum_j W_{aj}}.

Unlike the gradient and polynomial methods, Voronoi
weighting allows a radial cell crossing a bin boundary
to contribute to both neighboring bins.

Spectrum tapering
-----------------

Finite wavenumber limits can introduce numerical ringing
in oscillatory Hankel integrals.

Spectrum tapering is disabled by default throughout DSF.
When explicitly enabled, cosine tapering is applied to the input spectra,

.. math::

   P_{\rm tapered}(k)=T(k)P(k),

where :math:`T(k)` smoothly suppresses power near the
specified low- and high-wavenumber boundaries.

By default, the taper windows are inferred from the input
wavenumber grid and extend by at most a factor of two from
each boundary.
Explicit wavenumber limits can be supplied through
``taper_kwargs`` when ``taper=True``.

For covariance projections, tapering is applied to each
input spectrum before their product is formed.

Consequently, applying the same taper to both spectra
introduces a factor of :math:`T^2(k)` into the covariance
integrand.

Tapering changes the numerical integral and should be
chosen consistently with the trusted spectral range.
It is not a physical modification of the power spectrum.

Units and numerical accuracy
----------------------------

The Hankel transformations require consistent reciprocal
units for their Fourier-space and radial coordinates.

For example, wavenumbers in :math:`h/\mathrm{Mpc}`
produce radial coordinates in :math:`\mathrm{Mpc}/h`.

The transformation itself does not perform cosmological
unit conversions.

Interpolated transformations evaluate the statistic on
the internal Hankel grid before interpolating it to the
requested radial coordinates.

The numerical accuracy depends on the spectral range,
sampling resolution, interpolation, Bessel order, and
tapering settings.

For practical examples and backend selection, see
:doc:`../examples/hankel`.
