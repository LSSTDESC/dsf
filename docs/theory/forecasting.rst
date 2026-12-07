.. |dsflogo| image:: ../_static/dsf_logo.svg
   :alt: DSF logo
   :height: 40px
   :class: inline-dsf-logo

|dsflogo| Forecasting
=====================

DSF provides theoretical model predictions and covariance
matrices for derivative-based parameter forecasts of the
excess surface density, :math:`\Delta\Sigma`.

The statistical inference calculations are performed using
`DerivKit <https://docs.derivkit.org/>`_.

Likelihood
----------

Let :math:`\boldsymbol{\theta}` denote the model parameters,
:math:`\boldsymbol{\mu}(\boldsymbol{\theta})` the stacked
theoretical data vector, and :math:`\mathbf{C}` its covariance.

For a Gaussian likelihood with fixed covariance,

.. math::

   -2\ln\mathcal{L}(\boldsymbol{\theta})
   =
   \left[\mathbf{d}-\boldsymbol{\mu}(\boldsymbol{\theta})\right]^{\mathsf{T}}
   \mathbf{C}^{-1}
   \left[\mathbf{d}-\boldsymbol{\mu}(\boldsymbol{\theta})\right]
   + \mathrm{const}.

For forecasts around a fiducial parameter vector
:math:`\boldsymbol{\theta}_0`, the theoretical data are

.. math::

   \mathbf{d}
   =
   \boldsymbol{\mu}(\boldsymbol{\theta}_0).

No observed data or random noise realization is required.

The covariance is evaluated at the fiducial model and
held fixed throughout the forecast.

Fisher forecasts
----------------

For a parameter-independent covariance, the Fisher
information matrix is

.. math::

   F_{ab}
   =
   \left.
   \frac{\partial\boldsymbol{\mu}^{\mathsf{T}}}
        {\partial\theta_a}
   \mathbf{C}^{-1}
   \frac{\partial\boldsymbol{\mu}}
        {\partial\theta_b}
   \right|_{\boldsymbol{\theta}_0}.

The local Gaussian likelihood approximation is

.. math::

   -2\ln
   \frac{\mathcal{L}(\boldsymbol{\theta})}
        {\mathcal{L}(\boldsymbol{\theta}_0)}
   \simeq
   \delta\theta_a F_{ab}\delta\theta_b,

where

.. math::

   \delta\theta_a=\theta_a-\theta_{0,a}.

For an invertible Fisher matrix, the marginalized
parameter uncertainties are

.. math::

   \sigma(\theta_a)
   =
   \sqrt{(F^{-1})_{aa}}.

DALI forecasts
--------------

DALI (Derivative Approximation for LIkelihoods) extends
the Fisher approximation by retaining higher-order
derivatives of the theoretical data vector.

Define the order-:math:`p` expansion of the model
displacement,

.. math::

   \Delta\boldsymbol{\mu}^{(p)}
   =
   \sum_{m=1}^{p}
   \frac{1}{m!}
   \boldsymbol{\mu}_{,a_1\cdots a_m}
   \delta\theta_{a_1}\cdots\delta\theta_{a_m},

where the derivatives are evaluated at the fiducial
parameter vector and repeated parameter indices are summed.

The corresponding likelihood approximation is

.. math::

   -2\ln
   \frac{\mathcal{L}_{\rm DALI}^{(p)}(\boldsymbol{\theta})}
        {\mathcal{L}_{\rm DALI}^{(p)}(\boldsymbol{\theta}_0)}
   =
   \left(\Delta\boldsymbol{\mu}^{(p)}\right)^{\mathsf{T}}
   \mathbf{C}^{-1}
   \Delta\boldsymbol{\mu}^{(p)}.

At first order, this reduces to the Fisher approximation.

At second order, the model displacement includes

.. math::

   \Delta\boldsymbol{\mu}^{(2)}
   =
   \boldsymbol{\mu}_{,a}\delta\theta_a
   +
   \frac{1}{2}
   \boldsymbol{\mu}_{,ab}
   \delta\theta_a\delta\theta_b.

The resulting log-likelihood contains parameter terms
through fourth order.

Higher-order model derivatives can describe curved
degeneracies and non-Gaussian parameter constraints
that are absent from the Fisher approximation.

Both Fisher and DALI are local approximations.
Their accuracy depends on the model, derivative accuracy,
and parameter region under consideration.

Parameter priors
----------------

Prior information enters through

.. math::

   \mathcal{P}(\boldsymbol{\theta}\mid\mathbf{d})
   \propto
   \mathcal{L}(\boldsymbol{\theta})
   \pi(\boldsymbol{\theta}),

where :math:`\pi` denotes the parameter prior.

For Gaussian priors with covariance
:math:`\mathbf{C}_{\rm prior}`, the posterior Fisher
matrix is

.. math::

   \mathbf{F}_{\rm post}
   =
   \mathbf{F}
   +
   \mathbf{C}_{\rm prior}^{-1}.

For DALI forecasts, prior contributions are included
when evaluating or sampling the approximate posterior.

Reference cosmology
-------------------

The fiducial cosmology defines the reference geometry
and little-h convention used throughout the forecast.

When cosmological parameters vary, DSF recalculates
the physical model and theoretical observable while
preserving the reference definition of the estimator.

The reference geometry and unit conventions are
described in :doc:`conventions` and :doc:`data_vector`.

Forecast implementation
-----------------------

The :class:`~dsf.forecast.Forecast` interface connects
the physical model, tomography, data vector, and
covariance to DerivKit.

DSF supplies:

* The fiducial parameter vector.
* The theoretical data-vector function.
* The fixed fiducial galaxy-matter covariance matrix.

DerivKit performs numerical differentiation, Fisher
and DALI calculations, and posterior sampling.

Given a configured ``Forecast`` instance named
``forecast``, the DerivKit interface is obtained through

.. code-block:: python

   kit = forecast.forecastkit()

   fisher = kit.fisher()
   dali = kit.dali(forecast_order=2)

The forecast order specifies the highest model derivative
retained in the DALI expansion.

Numerical differentiation methods and their settings
are controlled by DerivKit.

The covariance is held fixed, so these forecasts do
not include covariance derivatives.

For practical DSF forecasts, see :doc:`../examples/forecast`.

For the complete statistical formalism, derivative methods,
prior specifications, and posterior sampling, see the
`DerivKit documentation <https://docs.derivkit.org/>`_.
