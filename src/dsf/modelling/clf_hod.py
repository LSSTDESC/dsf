"""Cacciato conditional luminosity function halo occupation profile."""

from __future__ import annotations

import numpy as np
import pyccl as ccl
from lfkit.lf import conditional_number_density
from lfkit.lf.models.cacciato import (
    cacciato_central_clf,
    cacciato_satellite_clf,
)

__all__ = ["HaloProfileCacciato"]


class HaloProfileCacciato(ccl.halos.HaloProfileHOD):
    """Halo occupation profile derived from the Cacciato CLF.

    Central and satellite occupations are obtained by integrating
    their conditional luminosity functions over an absolute
    magnitude interval.

    Satellite occupations are unconditional, with independent
    central selection and Poisson satellite counts.

    Halo masses supplied by CCL are converted from Msun to
    h_ref^-1 Msun before evaluating the CLF.
    """

    __repr_attrs__ = __eq_attrs__ = (
        "mass_def",
        "concentration",
        "precision_fftlog",
        "_is_number_counts",
        "ns_independent",
        "m_bright",
        "m_faint",
        "h_ref",
        "n_m",
        "log_m1",
        "log_l0",
        "gamma1",
        "gamma2",
        "sigma_c",
        "alpha_s",
        "b0",
        "b1",
        "b2",
        "luminosity_fraction",
        "m_reference",
        "fc_0",
        "fc_p",
        "bg_0",
        "bg_p",
        "bmax_0",
        "bmax_p",
        "a_pivot",
    )

    def __init__(
        self,
        *,
        mass_def,
        concentration,
        m_bright: float,
        m_faint: float,
        h_ref: float,
        log_m1: float = 11.24,
        log_l0: float = 9.95,
        gamma1: float = 3.18,
        gamma2: float = 0.245,
        sigma_c: float = 0.157,
        alpha_s: float = -1.18,
        b0: float = -1.17,
        b1: float = 1.53,
        b2: float = -0.217,
        luminosity_fraction: float = 0.562,
        m_reference: float = 0.0,
        bg_0: float = 1.0,
        bmax_0: float = 1.0,
        n_m: int = 512,
    ):
        if not np.isfinite(h_ref) or h_ref <= 0:
            raise ValueError("h_ref must be finite and positive.")

        if not np.isfinite([m_bright, m_faint]).all():
            raise ValueError("Magnitude limits must be finite.")

        if m_bright >= m_faint:
            raise ValueError("m_bright must be smaller than m_faint.")

        self.m_bright = m_bright
        self.m_faint = m_faint
        self.h_ref = h_ref
        self.n_m = n_m

        self.log_m1 = log_m1
        self.log_l0 = log_l0
        self.gamma1 = gamma1
        self.gamma2 = gamma2
        self.sigma_c = sigma_c
        self.alpha_s = alpha_s
        self.b0 = b0
        self.b1 = b1
        self.b2 = b2
        self.luminosity_fraction = luminosity_fraction
        self.m_reference = m_reference

        super().__init__(
            mass_def=mass_def,
            concentration=concentration,
            ns_independent=True,
            bg_0=bg_0,
            bmax_0=bmax_0,
        )

    def _Nc(self, M, a):
        """Return the mean selected central occupation."""
        return conditional_number_density(
            np.asarray(M) * self.h_ref,
            conditional_lf=cacciato_central_clf,
            m_bright=self.m_bright,
            m_faint=self.m_faint,
            n_m=self.n_m,
            conditional_lf_kwargs={
                "log_m1": self.log_m1,
                "log_l0": self.log_l0,
                "gamma1": self.gamma1,
                "gamma2": self.gamma2,
                "sigma_c": self.sigma_c,
                "m_reference": self.m_reference,
            },
        )

    def _Ns(self, M, a):
        """Return the mean selected satellite occupation."""
        return conditional_number_density(
            np.asarray(M) * self.h_ref,
            conditional_lf=cacciato_satellite_clf,
            m_bright=self.m_bright,
            m_faint=self.m_faint,
            n_m=self.n_m,
            conditional_lf_kwargs={
                "log_m1": self.log_m1,
                "log_l0": self.log_l0,
                "gamma1": self.gamma1,
                "gamma2": self.gamma2,
                "alpha_s": self.alpha_s,
                "b0": self.b0,
                "b1": self.b1,
                "b2": self.b2,
                "luminosity_fraction": self.luminosity_fraction,
                "m_reference": self.m_reference,
            },
        )
