"""Numerical backend thread configuration.

Apply these settings before importing numerical libraries
to mitigate threading issues involving CCL, CAMB, and OpenMP.
"""

from __future__ import annotations

import os

THREAD_LIMIT_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def limit_numerical_threads(n_threads: int = 1) -> None:
    """Set numerical backend thread limits through environment variables.

    Args:
        n_threads: Thread count for OpenMP, BLAS, and NumExpr.

    Notes:
        Call before importing NumPy, SciPy, CCL, CAMB, or other
        libraries that initialize numerical backends.
    """
    value = str(int(n_threads))

    for name in THREAD_LIMIT_ENV_VARS:
        os.environ[name] = value
