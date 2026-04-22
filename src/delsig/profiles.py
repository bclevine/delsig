from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
import pyccl as ccl
from .utils import Pk_to_xi


def rho_twohalo_linear(
    r: NDArray,
    a: float,
    cosmo: ccl.Cosmology,
    k: NDArray = np.logspace(-7, 6, 300),
) -> NDArray:
    return Pk_to_xi(cosmo.get_linear_power(), a, k=k)(r) * cosmo.rho_x(
        a, "matter", is_comoving=True
    )


def rho_twohalo_nonlinear(
    r: NDArray,
    a: float,
    cosmo: ccl.Cosmology,
    k: NDArray = np.logspace(-7, 6, 300),
) -> NDArray:
    return Pk_to_xi(cosmo.get_nonlin_power(), a, k=k)(r) * cosmo.rho_x(
        a, "matter", is_comoving=True
    )
