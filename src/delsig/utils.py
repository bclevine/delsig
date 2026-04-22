from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from scipy.fft import ifht
from scipy.interpolate import interp1d


def Pk_to_xi(
    Pk: callable, a: float, k: NDArray[np.float64] = np.geomspace(1e-6, 1e5, 300)
) -> interp1d:
    """Convert power spectrum to correlation function using FFTLog.
    Args:
        Pk (func): Power spectrum function with arguments (k, a).
        a (float): Scale factor.
        k (NDArray[np.float64], optional): Wavenumber array. Defaults to np.geomspace(1e-6, 1e4, 100).
    Returns:
        scipy.interpolate.interp1d: Interpolating function for xi(r).
    """
    r = 1 / k[::-1]
    prefactor = 1 / (2 * np.pi * r) ** (3 / 2)
    A = ifht((k ** (3 / 2)) * Pk(k=k, a=a), dln=np.log(k[1] / k[0]), mu=0.5)
    return interp1d(r, prefactor * A)


def Pk_to_xi_amon(
    Pk: callable, a: float, k: NDArray[np.float64] = np.geomspace(1e-6, 1e5, 300)
) -> interp1d:
    """Convert power spectrum to correlation function using FFTLog.
    Following Eq. 3 from https://arxiv.org/pdf/2202.07440 which uses j2 instead of j0...
    Args:
        Pk (func): Power spectrum function with arguments (k, a).
        a (float): Scale factor.
        k (NDArray[np.float64], optional): Wavenumber array. Defaults to np.geomspace(1e-6, 1e4, 100).
    Returns:
        scipy.interpolate.interp1d: Interpolating function for xi(r).
    """
    r = 1 / k[::-1]
    prefactor = np.pi / (2 * np.pi * r) ** (3 / 2)
    A = ifht((k ** (3 / 2)) * Pk(k=k, a=a), dln=np.log(k[1] / k[0]), mu=0.5)
    return interp1d(r, prefactor * A)


def proper(func):
    """Decorator to convert comoving Delta Sigma outputs to proper outputs.
    Args:
        func (callable): Function that computes comoving Delta Sigma with arguments (r [comoving], a, *args, **kwargs).
    Returns:
        callable: Function that computes proper Delta Sigma with arguments (r [proper], a, *args, **kwargs).
    """

    def wrapper(r: NDArray[np.float64], a: float, *args, **kwargs):
        comoving_result = func(r / a, a, *args, **kwargs)
        return comoving_result / (a**2)

    return wrapper
