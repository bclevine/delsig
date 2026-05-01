from __future__ import annotations
import pyccl as ccl


def rho_twohalo_linear(
    cosmo: ccl.Cosmology,
) -> ccl.Pk2D:
    """Fourier-space density profile corresponding to the linear matter power spectrum.

    Args:
        cosmo: Cosmology object.

    Returns:
        Fourier-space density values at each radius, in comoving Mpc^3.
    """
    return cosmo.get_linear_power() * cosmo.rho_x(1, "matter", is_comoving=True)


def rho_twohalo_nonlinear(
    cosmo: ccl.Cosmology,
) -> ccl.Pk2D:
    """Fourier-space density profile corresponding to the nonlinear matter power spectrum.

    Args:
        cosmo: Cosmology object.

    Returns:
        Fourier-space density values at each radius, in comoving Mpc^3.
    """
    return cosmo.get_nonlin_power() * cosmo.rho_x(1, "matter", is_comoving=True)
