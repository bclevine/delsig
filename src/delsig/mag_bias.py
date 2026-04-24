from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
import pyccl as ccl
import astropy.units as u
from scipy.integrate import trapezoid
from scipy.special import jv

# INTEGRATION HYPERPARAMETERS:
_integration_params = {
    "n_ell": 30000,  # Number of ell points for ell integration
    "ell_min": 1e-4,  # Minimum ell value
    "ell_max": 1e6,  # Maximum ell value
    "z_stepsize": 0.02,  # Step size for z integration
    "z_min": 1e-5,  # Minimum z value
    "delta_z_source": 1,  # Offset to use between the lens and source redshifts
}


def get_integration_params() -> dict[str, float]:
    """Convenience function to get the integration hyperparameters.

    Returns:
        Dictionary containing the current values of the integration hyperparameters.
    """
    return _integration_params.copy()


def set_integration_params(**kwargs) -> None:
    """Set the magnification bias integration hyperparameters.

    Args:
        n_ell (int, optional): Number of ell points for ell integration.
        ell_min (float, optional): Minimum ell value.
        ell_max (float, optional): Maximum ell value.
        z_stepsize (float, optional): Step size for z integration.
        z_min (float, optional): Minimum z value.
        delta_z_source (float, optional): Offset between z_l and z_s.

    Returns:
        None (modifies hyperparameter dictionary in place)
    """
    for k, v in kwargs.items():
        if k not in _integration_params:
            raise KeyError(f"Unknown parameter: {k}")
        _integration_params[k] = v
    if _integration_params["ell_min"] < 0:
        raise ValueError("ell_min cannot be negative.")
    if _integration_params["ell_max"] <= _integration_params["ell_min"]:
        raise ValueError("ell_max must be greater than ell_min.")
    if _integration_params["n_ell"] <= 0:
        raise ValueError("n_ell must be positive.")
    if _integration_params["z_stepsize"] <= 0:
        raise ValueError("z_stepsize must be positive.")
    if _integration_params["z_min"] <= 0:
        raise ValueError("z_min must be positive.")
    if _integration_params["delta_z_source"] <= 0:
        raise ValueError("delta_z_source must be positive.")
    return None


c = (ccl.physical_constants["CLIGHT"] * u.m / u.s).to(u.Mpc / u.s)


def _inner_integrand(
    z: NDArray[np.float64],
    ell: NDArray[np.float64],
    cosmo: ccl.Cosmology,
    z_l: float,
    z_s: float,
) -> NDArray[np.float64]:
    """Function for the inner integrand between 0 and z_l.

    Args:
        z (NDArray[np.float64]): Redshifts to integrate over.
        ell (NDArray[np.float64]): Ell values for the outer integration.
        cosmo (ccl.Cosmology): Cosmology object.
        z_l (float): Lens redshift.
        z_s (float): Source redshift.

    Returns:
        NDArray[np.float64]: 2D array of integrand values for each z and ell.
    """
    # Main axis of integration is z
    # Secondary axis is ell
    a = 1 / (1 + z)
    a_l = np.broadcast_to(1 / (1 + z_l), np.shape(a))
    a_s = np.broadcast_to(1 / (1 + z_s), np.shape(a))

    A = ((1 + z) ** 2) / cosmo.h_over_h0(a)
    B = cosmo.angular_diameter_distance(a, a_l) * cosmo.angular_diameter_distance(
        a_l, a_s
    )
    C = cosmo.angular_diameter_distance(a_l) * cosmo.angular_diameter_distance(a_s)
    P_m = [
        cosmo.nonlin_matter_power(
            a_use * (ell + 0.5) / cosmo.angular_diameter_distance(a_use), a_use
        )
        for a_use in a
    ]

    pref = (A * B / C).repeat(len(ell), axis=0).reshape(np.shape(P_m))
    return pref * P_m


def _outer_integrand(
    ell: NDArray[np.float64],
    theta: NDArray[np.float64],
    cosmo: ccl.Cosmology,
    z_l: float,
    z_s: float,
) -> NDArray[np.float64]:
    """Function for the outer integrand over ell.

    Args:
        ell (NDArray[np.float64]): Ell values to integrate over.
        theta (NDArray[np.float64]): Target theta (radians).
        cosmo (ccl.Cosmology): Cosmology object.
        z_l (float): Lens redshift.
        z_s (float): Source redshift.

    Returns:
        NDArray[np.float64]: 2D array of integrand values for each ell and theta.
    """
    # Main axis of integration is ell
    A = jv(2, ell.reshape((-1, 1)) * theta) * ell.reshape((-1, 1))
    z_arr = np.arange(
        _integration_params["z_min"], z_l, step=_integration_params["z_stepsize"]
    )
    B = trapezoid(_inner_integrand(z_arr, ell, cosmo, z_l, z_s), z_arr, axis=0)
    return A * B.repeat(len(theta)).reshape(np.shape(A))


def _gamma_t_LSS(
    cosmo: ccl.Cosmology,
    theta: NDArray[np.float64],
    z_l: float,
    z_s: float,
) -> NDArray[np.float64]:
    """Compute the value of gamma_t_LSS(theta).

    Args:
        cosmo (ccl.Cosmology): Cosmology object.
        theta (NDArray[np.float64]): Target theta (radians).
        z_l (float): Lens redshift.
        z_s (float): Source redshift.

    Returns:
        NDArray[np.float64]: Values of gamma_t_LSS at each theta.
    """
    H0 = cosmo["h"] * 100 * u.km / u.s / u.Mpc
    prefactor_a = ((H0**3) / (c**3)).to(1 / u.Mpc**3).value

    ell_arr = np.geomspace(
        _integration_params["ell_min"],
        _integration_params["ell_max"],
        _integration_params["n_ell"],
    )
    integ = trapezoid(
        _outer_integrand(ell_arr, theta, cosmo, z_l, z_s), ell_arr, axis=0
    )
    pref = 9 * prefactor_a * (cosmo["Omega_m"] ** 2) / 8 / np.pi
    return pref * integ


def delta_sigma_lens_mag(
    r: NDArray[np.float64], a: float, cosmo: ccl.Cosmology, alpha: float
) -> NDArray[np.float64]:
    """Compute comoving correction to Delta Sigma due to lensing magnification.
    See, e.g., Eq. 11 and 13 in Heydenreich+25.
    Usage: Delta Sigma = Measurement - Lens Mag

    Args:
        r (NDArray[np.float64]): Radii at which to calculate Delta Sigma, in comoving Mpc.
        a (float): Scale factor of the lens.
        cosmo (ccl.Cosmology): Cosmology object.
        alpha (float): Magnification bias parameter.

    Returns:
        NDArray[np.float64]: Comoving correction to Delta Sigma due to lensing magnification, in comoving Msun/pc^2.
    """
    z_l = (1 / a) - 1
    z_s = z_l + _integration_params["delta_z_source"]
    a_s = 1 / (1 + z_s)
    gammat = _gamma_t_LSS(cosmo, r / (cosmo.angular_diameter_distance(a) * a), z_l, z_s)
    return (
        2
        * (a**2)
        * cosmo.sigma_critical(a_lens=a, a_source=a_s)
        * (alpha - 1)
        * gammat
        / 1e12
    )
