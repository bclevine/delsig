from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import InterpolatedUnivariateSpline
from scipy.integrate import cumulative_trapezoid


class Delta_Sigma_Calculator:
    def __init__(
        self,
        rho_func: callable,
        r_arr: NDArray[np.float64] = np.geomspace(1e-5, 1e3, 150),
    ):
        """Object to calculate generic Delta Sigma profiles.

        Args:
            rho_func (func): Function to compute the 3d density profile (in comoving space), with arguments (r, a, **kwargs).
            r_arr (array-like, optional): Radial points to interpolate density profile from. Defaults to np.geomspace(1e-4, 1e2, 100).
        """
        self.rho_func = rho_func
        self.r_arr = r_arr

    def _compute_projected(
        self,
        r_arr_co: NDArray[np.float64],
        rho: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute the projected density profile.

        Args:
            r_arr_co (NDArray[np.float64]): Radii at which to calculate the projected density, in comoving Mpc.
            rho (NDArray[np.float64]): 3D density profile values at r_arr_co, in comoving Msun/Mpc^3.

        Returns:
            NDArray[np.float64]: Projected density profile at r_arr_co, in comoving Msun/Mpc^2.
        """
        # Set up interpolating splines.
        R_grid, z_grid_2d = np.meshgrid(r_arr_co, r_arr_co, indexing="ij")
        r_grid = np.sqrt(R_grid**2 + z_grid_2d**2)
        rho_interp = InterpolatedUnivariateSpline(r_arr_co, rho, ext=1)
        rho_vals = rho_interp(r_grid)

        # Integrate along z for each R
        projected = 2 * np.trapezoid(rho_vals, r_arr_co, axis=1)
        return projected

    def _compute_cumul2d(
        self,
        r_arr_co: NDArray[np.float64],
        projected: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute the cumulative 2D density profile.

        Args:
            r_arr_co (NDArray[np.float64]): Radii at which to calculate the cumulative density, in comoving Mpc.
            projected (NDArray[np.float64]): Projected density profile at r_arr_co, in comoving Msun/Mpc^2.

        Returns:
            NDArray[np.float64]: Cumulative 2D density profile at r_arr_co, in comoving Msun/Mpc^2.
        """
        integrand = r_arr_co * projected
        # Compute cumulative integral from 0 to each r_arr_co
        cumul_int = cumulative_trapezoid(integrand, r_arr_co, initial=0)
        cumul2d = 2 * cumul_int / (r_arr_co**2)
        return cumul2d

    def delta_sigma(
        self,
        r: NDArray[np.float64],
        a: float,
        rho_kwargs: dict = {},
    ) -> NDArray[np.float64]:
        """Calculate the Delta Sigma profile.

        This function computes DeltaSigma(r), a measure of the excess surface mass
        density around a central galaxy, given model parameters and redshift.

        Args:
            r (NDArray[np.float64]): Radii at which to calculate Delta Sigma, in comoving Mpc.
            a (float): Scale factor.
            rho_kwargs (dict, optional): Additional keyword arguments for the rho_func. Defaults to {}.

        Returns:
            NDArray[np.float64]: Delta Sigma values at the given radii, in comoving Msun/pc^2.
        """
        r_arr_co = self.r_arr
        rho = self.rho_func(r_arr_co, a, **rho_kwargs)

        projected = self._compute_projected(r_arr_co, rho)
        cumul2d_spl = self._compute_cumul2d(r_arr_co, projected)

        # Compute final DeltaSigma using splines.
        delta_sigma_out = np.subtract(cumul2d_spl, projected) / 1e12
        return InterpolatedUnivariateSpline(r_arr_co, delta_sigma_out)(r)


def delta_sigma_Mstellar(
    r: NDArray[np.float64],
    a: float,
    log10Mstellar: float,
) -> NDArray[np.float64]:
    """Calculate stellar point mass contribution to Delta Sigma. See Eq. 37 in Leauthaud+2011.

    Args:
        r (NDArray[np.float64]): Radii at which to calculate Delta Sigma, in comoving Mpc.
        a (float): Scale factor.
        log10Mstellar (float): Stellar mass in units of log10Msun.

    Returns:
        NDArray[np.float64]: Stellar point mass contribution to Delta Sigma at the given radii, in Msun/pc^2.
    """
    return (10**log10Mstellar) / (np.pi * (r**2)) / 1e12
