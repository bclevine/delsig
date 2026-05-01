from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
import pyccl as ccl
from .ccl_integration import HaloProfileGeneric


class Delta_Sigma_Calculator:
    def __init__(
        self,
        pk2d_func: callable,
    ) -> None:
        """Object to calculate generic Delta Sigma profiles.

        Args:
            pk2d_func: Function to compute the ccl Pk2D object, with arguments (cosmo, **kwargs).
        """
        self.pk2d_func = pk2d_func
        self._ccl_profile_cache = None

    def _generate_ccl_profile(
        self,
        cosmo: ccl.Cosmology,
        pk2d_kwargs: dict = {},
        overwrite_cache: bool = True,
    ) -> HaloProfileGeneric:
        """Generate a HaloProfileGeneric object from the provided pk2d_func.

        Args:
            cosmo: Cosmology object.
            pk2d_kwargs (optional): Keyword arguments for the pk2d_func. Defaults to {}.
            overwrite_cache (optional): Whether to overwrite the CCL profile cache. Defaults to True.

        Returns:
            HaloProfileGeneric: A CCL HaloProfileGeneric object.
        """
        if overwrite_cache or self._ccl_profile_cache is None:
            self._ccl_profile_cache = HaloProfileGeneric(
                pk2d=self.pk2d_func(cosmo=cosmo, **pk2d_kwargs)
            )
        return self._ccl_profile_cache

    def delta_sigma(
        self,
        r: NDArray[np.float64],
        a: float,
        cosmo: ccl.Cosmology,
        pk2d_kwargs: dict = {},
        overwrite_cache: bool = True,
    ) -> NDArray[np.float64]:
        """Calculate the Delta Sigma profile.

        This function computes DeltaSigma(r), a measure of the excess surface mass
        density around a central galaxy, given model parameters and redshift.

        Args:
            r: Radii at which to calculate Delta Sigma, in comoving Mpc.
            a: Scale factor.
            cosmo: Cosmology object.
            pk2d_kwargs (optional): Additional keyword arguments for the pk2d_func. Defaults to {}.
            overwrite_cache (optional): Whether to overwrite the CCL profile cache. Defaults to True.

        Returns:
            Delta Sigma values at the given radii, in comoving Msun/pc^2.
        """
        profile = self._generate_ccl_profile(
            cosmo=cosmo, pk2d_kwargs=pk2d_kwargs, overwrite_cache=overwrite_cache
        )

        cumul2d = profile.cumul2d(cosmo, r, None, a)
        projected = profile.projected(cosmo, r, None, a)

        delta_sigma_out = (cumul2d - projected) / 1e12
        return delta_sigma_out

    def delta_sigma_dndz(
        self,
        r: NDArray[np.float64],
        dndz: tuple[NDArray[np.float64], NDArray[np.float64]],
        cosmo: ccl.Cosmology,
        pk2d_kwargs: dict = {},
    ) -> NDArray[np.float64]:
        """Integrate Delta Sigma over a range of redshifts, weighted by a dN/dz distribution.

        Args:
            r: Radii at which to calculate Delta Sigma, in comoving Mpc.
            dndz: A tuple of arrays (z, N(z)) giving the redshift distribution of the objects.
                The units are arbitrary; N(z) will be normalized to unity.
            cosmo: Cosmology object.
            pk2d_kwargs (optional): Additional keyword arguments for the pk2d_func. Defaults to {}.

        Returns:
            Redshift-averaged Delta Sigma values at the given radii, in comoving Msun/pc^2.
        """

        z_arr = dndz[0]
        Nz_arr = dndz[1] / np.trapezoid(dndz[1], dndz[0])

        # The Pk2D object is the same for all redshifts, so we generate once and then cache it.
        _ = self._generate_ccl_profile(
            cosmo=cosmo, pk2d_kwargs=pk2d_kwargs, overwrite_cache=True
        )
        delta_sigma_arr = [
            self.delta_sigma(r, 1 / (1 + z), cosmo, pk2d_kwargs, overwrite_cache=False)
            for z in z_arr
        ]
        delta_sigma_zinteg = np.trapezoid(
            Nz_arr[:, None] * np.array(delta_sigma_arr), z_arr, axis=0
        )
        return delta_sigma_zinteg


def delta_sigma_Mstellar(
    r: NDArray[np.float64],
    a: float,
    log10Mstellar: float,
) -> NDArray[np.float64]:
    """Calculate stellar point mass contribution to Delta Sigma. See Eq. 37 in Leauthaud+2011.

    Args:
        r: Radii at which to calculate Delta Sigma, in comoving Mpc.
        a: Scale factor.
        log10Mstellar: Stellar mass in units of log10Msun.

    Returns:
        Stellar point mass contribution to Delta Sigma at the given radii, in Msun/pc^2.
    """
    return (10**log10Mstellar) / (np.pi * (r**2)) / 1e12
