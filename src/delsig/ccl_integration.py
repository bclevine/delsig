from __future__ import annotations
import numpy as np
from numpy.typing import NDArray
import pyccl as ccl


class HaloProfileGeneric(ccl.halos.profiles.profile_base.HaloProfile):
    def __init__(
        self,
        *,
        pk2d: ccl.Pk2D,
    ) -> None:
        """Initializes a CCL-like HaloProfileGeneric object using a provided Pk2D object.

        Args:
            pk2d: ccl.Pk2D object that defines the power spectrum to be used for the profile.
        """
        self.pk2d = pk2d

        self.fourier_analytic = True
        self._fourier = self._fourier_analytic
        self.projected_analytic = False
        self.cumul2d_analytic = False

        # The super class requires a mass def and concentration.
        # But we do not need them for our purposes, so we can just pass in dummy values.
        super().__init__(
            mass_def="200m",
            concentration=ccl.halos.concentration.ConcentrationConstant(
                5, mass_def="200m"
            ),
        )

        # NOTE -- adjust these values.
        self.update_precision_fftlog(
            padding_hi_fftlog=1e3,
            padding_lo_fftlog=1e-2,
            n_per_decade=5000,
        )

    def _fourier_analytic(
        self,
        cosmo: ccl.Cosmology,
        k: float | NDArray[np.float64],
        M: float | NDArray[np.float64],
        a: float,
    ) -> NDArray[np.float64]:
        """Obtains the power spectrum from the Pk2D object.

        Args:
            cosmo: Cosmology object.
            k: Wavenumber in units of 1/Mpc.
            M: Mass in units of Msun.
            a: Scale factor.

        Returns:
            Power spectrum at the given k and a values.
        """
        if np.size(M) != 1:
            raise ValueError("M must be a single value for this profile.")

        out_1d = np.asarray(self.pk2d(k, a))
        n_k = out_1d.size
        return out_1d.reshape((1, n_k))
