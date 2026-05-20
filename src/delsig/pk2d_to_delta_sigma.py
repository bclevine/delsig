from __future__ import annotations
import functools
import numpy as np
from numpy.typing import NDArray
from pyccl import CCLAutoRepr, FFTLogParams, Pk2D, unlock_instance
from pyccl.pyutils import resample_array, _fftlog_transform

# TODO: update docstrings

# Usage:
"""
# Define some function pk2d_hod() that returns a Pk2D object, as in the example notebook.
# Then:

from src.delsig.pk2d_to_delta_sigma import DeltaSigmaPk2D
dspk2d = DeltaSigmaPk2D(pk2d_hod(cosmo, [args]))
dsigma = dspk2d.delta_sigma(r, 1/(1+z))
"""


class DeltaSigmaPk2D(CCLAutoRepr):
    def __init__(
        self,
        pk2d: Pk2D,
    ):
        self.pk2d = pk2d

        self.precision_fftlog = FFTLogParams()

        # NOTE -- adjust these values.
        self.update_precision_fftlog(
            padding_hi_fftlog=1e3,
            padding_lo_fftlog=1e-2,
            n_per_decade=5000,
        )

    @unlock_instance(mutate=True)
    @functools.wraps(FFTLogParams.update_parameters)
    def update_precision_fftlog(self, **kwargs):
        self.precision_fftlog.update_parameters(**kwargs)

    def _projected_fftlog_wrap(self, r_t, a, is_cumul2d=False):
        # NOTE:
        # This is a slightly-modified copy of the _projected_fftlog_wrap from the CCL HaloProfile class.
        # We should look into whether we can refactor both of them to avoid code duplication.

        # This computes Sigma(R) from the Fourier-space profile as:
        # Sigma(R) = \frac{1}{2\pi} \int dk k J_0(k R) \rho(k)
        r_t_use = np.atleast_1d(r_t)
        lr_t_use = np.log(r_t_use)

        # k/r range to be used with FFTLog and its sampling.
        r_t_min = self.precision_fftlog["padding_lo_fftlog"] * np.amin(r_t_use)
        r_t_max = self.precision_fftlog["padding_hi_fftlog"] * np.amax(r_t_use)
        n_r_t = int(np.log10(r_t_max / r_t_min)) * self.precision_fftlog["n_per_decade"]
        k_arr = np.geomspace(r_t_min, r_t_max, n_r_t)

        sig_r_t_out = np.zeros([1, r_t_use.size])
        # Compute Fourier-space profile
        # Compute from `_fourier` if available.
        p_fourier = self._fourier(k_arr, a)

        if is_cumul2d:
            # The cumulative profile involves a factor 1/(k R) in
            # the integrand.
            p_fourier *= 2 / k_arr[None, :]

        # Power-law index to pass to FFTLog.
        if is_cumul2d:
            i_bessel = 1
            plaw_index = self.precision_fftlog["plaw_projected"] - 1
        else:
            i_bessel = 0
            plaw_index = self.precision_fftlog["plaw_projected"]

        # Compute projected profile through fftlog
        r_t_arr, sig_r_t_M = _fftlog_transform(
            k_arr, p_fourier, 2, i_bessel, plaw_index
        )
        lr_t_arr = np.log(r_t_arr)

        if is_cumul2d:
            sig_r_t_M /= r_t_arr[None, :]
        for im, sig_r_t_arr in enumerate(sig_r_t_M):
            # Resample into input r_t values
            sig_r_t = resample_array(
                lr_t_arr,
                sig_r_t_arr,
                lr_t_use,
                self.precision_fftlog["extrapol"],
                self.precision_fftlog["extrapol"],
                0,
                0,
            )
            sig_r_t_out[im, :] = sig_r_t

        if np.ndim(r_t) == 0:
            sig_r_t_out = np.squeeze(sig_r_t_out, axis=-1)
        sig_r_t_out = np.squeeze(sig_r_t_out, axis=0)
        return sig_r_t_out

    def _fourier(
        self,
        k: float | NDArray[np.float64],
        a: float,
    ) -> NDArray[np.float64]:
        """Obtains the power spectrum from the Pk2D object.

        Args:
            k: Wavenumber in units of 1/Mpc.
            a: Scale factor.

        Returns:
            Power spectrum at the given k and a values.
        """
        out_1d = np.asarray(self.pk2d(k, a))
        n_k = out_1d.size
        # Reshape to be compatible with FFTLog wrapper functions.
        return out_1d.reshape((1, n_k))

    def projected(self, r_t, a):
        """
        projected(r_t, a)
        Returns the 2D projected profile as a function of
        cosmology, radius, halo mass and scale factor.

        .. math::
           \\Sigma(R)= \\int dr_\\parallel\\,
           \\rho(\\sqrt{r_\\parallel^2 + R^2})

        Args:
            r_t (:obj:`float` or `array`): transverse comoving radius in Mpc.
            a (:obj:`float`): scale factor.

        Returns:
            (:obj:`float` or `array`): projected profile. The shape of the
            output will be `(N_M, N_r)` where `N_r` and `N_m` are
            the sizes of `r` and `M` respectively. If `r` or `M`
            are scalars, the corresponding dimension will be
            squeezed out on output.
        """
        return self._projected_fftlog_wrap(r_t, a, is_cumul2d=False)

    def cumul2d(self, r_t, a):
        """
        cumul2d(r_t, a)
        Returns the 2D cumulative surface density as a
        function of cosmology, radius, halo mass and scale
        factor.

        .. math::
           \\Sigma(<R)= \\frac{2}{R^2} \\int dR'\\, R'\\,
           \\Sigma(R')

        Args:
            r_t (:obj:`float` or `array`): transverse comoving radius in Mpc.
            a (:obj:`float`): scale factor.

        Returns:
            (:obj:`float` or `array`): cumulative surface density. The shape of the
            output will be ``(N_M, N_r)`` where ``N_r`` and ``N_m`` are
            the sizes of ``r`` and ``M`` respectively. If ``r`` or ``M``
            are scalars, the corresponding dimension will be
            squeezed out on output.
        """
        return self._projected_fftlog_wrap(r_t, a, is_cumul2d=True)

    def delta_sigma(self, r_t, a):
        return (self.cumul2d(r_t, a) - self.projected(r_t, a)) / 1e12
