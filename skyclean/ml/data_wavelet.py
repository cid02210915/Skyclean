"""
Wavelet NN pathway: one network per wavelet block (the scaling function and each wavelet band).

This file holds the block table and the resampling between the grid SILC stores a block on (MW sampling at the
block's band-limit L_s) and the grid its network works on (MWSS sampling at L_NN).
"""
import contextlib
import functools
from typing import NamedTuple

import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.experimental
import s2fft

import skyclean.silc.map_tools  # noqa: F401  (copies the wavelet bank's band table into s2wav.samples)
from skyclean.silc.harmonic_response import SimpleHarmonicWindows
from skyclean.silc.custom_s2wav_bandlimits import (ELL_MIN, ELL_MAX, ELL_PEAK, LAM_LIST, SCAL_BAND, j_max_silc,
                                                   scal_bandlimit_silc, wav_j_bandlimit_silc)


@contextlib.contextmanager
def double_precision():
    """Run the enclosed JAX code in double precision, whatever the JAX setting of the process is (importing
    skyclean.ml.data or skyclean.ml.model switches a process to single precision)."""
    with jax.experimental.enable_x64():
        yield


class WaveletBlock(NamedTuple):
    """One block of the wavelet decomposition."""
    scale: int      # disk index s: 0 = scaling function, j + 1 = wavelet band j
    name: str       # "scaling" or "band<j>"
    ell_min: int    # lowest multipole of the block
    ell_max: int    # highest multipole of the block (clipped to lmax)
    L_s: int        # band-limit of the SILC files of this block: MW sampling, shape (L_s, 2 L_s - 1)
    L_eff: int      # one more than the highest multipole where the block's filter is non-zero
    L_nn: int       # band-limit of the network grid: MWSS sampling, shape (L_nn + 1, 2 L_nn)

    @property
    def nn_shape(self):
        """(H, W) of the block on the network grid."""
        return (self.L_nn + 1, 2 * self.L_nn)


@functools.lru_cache(maxsize=None)
def wavelet_blocks(lmax: int, n_levels: int):
    """
    Table of the wavelet blocks of the active wavelet bank (SKYCLEAN_BANK) at this lmax, for N_directions = 1.

    Parameters:
        lmax (int): Maximum multipole of the run.
        n_levels (int): Number of U-Net levels, len(chs) - 1. The network grid L_nn is the smallest multiple of
            2**n_levels that is >= L_eff, so every level of the U-Net has an even band-limit.

    Returns:
        tuple[WaveletBlock]: one entry per block, in disk order s = 0 .. J.
    """
    L = int(lmax) + 1
    n_bands = j_max_silc(L) + 1
    figures_before = set(plt.get_fignums())
    wav_jln, scal_l = SimpleHarmonicWindows.build_s2wav_filters(L, ELL_PEAK, list(LAM_LIST), N_directions=1)
    for num in set(plt.get_fignums()) - figures_before:  # build_s2wav_filters leaves its diagnostic figures open
        plt.close(num)
    # filter amplitude per multipole: the scaling function, then each band (maximum over m)
    amplitudes = [np.abs(np.asarray(scal_l))] + [np.abs(np.asarray(wav_jln[j])).max(axis=-1) for j in range(n_bands)]

    step = 2 ** int(n_levels)
    blocks = []
    for s, amplitude in enumerate(amplitudes):
        if s == 0:
            name, ell_min, ell_max = "scaling", int(SCAL_BAND[0]), int(SCAL_BAND[2])
            L_s = scal_bandlimit_silc(L, multiresolution=True)
        else:
            j = s - 1
            name, ell_min, ell_max = f"band{j}", int(ELL_MIN[j]), int(ELL_MAX[j])
            L_s = wav_j_bandlimit_silc(L, j, multiresolution=True)
        L_eff = int(np.nonzero(amplitude > 1e-10 * amplitude.max())[0][-1]) + 1
        L_nn = -(-L_eff // step) * step
        blocks.append(WaveletBlock(scale=s, name=name, ell_min=ell_min, ell_max=min(ell_max, int(lmax)),
                                   L_s=int(L_s), L_eff=L_eff, L_nn=int(L_nn)))
    return tuple(blocks)


def resize_flm(flm, L_out: int):
    """
    Copy harmonic coefficients to another band-limit: the coefficients with ell < min(L_in, L_out) are kept, the
    rest is zero. MW layout: shape (L, 2L - 1), the coefficient (ell, m) sits at [ell, L - 1 + m].

    Parameters:
        flm (np.ndarray): Harmonic coefficients of shape (L_in, 2 L_in - 1).
        L_out (int): Band-limit of the output.

    Returns:
        np.ndarray: Harmonic coefficients of shape (L_out, 2 L_out - 1).
    """
    flm = np.asarray(flm)
    L_in = flm.shape[0]
    if flm.shape != (L_in, 2 * L_in - 1):
        raise ValueError(f"flm must have the MW layout (L, 2L - 1), got {flm.shape}.")
    L_out = int(L_out)
    n = min(L_in, L_out)
    out = np.zeros((L_out, 2 * L_out - 1), dtype=flm.dtype)
    out[:n, L_out - n: L_out + n - 1] = flm[:n, L_in - n: L_in + n - 1]
    return out


def mw_to_nn_grid(f_mw, L_s: int, L_nn: int, method: str = "jax"):
    """
    Resample a real map from the SILC grid of a block (MW sampling, band-limit L_s) to its network grid (MWSS
    sampling, band-limit L_nn), in double precision.

    Parameters:
        f_mw (np.ndarray): Map of shape (L_s, 2 L_s - 1).
        L_s (int): Band-limit of the input.
        L_nn (int): Band-limit of the output.
        method (str): s2fft method of the transforms (used when L_s != L_nn).

    Returns:
        np.ndarray: float64 map of shape (L_nn + 1, 2 L_nn).
    """
    L_s, L_nn = int(L_s), int(L_nn)
    f_mw = np.asarray(f_mw, dtype=np.float64)
    if f_mw.shape != (L_s, 2 * L_s - 1):
        raise ValueError(f"expected a MW map of shape {(L_s, 2 * L_s - 1)} for L_s = {L_s}, got {f_mw.shape}.")
    with double_precision():
        if L_s == L_nn:
            f_mwss = s2fft.utils.resampling_jax.mw_to_mwss(f_mw, L=L_s)
        else:
            flm = s2fft.forward(f_mw, L=L_s, sampling="mw", method=method, reality=True)
            f_mwss = s2fft.inverse(resize_flm(flm, L_nn), L=L_nn, sampling="mwss", method=method, reality=True)
        return np.real(np.asarray(f_mwss)).astype(np.float64)


def nn_grid_to_mw(f_mwss, L_nn: int, L_s: int, method: str = "jax"):
    """
    Resample a real map from the network grid of a block (MWSS sampling, band-limit L_nn) back to its SILC grid
    (MW sampling, band-limit L_s), in double precision. The map is projected onto the band-limit min(L_nn, L_s).

    Parameters:
        f_mwss (np.ndarray): Map of shape (L_nn + 1, 2 L_nn).
        L_nn (int): Band-limit of the input.
        L_s (int): Band-limit of the output.
        method (str): s2fft method of the transforms.

    Returns:
        np.ndarray: float64 map of shape (L_s, 2 L_s - 1).
    """
    L_s, L_nn = int(L_s), int(L_nn)
    f_mwss = np.asarray(f_mwss, dtype=np.float64)
    if f_mwss.shape != (L_nn + 1, 2 * L_nn):
        raise ValueError(f"expected a MWSS map of shape {(L_nn + 1, 2 * L_nn)} for L_nn = {L_nn}, got {f_mwss.shape}.")
    with double_precision():
        flm = s2fft.forward(f_mwss, L=L_nn, sampling="mwss", method=method, reality=True)
        f_mw = s2fft.inverse(resize_flm(flm, L_s), L=L_s, sampling="mw", method=method, reality=True)
        return np.real(np.asarray(f_mw)).astype(np.float64)
