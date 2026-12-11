"""
Wavelet NN pathway: one network per wavelet block (the scaling function and each wavelet band).

This file holds the block table, the resampling between the grid SILC stores a block on (MW sampling at the
block's band-limit L_s) and the grid its network works on (MWSS sampling at L_NN), and the data handler of one block.
"""
import contextlib
import functools
import os
from typing import NamedTuple

import numpy as np
import jax
import jax.experimental
import s2fft

import skyclean.silc.map_tools  # noqa: F401  (copies the wavelet bank's band table into s2wav.samples)
from skyclean.silc.harmonic_response import SimpleHarmonicWindows
from skyclean.silc.custom_s2wav_bandlimits import (ELL_MIN, ELL_MAX, ELL_PEAK, LAM_LIST, SCAL_BAND, j_max_silc,
                                                   scal_bandlimit_silc, wav_j_bandlimit_silc)
from skyclean.ml.data import CMBFreeILC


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


# Smallest band-limit allowed for a U-Net level. s2ai cannot build a level below L = 10 (its DISCO filters span
# index_e = 5 pixels on each side in theta, so a level needs L + 1 >= 11 theta rings); 16 keeps the filters well
# inside the theta range of the deepest level.
S2AI_MIN_L = 16


@functools.lru_cache(maxsize=None)
def wavelet_blocks(lmax: int, n_levels: int):
    """
    Table of the wavelet blocks of the active wavelet bank (SKYCLEAN_BANK) at this lmax, for N_directions = 1.

    Parameters:
        lmax (int): Maximum multipole of the run.
        n_levels (int): Number of U-Net levels, len(chs) - 1. The network grid L_nn is the smallest multiple of
            2**n_levels that is >= L_eff, so every level of the U-Net has an even band-limit, and not below
            S2AI_MIN_L * 2**(n_levels - 1), so the deepest level (at L_nn / 2**(n_levels - 1)) has L >= S2AI_MIN_L.

    Returns:
        tuple[WaveletBlock]: one entry per block, in disk order s = 0 .. J.
    """
    L = int(lmax) + 1
    n_bands = j_max_silc(L) + 1
    wav_jln, scal_l = SimpleHarmonicWindows.build_s2wav_filters(L, ELL_PEAK, list(LAM_LIST), N_directions=1)
    # filter amplitude per multipole: the scaling function, then each band (maximum over m)
    amplitudes = [np.abs(np.asarray(scal_l))] + [np.abs(np.asarray(wav_jln[j])).max(axis=-1) for j in range(n_bands)]

    step = 2 ** int(n_levels)
    L_min = S2AI_MIN_L * 2 ** (int(n_levels) - 1)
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
        L_nn = -(-max(L_eff, L_min) // step) * step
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


class CMBFreeILCWavelet(CMBFreeILC):
    """
    Data handler of one wavelet block s for the wavelet NN pathway (simulations, N_directions = 1, double precision):

        input   X_s = W^CFN_s (one channel per frequency) - W^ILC_s
        target  T_s = W^ILC_s - W^CMB_s

    built from the SILC products of the block (wavelet_coeffs, trimmed_maps, processed_cmb_wavelet_coeffs) and stored
    on the block's network grid (MWSS sampling at L_nn) under ML_wavelet/maps. The split, the generator, the
    normalisation and its statistics are those of CMBFreeILC; self.lmax stays the lmax of the run (it is in every file
    name) while H, W and grid_L describe the network grid of the block.
    """

    def __init__(self, *args, scale: int, n_levels: int, produce_residuals: bool = True, method: str = "jax", **kwargs):
        """
        Parameters:
            scale (int): Disk index of the block: 0 = scaling function, j + 1 = wavelet band j.
            n_levels (int): Number of U-Net levels, len(chs) - 1; sets the network grid of the block (wavelet_blocks).
            produce_residuals (bool): Whether to create the input/target maps of every realisation on construction.
            method (str): s2fft method of the resampling to the network grid.
            *args, **kwargs: the arguments of CMBFreeILC. precision is always 64; shuffle defaults to True.
        """
        if kwargs.setdefault("precision", 64) != 64:
            raise ValueError("The wavelet NN pathway always runs in double precision (precision=64).")
        kwargs.setdefault("shuffle", True)
        super().__init__(*args, produce_residuals=False, **kwargs)  # the maps are produced below, once the grid is set
        if self.N_directions != 1:
            raise ValueError(f"The wavelet NN pathway supports N_directions = 1 only, got {self.N_directions}.")
        if self.random:
            raise ValueError("The wavelet NN pathway has no random-map mode.")
        if self.mask_index is not None or self.residual_mask is not None:
            raise ValueError("The wavelet NN pathway does not support masks yet.")
        blocks = wavelet_blocks(int(self.lmax), int(n_levels))
        if not 0 <= int(scale) < len(blocks):
            raise ValueError(f"scale must be in 0..{len(blocks) - 1} at lmax {self.lmax}, got {scale}.")
        self.scale = int(scale)
        self.n_levels = int(n_levels)
        self.method = method
        self.block = blocks[self.scale]
        self.H, self.W = self.block.nn_shape
        if produce_residuals:
            self.produce_residuals()

    @property
    def grid_L(self) -> int:
        """Band-limit of the MWSS grid the input/target maps are stored on: the network grid of the block."""
        return self.block.L_nn

    # ---------------- SILC products of the block ----------------
    def _cfn_wavelet_path(self, realisation: int, frequency: str, component: str) -> str:
        return self.file_templates["wavelet_coeffs"].format(comp=component, frequency=frequency, scale=self.scale, realisation=realisation,
                                                             lmax=self.lmax, N_directions=self.N_directions, lam=self.lam)

    def _trimmed_path(self, realisation: int, component: str) -> str:
        # the name with the lmax of the run; a second copy tagged with the block's own lmax also exists and is not read
        return self.file_templates["trimmed_maps"].format(mode=self.mode, component=component, extract_comp=self.extract_comp,
                                                           frequencies='_'.join(self.frequencies), scale=self.scale, realisation=realisation,
                                                           lmax=self.lmax, N_directions=self.N_directions, lam=self.lam, nsamp=self.nsamp)

    def _cmb_wavelet_path(self, realisation: int) -> str:
        return self.file_templates["processed_cmb_wavelet_coeffs"].format(scale=self.scale, realisation=realisation, lmax=self.lmax,
                                                                           N_directions=self.N_directions, lam=self.lam)

    def _load_block(self, path: str, what: str, step: str) -> np.ndarray:
        """One block of SILC wavelet coefficients as a real float64 array of shape (L_s, 2 L_s - 1)."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Could not find the {what} of block s{self.scale}: {path}\n"
                                    f"Run the SILC pipeline step '{step}' for this configuration first.")
        block = np.load(path)
        if block.ndim == 3 and block.shape[0] == 1:  # trimmed_maps keep a leading direction axis of length 1
            block = block[0]
        L_s = self.block.L_s
        if block.shape != (L_s, 2 * L_s - 1):
            raise ValueError(f"The {what} of block s{self.scale} has shape {block.shape}, expected {(L_s, 2 * L_s - 1)}: {path}")
        return np.real(block).astype(np.float64)

    def load_ilc_block(self, realisation: int, component: str | None = None) -> np.ndarray:
        """The ILC wavelet coefficients W^ILC_s of the block (trimmed_maps without the leading axis): (L_s, 2 L_s - 1)."""
        return self._load_block(self._trimmed_path(realisation, self.component_of(realisation, component)), "trimmed ILC map", "ilc")

    # ---------------- input / target maps ----------------
    def create_residual_mwss_maps(self, realisation: int, component: str | None = None):
        """For a single realisation, create (or load) the network input and target of the block.

        Parameters:
            realisation (int): The realisation number to process.
            component (str): Input map product to read instead of self.component (simulations only).

        Returns:
            foreground_estimate (np.ndarray): X_s = W^CFN_s - W^ILC_s on the network grid, shape (H, W, N_freq), float64.
            ilc_residual (np.ndarray): T_s = W^ILC_s - W^CMB_s on the network grid, shape (H, W, 1), float64.
            ilc_block (np.ndarray): W^ILC_s on the SILC grid of the block (MW sampling), shape (L_s, 2 L_s - 1), float64.
        """
        component = self.component_of(realisation, component)
        if component == "real":
            raise NotImplementedError("The wavelet NN pathway handles simulations only for now (no real-sky input).")
        ilc_block = self.load_ilc_block(realisation, component)
        paths = self._residual_paths(realisation, component)
        if self._residual_cache_ok(realisation, component):
            return np.load(paths["foreground_estimate"]), np.load(paths["ilc_residual"]), ilc_block
        print(f"Creating wavelet residual maps of block s{self.scale} for realisation {realisation}...")
        L_s, L_nn = self.block.L_s, self.block.L_nn
        cmb_block = self._load_block(self._cmb_wavelet_path(realisation), "processed_cmb wavelet coefficients", "cmb_wavelets")
        foreground_estimate = np.zeros((self.H, self.W, self.n_channels_in), dtype=np.float64)
        for i, frequency in enumerate(self.frequencies):
            cfn_block = self._load_block(self._cfn_wavelet_path(realisation, frequency, component), f"{component} wavelet coefficients at {frequency} GHz", "wavelets")
            foreground_estimate[:, :, i] = mw_to_nn_grid(cfn_block - ilc_block, L_s, L_nn, method=self.method)
        ilc_residual = mw_to_nn_grid(ilc_block - cmb_block, L_s, L_nn, method=self.method)[:, :, None]
        os.makedirs(os.path.dirname(paths["foreground_estimate"]), exist_ok=True)  # ML_wavelet/maps is created on first write
        np.save(paths["foreground_estimate"], foreground_estimate)
        np.save(paths["ilc_residual"], ilc_residual)
        return foreground_estimate, ilc_residual, ilc_block

    def _residual_paths(self, realisation: int, component: str | None = None) -> dict:
        """Paths of the cached network input (foreground_estimate) and target (ilc_residual) of the block."""
        kw = dict(component=self.component_of(realisation, component), frequencies='_'.join(self.frequencies), scale=self.scale,
                  realisation=realisation, lmax=self.lmax, N_directions=self.N_directions, lam=self.lam, nsamp=self.nsamp, mode=self.mode)
        return {"foreground_estimate": self.file_templates["wavelet_foreground_estimate"].format(**kw),
                "ilc_residual": self.file_templates["wavelet_ilc_residual"].format(**kw)}

    def _residual_inputs(self, realisation: int, component: str | None = None) -> list:
        """Files the cached maps are built from: the trimmed ILC block, the block of every frequency map and of processed_cmb."""
        component = self.component_of(realisation, component)
        return ([self._trimmed_path(realisation, component)]
                + [self._cfn_wavelet_path(realisation, frequency, component) for frequency in self.frequencies]
                + [self._cmb_wavelet_path(realisation)])

    def _residual_cache_ok(self, realisation: int, component: str | None = None) -> bool:
        """True when the cached maps exist on this network grid and none of their inputs (SILC re-run) is newer."""
        component = self.component_of(realisation, component)
        paths = self._residual_paths(realisation, component)
        needed = [paths["foreground_estimate"], paths["ilc_residual"]]
        if not all(os.path.exists(p) for p in needed):
            return False
        # the file names do not record the network grid, which depends on n_levels
        shapes = [np.load(p, mmap_mode="r").shape for p in needed]
        if shapes != [(self.H, self.W, self.n_channels_in), (self.H, self.W, 1)]:
            print(f"[Data] Cached wavelet maps of block s{self.scale} for realisation {realisation} have shapes {shapes}, "
                  f"not the network grid {(self.H, self.W)} of this run; regenerating.")
            return False
        cached = min(os.path.getmtime(p) for p in needed)
        newer = [p for p in self._residual_inputs(realisation, component) if os.path.exists(p) and os.path.getmtime(p) > cached]
        if newer:
            print(f"[Data] Cached wavelet maps of block s{self.scale} for realisation {realisation} are older than {newer[0]}; regenerating.")
            return False
        return True

    def normalization_stats_path(self) -> str:
        """Path of the train-split normalization statistics of the block, in its model folder
        ML_wavelet/models/<run_id>/scale_<s>/."""
        if not self.run_id:
            raise ValueError("run_id is required to locate the normalization statistics (ML_wavelet/models/<run_id>/scale_<s>/norm_stats_*.npz).")
        n_train = len(self._split_indices()[0])
        return self.file_templates["wavelet_ml_norm_stats"].format(run_id=self.run_id, scale=self.scale, component=self.stats_component,
                                                                    frequencies='_'.join(self.frequencies), lmax=self.lmax, N_directions=self.N_directions,
                                                                    lam=self.lam, nsamp=self.nsamp, mode=self.mode, n_train=n_train)
