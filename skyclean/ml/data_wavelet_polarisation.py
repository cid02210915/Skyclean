# skyclean/ml/data_wavelet_polarisation.py
"""
Wavelet NN pathway for polarisation: the data handler of one wavelet block (the pathway of wavelet_nn_plan.md with the
two-output design of data_polarisation.py). One network per block: the scaling function and each wavelet band.

The polarisation SILC stores a block of wavelet coefficients as a complex array: the scaling block is a spin-2 map
(the low-pass part of P = Q + iU), a wavelet band is a complex scalar map. Both hold an E part and a B part,

    harmonic coefficients of the block = -(E part + i B part),

where each part is a real scalar map: the wavelet coefficients of E and of B. The network works on these two scalar
maps and never on the spin-2 field:

    input    X_s = E part of W^c_s - W^ILC_s for every channel c, then the B parts        shape (H, W, 2 N_freq)
    target   T_s = E part and B part of W^ILC_s - W^CMB_s                                  shape (H, W, 2)
"""
import os

import numpy as np
import s2fft

from .data_polarisation import CMBFreeILCPolarisation
from .data_wavelet import double_precision, resize_flm, wavelet_blocks


def block_to_eb_flm(block, scale: int, method: str = "jax") -> np.ndarray:
    """
    Harmonic coefficients of the E part and the B part of one block of polarisation wavelet coefficients.

    Parameters:
        block (np.ndarray): Complex block as the polarisation SILC stores it, MW sampling: the scaling block (scale 0)
            is a spin-2 map of shape (L_s, 2 L_s - 1), a wavelet band a scalar map of shape (1, L_s, 2 L_s - 1).
        scale (int): Disk index of the block: 0 = scaling function, j + 1 = wavelet band j.
        method (str): s2fft method of the transform.

    Returns:
        np.ndarray: complex128, shape (2, L_s, 2 L_s - 1): scalar harmonic coefficients (MW layout) of the two parts.
    """
    block = np.asarray(block, dtype=np.complex128)
    block = block if scale == 0 else block[0]
    L = block.shape[0]
    with double_precision():
        flm = np.asarray(s2fft.forward(block, L=L, spin=2 if scale == 0 else 0, sampling="mw", method=method,
                                       reality=False))
    m = np.arange(-L + 1, L)
    mirror = np.where(m % 2 == 0, 1, -1)[None, :] * flm[:, ::-1].conj()  # (-1)^m conj(flm[l, -m])
    return np.stack([-(flm + mirror) / 2, 1j * (flm - mirror) / 2])   # as ProcessPolarisationMaps._to_EB


def eb_flm_to_block(flm_eb, scale: int, method: str = "jax") -> np.ndarray:
    """
    Inverse of block_to_eb_flm: the block, in the shape the polarisation SILC stores it, from the scalar harmonic
    coefficients of its E part and B part (shape (2, L_s, 2 L_s - 1)).
    """
    flm = -(np.asarray(flm_eb[0]) + 1j * np.asarray(flm_eb[1]))
    L = flm.shape[0]
    if scale == 0:
        flm[:2] = 0.0  # a spin-2 field has no multipole below 2
    with double_precision():
        block = np.asarray(s2fft.inverse(flm, L=L, spin=2 if scale == 0 else 0, sampling="mw", method=method,
                                         reality=False))
    return block if scale == 0 else block[None]


class CMBFreeILCWaveletPolarisation(CMBFreeILCPolarisation):
    """
    Data handler of one wavelet block s of the polarisation wavelet NN (simulations, N_directions = 1, double
    precision). It reads one run folder of the polarisation SILC:

        wavelets/<component>_r<rrrr>_f<fff>_s<ss>.npy       wavelet coefficients of every channel
        wavelets/cmb_r<rrrr>_f<fff>_s<ss>.npy               wavelet coefficients of the CMB alone (the truth)
        cleaned_wavelets/<component>_r<rrrr>_s<ss>.npy      wavelet coefficients of the ILC

    and writes the network input and target of the block to <silc_root>/ML_wavelet/maps, and the normalisation
    statistics to <silc_root>/ML_wavelet/models/<run_id>/scale_<s>. The maps are stored on the network grid of the
    block (MWSS sampling at L_nn, data_wavelet.wavelet_blocks). The split, the generator and the normalisation are
    those of CMBFreeILCPolarisation.
    """

    def __init__(self, *args, scale: int, produce_residuals: bool = True, **kwargs):
        """
        Parameters:
            scale (int): Disk index of the block: 0 = scaling function, j + 1 = wavelet band j.
            produce_residuals (bool): Whether to create the input/target maps of every realisation on construction.
            *args, **kwargs: the arguments of CMBFreeILCPolarisation. precision is always 64; shuffle defaults to True.
        """
        if kwargs.setdefault("precision", 64) != 64:
            raise ValueError("The wavelet NN pathway always runs in double precision (precision=64).")
        kwargs.setdefault("shuffle", True)
        super().__init__(*args, produce_residuals=False, **kwargs)  # the maps are produced below, once the grid is set
        blocks = wavelet_blocks(self.lmax, self.n_levels)
        if not 0 <= int(scale) < len(blocks):
            raise ValueError(f"scale must be in 0..{len(blocks) - 1} at lmax {self.lmax}, got {scale}.")
        self.scale = int(scale)
        self.block = blocks[self.scale]
        self._grid_L = self.block.L_nn
        self.H, self.W = self.block.nn_shape
        if produce_residuals:
            self.produce_residuals()

    # ---------------- SILC products of the block ----------------
    def _block_path(self, stage: str, realisation: int, component: str, frequency: str | None = None) -> str:
        name = f"{component}_r{realisation:04d}" + ("" if frequency is None else f"_f{frequency}")
        return os.path.join(self.silc_root, stage, f"{name}_s{self.scale:02d}.npy")

    def _load_block(self, path: str, what: str, step: str) -> np.ndarray:
        """One block of SILC wavelet coefficients, complex128, in the shape the SILC stores it."""
        block = np.asarray(self._load(path, f"{what} of block s{self.scale}", step), dtype=np.complex128)
        L_s = self.block.L_s
        expected = (L_s, 2 * L_s - 1) if self.scale == 0 else (1, L_s, 2 * L_s - 1)
        if block.shape != expected:
            raise ValueError(f"The {what} of block s{self.scale} have shape {block.shape}, expected {expected} "
                             f"(default wavelet bank, N_directions = 1): {path}")
        return block

    def load_ilc_block(self, realisation: int, component: str | None = None) -> np.ndarray:
        """The ILC wavelet coefficients W^ILC_s of the block, as the SILC stores them."""
        component = self.component_of(realisation, component)
        return self._load_block(self._block_path("cleaned_wavelets", realisation, component), "ILC wavelet coefficients", "ilc")

    def nn_maps(self, block) -> np.ndarray:
        """The E part and the B part of a block on the network grid: float64, shape (H, W, 2)."""
        flm_eb = block_to_eb_flm(block, self.scale, self.method)
        with double_precision():
            maps = [np.real(np.asarray(s2fft.inverse(resize_flm(flm, self.grid_L), L=self.grid_L, sampling="mwss",
                                                     method=self.method, reality=True))) for flm in flm_eb]
        return np.stack(maps, axis=-1).astype(np.float64)

    def block_of_nn_maps(self, maps) -> np.ndarray:
        """Inverse of nn_maps: the block, in the shape the SILC stores it, of an E part and a B part given on the
        network grid (shape (H, W, 2)). The maps are projected onto the band-limit of the block."""
        maps = np.asarray(maps, dtype=np.float64)
        with double_precision():
            flm_eb = [resize_flm(np.asarray(s2fft.forward(maps[..., i], L=self.grid_L, sampling="mwss",
                                                           method=self.method, reality=True)), self.block.L_s)
                      for i in range(2)]
        return eb_flm_to_block(flm_eb, self.scale, self.method)

    # ---------------- input / target maps ----------------
    def create_residual_mwss_maps(self, realisation: int, component: str | None = None):
        """For a single realisation, create (or load) the network input and target of the block.

        Parameters:
            realisation (int): The realisation number to process.
            component (str): SILC product to read instead of self.component.

        Returns:
            foreground_estimate (np.ndarray): E parts of W^c_s - W^ILC_s for every channel, then the B parts, on the
                network grid: shape (H, W, 2 N_freq), float64.
            ilc_residual (np.ndarray): E part and B part of W^ILC_s - W^CMB_s on the network grid: shape (H, W, 2).
            ilc_block (np.ndarray): W^ILC_s as the SILC stores it (complex, MW sampling).
        """
        component = self.component_of(realisation, component)
        ilc_block = self.load_ilc_block(realisation, component)
        paths = self._residual_paths(realisation, component)
        if self._residual_cache_ok(realisation, component):
            return np.load(paths["foreground_estimate"]), np.load(paths["ilc_residual"]), ilc_block
        print(f"Creating polarisation wavelet residual maps of block s{self.scale} for realisation {realisation}...")
        cmb_block = self._load_block(self._cmb_block_path(realisation), "CMB wavelet coefficients", "wavelets")
        channels = [self.nn_maps(self._load_block(self._block_path("wavelets", realisation, component, frequency),
                                                  f"{component} wavelet coefficients at {frequency} GHz", "wavelets")
                                 - ilc_block) for frequency in self.frequencies]
        foreground_estimate = np.concatenate([np.stack([maps[..., i] for maps in channels], axis=-1) for i in range(2)], axis=-1)
        ilc_residual = self.nn_maps(ilc_block - cmb_block)
        os.makedirs(os.path.dirname(paths["foreground_estimate"]), exist_ok=True)  # ML_wavelet/maps is created on first write
        np.save(paths["foreground_estimate"], foreground_estimate)
        np.save(paths["ilc_residual"], ilc_residual)
        return foreground_estimate, ilc_residual, ilc_block

    def _cmb_block_path(self, realisation: int) -> str:
        # the CMB is the same in every channel (same beam, CMB units), so the first channel is taken
        return self._block_path("wavelets", realisation, "cmb", self.frequencies[0])

    def _residual_paths(self, realisation: int, component: str | None = None) -> dict:
        """Paths of the cached network input (foreground_estimate) and target (ilc_residual) of the block. The names
        hold the block and its network grid; the pathway has one precision, so there is no precision tag."""
        component = self.component_of(realisation, component)
        maps = os.path.join(self.silc_root, "ML_wavelet", "maps")
        tag = f"r{realisation:04d}_s{self.scale:02d}_L{self.grid_L}.npy"
        return {"foreground_estimate": os.path.join(maps, f"foreground_estimate_{component}_{tag}"),
                "ilc_residual": os.path.join(maps, f"ilc_residual_from-{component}_{tag}")}

    def _residual_inputs(self, realisation: int, component: str | None = None) -> list:
        """Files the cached maps are built from: the ILC block, the block of every channel and the CMB block."""
        component = self.component_of(realisation, component)
        return ([self._block_path("cleaned_wavelets", realisation, component)]
                + [self._block_path("wavelets", realisation, component, frequency) for frequency in self.frequencies]
                + [self._cmb_block_path(realisation)])

    def _residual_cache_ok(self, realisation: int, component: str | None = None) -> bool:
        """True when the cached maps exist and none of their inputs (SILC re-run) is newer."""
        paths = list(self._residual_paths(realisation, component).values())
        if not all(os.path.exists(path) for path in paths):
            return False
        cached = min(os.path.getmtime(path) for path in paths)
        newer = [path for path in self._residual_inputs(realisation, component)
                 if os.path.exists(path) and os.path.getmtime(path) > cached]
        if newer:
            print(f"[Data] Cached wavelet maps of block s{self.scale} for realisation {realisation} are older than {newer[0]}; regenerating.")
        return not newer

    def normalization_stats_path(self) -> str:
        """Path of the train-split normalisation statistics of the block, in its model folder
        <silc_root>/ML_wavelet/models/<run_id>/scale_<s>/."""
        if not self.run_id:
            raise ValueError("run_id is required to locate the normalization statistics (ML_wavelet/models/<run_id>/scale_<s>/norm_stats_*.npz).")
        n_train = len(self._split_indices()[0])
        return os.path.join(self.silc_root, "ML_wavelet", "models", self.run_id, f"scale_{self.scale}",
                            f"norm_stats_{self.stats_component}_s{self.scale:02d}_L{self.grid_L}_ntrain{n_train}.npz")
