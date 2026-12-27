# skyclean/ml/data_polarisation.py
"""
Map-level ML for polarisation: the data handler.

One network cleans E and B together. The network works on scalar (spin-0) maps, so the spin-2 field P = Q + iU is never
given to it: every map is first split into its E and B harmonic coefficients, and each set of coefficients is drawn as
an ordinary scalar map on the network grid.

    input    X = (E_c - E_ILC for every channel c, then B_c - B_ILC for every channel c)     shape (H, W, 2 N_freq)
    target   T = (E_ILC - E_CMB, B_ILC - B_CMB)                                              shape (H, W, 2)

The input holds no CMB (the CMB is the same in every channel and in the ILC), and the target is the full ILC residual
(foregrounds and noise). The cleaned maps are E_ILC - (output channel 0) and B_ILC - (output channel 1).
"""
import os

import numpy as np
import healpy as hp
import jax
import s2fft
import tensorflow as tf

from skyclean.silc import SamplingConverters
from .data import CMBFreeILC
from .data_wavelet import S2AI_MIN_L, resize_flm


def network_grid_L(lmax: int, n_levels: int) -> int:
    """
    Band-limit of the MWSS grid the input/target maps are stored on, shape (grid_L + 1, 2 grid_L): the smallest
    multiple of 2**n_levels that is >= lmax + 1 and >= S2AI_MIN_L * 2**(n_levels - 1), so every level of the U-Net has
    an even band-limit and the deepest one is not below S2AI_MIN_L (the rule of data_wavelet.wavelet_blocks).
    lmax 127 with 4 levels gives 128 (the grid of the temperature pipeline, lmax + 1); lmax 128 gives 144.

    Parameters:
        lmax (int): Maximum multipole of the SILC run.
        n_levels (int): Number of U-Net levels, len(chs) - 1.
    """
    step = 2 ** int(n_levels)
    return -(-max(int(lmax) + 1, S2AI_MIN_L * 2 ** (int(n_levels) - 1)) // step) * step


class CMBFreeILCPolarisation(CMBFreeILC):
    """
    Data handler of the map-level polarisation ML (simulations). It reads one run folder of the polarisation SILC
    (skyclean.silc.polarisation_maps):

        processed/<component>_r<rrrr>_f<fff>.npy    Q and U of every channel, HEALPix, shape (2, npix)
        processed/cmb_r<rrrr>_f<fff>.npy            Q and U of the CMB alone (the truth)
        EB_alms/<component>_r<rrrr>.npy             E and B coefficients of the ILC map, healpy layout, shape (2, n_alm)

    and writes the network input, target and ILC maps to <silc_root>/ML/maps, and the normalisation statistics to
    <silc_root>/ML/models/<run_id>. The split, the generator, the signed-log + z-score normalisation and its statistics
    are those of CMBFreeILC; the statistics are per channel, so the E and B targets are normalised separately.
    """

    def __init__(self, silc_root: str, frequencies: list, realisations: int, lmax: int, component: str = "cfn",
                 extract_comp: str = "cmb", n_levels: int = 4, batch_size: int = 32, split: list = [0.8, 0.1, 0.1],
                 prefetch: bool = False, produce_residuals: bool = True, stats_component: str | None = None,
                 run_id: str | None = None, frozen_stats: bool = False, precision: int = 32,
                 shuffle: bool = False, shuffle_seed: int = 0, method: str = "jax"):
        """
        Parameters:
            silc_root (str): Run folder of the polarisation SILC, e.g. <directory>/polarisation/SILC/L129_N1_....
            frequencies (list): Frequency channels of the run, as in its file names, e.g. ["040", "050", ...].
            realisations (int): Number of realisations (0 .. realisations - 1).
            lmax (int): Maximum multipole of the SILC run.
            component (str): SILC product the input is built from: "cfn" (CMB + foregrounds + noise).
            extract_comp (str): Component extracted by the ILC: "cmb".
            n_levels (int): Number of U-Net levels, len(chs) - 1; sets the grid the maps are stored on (network_grid_L).
            batch_size, split, prefetch, produce_residuals, stats_component, run_id, frozen_stats, precision, shuffle,
            shuffle_seed: as in CMBFreeILC.
            method (str): s2fft method of the transforms to the network grid.
        """
        # CMBFreeILC.__init__ is not called: it builds the temperature file templates, which creates the temperature
        # folders under the data directory. The attributes its methods use are set here.
        self.silc_root = str(silc_root)
        self.directory = self.silc_root
        self.frequencies = [str(f).zfill(3) for f in frequencies]
        if len(self.frequencies) < 2:
            raise ValueError("Need at least two frequency channels.")
        if extract_comp != "cmb":
            raise ValueError("The polarisation ML handles the CMB ILC only (extract_comp='cmb').")
        if component == "real":
            raise NotImplementedError("The polarisation ML handles simulations only for now (no real-sky input).")
        self.n_channels_in = 2 * len(self.frequencies)   # E of every channel, then B of every channel
        self.n_channels_out = 2                          # E, B
        self.realisations = realisations
        self.lmax = int(lmax)
        self.n_levels = int(n_levels)
        self.method = method
        self.batch_size = batch_size
        self.split = self._normalize_split(split)
        self.component = component
        self.components = [component]
        self.stats_component = stats_component or component
        self.extract_comp = extract_comp
        self.run_id = (run_id or "").strip()
        self.frozen_stats = frozen_stats
        self.random = False
        self.prefetch = prefetch
        self.shuffle = shuffle
        self.shuffle_seed = shuffle_seed
        self._shuffle_pass = 0
        self.mask_index = None
        self.residual_mask = None
        if precision not in (32, 64):
            raise ValueError(f"precision must be 32 or 64, got {precision!r}.")
        self.precision = int(precision)
        self.dtype = np.float64 if self.precision == 64 else np.float32
        jax.config.update("jax_enable_x64", self.precision == 64)
        self.a = 1E-5  # scale of the signed-log transform, in K (the unit of the polarisation SILC products)

        self._grid_L = network_grid_L(self.lmax, self.n_levels)
        self.H, self.W = self._grid_L + 1, 2 * self._grid_L  # MWSS sampling
        if produce_residuals:
            self.produce_residuals()

    @property
    def grid_L(self) -> int:
        """Band-limit of the MWSS grid the input/target maps are stored on: H = grid_L + 1, W = 2 * grid_L."""
        return self._grid_L

    # ---------------- SILC products ----------------
    def _processed_path(self, realisation: int, component: str, frequency: str) -> str:
        return os.path.join(self.silc_root, "processed", f"{component}_r{realisation:04d}_f{frequency}.npy")

    def _ilc_alm_path(self, realisation: int, component: str) -> str:
        return os.path.join(self.silc_root, "EB_alms", f"{component}_r{realisation:04d}.npy")

    def _cmb_path(self, realisation: int) -> str:
        # The CMB is the same in every channel (same beam, CMB units) up to the numerical error of the processing
        # (below 1e-3 of the CMB), so the first channel is taken.
        return self._processed_path(realisation, "cmb", self.frequencies[0])

    def _load(self, path: str, what: str, step: str) -> np.ndarray:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Could not find the {what}: {path}\n"
                                    f"Run the polarisation SILC step '{step}' for this configuration first.")
        return np.load(path)

    def _eb_alm_of_map(self, path: str, what: str) -> np.ndarray:
        """E and B coefficients (healpy layout, shape (2, n_alm)) of a processed Q/U map, taken as the SILC wavelet
        step takes them (SamplingConverters.hp_polarisation_2_mw_map: hp.map2alm_spin at the lmax of the run)."""
        Q, U = self._load(path, what, "process")
        return np.asarray(hp.map2alm_spin([Q, U], spin=2, lmax=self.lmax))

    def _scalar_maps(self, alms) -> np.ndarray:
        """Scalar maps of healpy coefficients on the network grid: float64, shape (H, W, len(alms))."""
        maps = np.zeros((self.H, self.W, len(alms)), dtype=np.float64)
        for i, alm in enumerate(alms):
            flm = resize_flm(SamplingConverters.hp_alm_2_mw_alm(alm, self.lmax), self.grid_L)
            f = s2fft.inverse(flm, L=self.grid_L, sampling="mwss", method=self.method, reality=True)
            maps[:, :, i] = np.real(np.asarray(f))
        return maps

    # ---------------- input / target maps ----------------
    def create_residual_mwss_maps(self, realisation: int, component: str | None = None):
        """For a single realisation, create (or load) the network input, the target and the ILC maps.

        Parameters:
            realisation (int): The realisation number to process.
            component (str): SILC product to read instead of self.component.

        Returns:
            foreground_estimate (np.ndarray): E_c - E_ILC for every channel, then B_c - B_ILC, shape (H, W, 2 N_freq).
            ilc_residual (np.ndarray): (E_ILC - E_CMB, B_ILC - B_CMB), shape (H, W, 2).
            ilc_map_mwss (np.ndarray): (E_ILC, B_ILC), shape (H, W, 2) (to form the cleaned maps from the prediction).
        """
        component = self.component_of(realisation, component)
        paths = self._residual_paths(realisation, component)
        if self._residual_cache_ok(realisation, component):
            return np.load(paths["foreground_estimate"]), np.load(paths["ilc_residual"]), np.load(paths["ilc_mwss"])
        print(f"Creating polarisation residual maps for realisation {realisation}...")
        n_alm = hp.Alm.getsize(self.lmax)
        ilc = np.asarray(self._load(self._ilc_alm_path(realisation, component), "E/B coefficients of the ILC map", "synthesis"))
        if ilc.shape != (2, n_alm):
            raise ValueError(f"The ILC coefficients have shape {ilc.shape}, expected {(2, n_alm)} at lmax {self.lmax}: "
                             f"{self._ilc_alm_path(realisation, component)}")
        cmb = self._eb_alm_of_map(self._cmb_path(realisation), "processed CMB map")
        channels = [self._eb_alm_of_map(self._processed_path(realisation, component, frequency),
                                        f"processed {component} map at {frequency} GHz") for frequency in self.frequencies]
        # the differences are taken on the coefficients and the transforms run in double precision, as in CMBFreeILC;
        # only the finished maps are cast to the ML precision
        with jax.experimental.enable_x64():
            foreground_estimate = self._scalar_maps([alm[0] - ilc[0] for alm in channels] + [alm[1] - ilc[1] for alm in channels])
            ilc_residual = self._scalar_maps([ilc[0] - cmb[0], ilc[1] - cmb[1]])
            ilc_map_mwss = self._scalar_maps([ilc[0], ilc[1]])
        foreground_estimate = foreground_estimate.astype(self.dtype)
        ilc_residual = ilc_residual.astype(self.dtype)
        ilc_map_mwss = ilc_map_mwss.astype(self.dtype)
        os.makedirs(os.path.dirname(paths["foreground_estimate"]), exist_ok=True)  # ML/maps is created on first write
        np.save(paths["ilc_mwss"], ilc_map_mwss)
        np.save(paths["foreground_estimate"], foreground_estimate)
        np.save(paths["ilc_residual"], ilc_residual)
        return foreground_estimate, ilc_residual, ilc_map_mwss

    def _residual_paths(self, realisation: int, component: str | None = None) -> dict:
        """Paths of the cached network input (foreground_estimate), target (ilc_residual) and ILC maps (ilc_mwss).
        The run folder holds the SILC configuration; the names add the grid and the precision of the maps."""
        component = self.component_of(realisation, component)
        maps = os.path.join(self.silc_root, "ML", "maps")
        tag = f"r{realisation:04d}_L{self.grid_L}_float{self.precision}.npy"
        return {"foreground_estimate": os.path.join(maps, f"foreground_estimate_{component}_{tag}"),
                "ilc_residual": os.path.join(maps, f"ilc_residual_from-{component}_{tag}"),
                "ilc_mwss": os.path.join(maps, f"ilc_mwss_from-{component}_{tag}")}

    def _residual_inputs(self, realisation: int, component: str | None = None) -> list:
        """Files the cached maps are built from: the ILC coefficients, the channel maps and the CMB map."""
        component = self.component_of(realisation, component)
        return ([self._ilc_alm_path(realisation, component)]
                + [self._processed_path(realisation, component, frequency) for frequency in self.frequencies]
                + [self._cmb_path(realisation)])

    # ---------------- normalisation ----------------
    def _stats_of(self, x):
        """Mean and std of the signed-log values, per channel, of the kind of map x is: the target (2 channels) or the
        input (2 N_freq channels). Fitted on the training split on first use, as in CMBFreeILC.transform."""
        if not hasattr(self, "_cached_stats"):
            stats = self.load_normalization_stats()
            if stats is None:
                stats = self.find_dataset_mean_std(indices=self._split_indices()[0])
            self._cached_stats = stats
        (self.signed_log_F_mean, self.signed_log_R_mean, self.signed_log_F_std, self.signed_log_R_std) = self._cached_stats
        if x.shape[-1] == self.n_channels_out:
            return self.signed_log_R_mean, self.signed_log_R_std
        if x.shape[-1] == self.n_channels_in:
            return self.signed_log_F_mean, self.signed_log_F_std
        raise ValueError(f"Expected {self.n_channels_in} (input) or {self.n_channels_out} (target) channels, got {x.shape[-1]}.")

    def transform(self, x):
        """Signed-log transform followed by z-score normalisation (per channel)."""
        mean, std = self._stats_of(x)
        return (self.signed_log_transform(x) - mean) / std

    def inverse_transform(self, z):
        """Invert the data transform (reverse the z-score normalisation, then the signed-log transform)."""
        mean, std = self._stats_of(z)
        return self.inverse_signed_log_transform(z * std + mean)

    def normalization_stats_path(self) -> str:
        """Path of the train-split normalisation statistics, in the model run folder <silc_root>/ML/models/<run_id>/."""
        if not self.run_id:
            raise ValueError("run_id is required to locate the normalization statistics (ML/models/<run_id>/norm_stats_*.npz).")
        n_train = len(self._split_indices()[0])
        return os.path.join(self.silc_root, "ML", "models", self.run_id,
                            f"norm_stats_{self.stats_component}_L{self.grid_L}_ntrain{n_train}.npz")

    # ---------------- dataset ----------------
    def _make_dataset(self, indices, random, drop_remainder: bool, shuffle: bool = False):
        """CMBFreeILC._make_dataset with the channel numbers of this handler: (H, W, 2 N_freq) and (H, W, 2)."""
        tf_dtype = tf.float64 if self.precision == 64 else tf.float32
        signature = (tf.TensorSpec((self.H, self.W, self.n_channels_in), tf_dtype),
                     tf.TensorSpec((self.H, self.W, self.n_channels_out), tf_dtype))
        ds = tf.data.Dataset.from_generator(lambda: self._data_generator(indices, random=random, shuffle=shuffle),
                                            output_signature=signature)
        ds = ds.batch(self.batch_size, drop_remainder=drop_remainder)
        if self.prefetch:
            ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds

    def load_mask_hp(self) -> np.ndarray:
        raise NotImplementedError("The polarisation ML does not support masks yet.")
