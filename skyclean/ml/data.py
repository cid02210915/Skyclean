# Contributed by Qixing Deng

import os
import sys
import glob
import numpy as np
import healpy as hp 
import matplotlib.pyplot as plt
from s2fft.sampling import s2_samples
from s2fft.utils import quadrature

from skyclean.silc import utils, HPTools, MWTools, SamplingConverters, FileTemplates
from skyclean.silc.utils import ilc_mode, normalise_deproject, PYSM_SET, pysm_set
from skyclean.silc.file_templates import register_pixel_ps_component_template, register_mixture_component_template
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # Reduce TF/XLA log noise.

import tensorflow as tf
tf.config.set_visible_devices([], "GPU")

import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", False)  # single precision by default; CMBFreeILC(precision=64) switches to double

class CMBFreeILC(): 
    def __init__(self, extract_comp: str, component: str, frequencies: list, realisations: int, lmax: int = 1024, N_directions: int = 1, lam: float = 2.0, 
                 nsamp: int = 1200, deproject: list | None = None,
                 pcilc_eps: float | None = None, 
                 batch_size: int = 32, split: list = [0.8, 0.1, 0.1], directory: str = "data/", random: bool = False,
                 prefetch: bool = False, produce_residuals: bool = True, stats_component: str | None = None,
                 run_id: str | None = None, frozen_stats: bool = False, mask_index: int | None = None,
                 residual_mask: int | None = None, precision: int = 32,
                 shuffle: bool = False, shuffle_seed: int = 0):
        """
        Parameters:
            extract_comp (str): Component to be extracted. e.g. "cmb"
            component (str): Maps with components before going to silc. e.g. "cfn", "cfne", "cfne_circ", or a mixture
                tag such as "cfn-a1-d1-f1-s1". A mixed training set is a "+"-joined tag, e.g.
                "cfn-dust-ff-spindust-sync+cfn-a1-d1-f1-s1": the realisations are divided into equal consecutive blocks,
                one per part in the order of the tag (realisations=200: r0-99 from the first, r100-199 from the second),
                and the train/validation/test split is applied inside every block (80/10/10 of each half).
            frequencies (list): List of frequency channels for the maps.
            realisations (int): Number of realisations to process.
            lmax (int): The maximum multipole for the wavelet transform.    
            N_directions (int): Number of directions for the wavelet transform.
            lam (float): The lambda parameter for the wavelet transform.
            nsamp (int)
            deproject (list): Components deprojected by the constrained ILC whose outputs are read, e.g. ["tsz"];
                None/[] for the plain ILC. Selects the ilc_ / cilc-dp-<comp> files (see silc.utils.ilc_mode).
            batch_size (int): Size of the batches for training.
            split (list): List of train/validation/test split ratios.
            directory (str): Directory where data is stored / saved to.
            random (bool): Whether to create random maps for testing purposes. True/False.
            prefetch (bool): Whether to enable tf.data prefetch on the batched datasets.
            produce_residuals (bool): Whether to create the input/target maps for every realisation on construction.
                Pass False to run produce_residuals() explicitly later (the data-preparation step); Train does this.
            stats_component (str): Component whose train-split normalization statistics are applied. Defaults to
                component. A real-map instance (component="real") must pass the simulation product the model was
                trained on (e.g. "cfn") with the same realisations/split: statistics are never fitted on the real sky.
            run_id (str): Model run folder under ML/models where the normalization statistics are saved to / loaded
                from (next to the checkpoints). Required to save or load the statistics.
            frozen_stats (bool): The run's statistics must stay as the model saw them (resume / inference): if they
                are older than the input/target maps (SILC re-run) an error is raised instead of refitting them.
            mask_index (int): Mask returned by load_mask_hp / mask_hp: None = Planck 2018 common mask, 1..30 = that
                mask of <directory>/masks_fsky_078_to_099 (fsky from 0.78 to 0.99).
            residual_mask (int): Use ILC residual mask K instead: the K-th mask (1 = smallest fsky) of this SILC
                configuration in <directory>/residual_masks_80_20_binary. Not together with mask_index.
            precision (int): 32 (default) or 64, the floating-point precision of the whole ML side. Sets JAX's
                jax_enable_x64 accordingly, so the map conversions here and the network built afterwards agree.
                The HEALPix -> MW -> MWSS conversions of the (float64) SILC / CFN / CMB products always run in double
                precision; the finished input/target maps are stored in this precision and cached under names
                ending in _float32 / _float64.
            shuffle (bool): Reorder the training realisations at the start of every pass over the training set (one
                pass per epoch). Default False: ascending realisation order. The train/validation/test membership
                and the validation and test order never change.
            shuffle_seed (int): Seed of the shuffled orders, so a run can be repeated.
        """ 
        self.frequencies = frequencies
        self.n_channels_in = len(frequencies)
        self.realisations = realisations
        self.lmax = lmax
        self.N_directions = N_directions
        self.lam = lam
        self.batch_size = batch_size
        self.split = self._normalize_split(split)
        self.directory = directory
        self.component = component
        self.stats_component = stats_component or component
        self.run_id = (run_id or "").strip()
        self.extract_comp = extract_comp
        self.nsamp = nsamp
        self.random = random
        self.prefetch = prefetch
        self.shuffle = shuffle
        self.shuffle_seed = shuffle_seed
        self._shuffle_pass = 0  # passes over the training set started so far
        self.deproject = normalise_deproject(deproject, extract_comp)
        self.pcilc_eps = pcilc_eps
        self.frozen_stats = frozen_stats
        self.mask_index = mask_index
        self.residual_mask = residual_mask
        if precision not in (32, 64):
            raise ValueError(f"precision must be 32 or 64, got {precision!r}.")
        self.precision = int(precision)
        self.dtype = np.float64 if self.precision == 64 else np.float32
        jax.config.update("jax_enable_x64", self.precision == 64)
        # Must match the tag ProduceSILC wrote into the ILC filenames.
        self.mode = ilc_mode(deproject=self.deproject, pcilc_eps=pcilc_eps)

        self.a = 1E-5

        files = FileTemplates(directory)
        self.file_templates = files.file_templates
        self.components = str(self.component).split("+")  # the parts of a mixed tag "A+B"; [component] otherwise
        for part in self.components:
            register_pixel_ps_component_template(self.file_templates, files.output_directories, part)
            register_mixture_component_template(self.file_templates, files.output_directories, part)  # e.g. cfn-a1-d3-f1-s1
        self.download_templates = files.download_templates
        # data shapes
        self.H = lmax + 2
        self.W = 2 * (lmax + 1) # for MWSS sampling
        if produce_residuals:
            self.produce_residuals()  # Create residual maps for all realisations
        #self.signed_log_F_mean, self.signed_log_R_mean, self.signed_log_F_std, self.signed_log_R_std = self.find_dataset_mean_std()

    @property
    def grid_L(self) -> int:
        """Band-limit of the MWSS grid the input/target maps are stored on: H = grid_L + 1, W = 2 * grid_L."""
        return self.lmax + 1

    def component_of(self, realisation: int, component: str | None = None) -> str:
        """Product read for `realisation`: `component` (default self.component) or, for a mixed tag "A+B", the part
        whose block of realisations contains it (equal consecutive blocks in the order of the tag; the remainder of an
        uneven division and any index beyond the last block go to the last part)."""
        component = component or self.component
        parts = str(component).split("+")
        if len(parts) == 1:
            return component
        block = max(1, self.realisations // len(parts))
        return parts[min(int(realisation) // block, len(parts) - 1)]

    def _split_indices(self, PYSM_SPLIT_SEED = 0):  # fixed seed of the random train/validation/test split of the varied PySM set (cfn-pysm)
        """Return deterministic train/validation/test indices for the configured split. For a mixed tag "A+B" the
        split is applied inside every part's block of realisations, so each split holds the same share of every part.
        The realisations of the varied PySM set (cfn-pysm) are ordered by foreground model, so they are drawn at random
        instead of in order (fixed seed PYSM_SPLIT_SEED: every stage gets the same split); each split is returned in
        ascending realisation order."""
        n_parts = len(self.components)
        block = self.realisations // n_parts
        train, val, test = [], [], []
        for k in range(n_parts):
            idx = np.arange(k * block, (k + 1) * block if k < n_parts - 1 else self.realisations)
            name = self.components[k] if n_parts > 1 else self.stats_component  # the training product of this block
            if str(name).partition("-")[2] == PYSM_SET:  # varied PySM set (cfn-pysm)
                idx = np.random.default_rng(PYSM_SPLIT_SEED).permutation(idx)
            n_train = int(self.split[0] * len(idx))
            n_val = int(self.split[1] * len(idx))
            train.append(np.sort(idx[:n_train]))
            val.append(np.sort(idx[n_train:n_train + n_val]))
            test.append(np.sort(idx[n_train + n_val:]))
        return np.concatenate(train), np.concatenate(val), np.concatenate(test)

    def get_split_indices(self):
        """Expose the configured train/validation/test realisation IDs."""
        train_idx, val_idx, test_idx = self._split_indices()
        return {
            "train": train_idx.copy(),
            "val": val_idx.copy(),
            "test": test_idx.copy(),
        }

    def create_random_mwss_maps(self, realisation: int):
        """Generate and save random foreground and residual maps in MWSS sampling format for testing purposes.

        Parameters:
            realisation (int): The realisation number to process.

        Returns:
            foreground_estimate (np.ndarray): Random foreground estimate map of shape (H, W, N_freq).
            ilc_residual (np.ndarray): Random ILC residual map of shape (H, W, 1).
        """
        H, W, lmax, N = self.H, self.W, self.lmax, self.n_channels_in
        
        if os.path.exists(self.file_templates["test_foreground_estimate"].format(realisation=realisation, lmax=lmax, N_directions=self.N_directions)) and os.path.exists(self.file_templates["test_ilc_residual"].format(realisation=realisation, lmax=lmax, N_directions=self.N_directions)):
            #print(f"Loading existing random test maps for realisation {realisation}...")
            test_foreground_estimate = np.load(self.file_templates["test_foreground_estimate"].format(realisation=realisation, lmax=lmax, N_directions=self.N_directions))
            test_ilc_residual = np.load(self.file_templates["test_ilc_residual"].format(realisation=realisation, lmax=lmax, N_directions=self.N_directions))
        else:
            print(f"Creating random test maps for realisation {realisation}...")
            np.random.seed(realisation)
            test_foreground_estimate = np.random.randn(H, W, N).astype(np.float32)
            test_ilc_residual = np.random.randn(H, W, 1).astype(np.float32)
            # save the maps up to expected realisations 
            np.save(self.file_templates["test_foreground_estimate"].format(realisation=realisation, lmax=lmax, N_directions=self.N_directions), test_foreground_estimate)
            np.save(self.file_templates["test_ilc_residual"].format(realisation=realisation, lmax=lmax, N_directions=self.N_directions), test_ilc_residual)
        return test_foreground_estimate, test_ilc_residual
        
    
    def create_residual_mwss_maps(self, realisation: int, component: str | None = None): 
        """For a single realisation, create the ILC residual maps (CMB free) in MWSS sampling format. 

        Parameters:
            realisation (int): The realisation number to process.
            component (str): Input map product to read instead of self.component. Use "real" to build the
                model input from the observed Planck sky (processed_real maps + ilc_synth from-real): there is
                no truth CMB, so ilc_residual is returned as None and the normalisation still comes from
                self.component (the simulations the model was trained on).

        Returns:
            foreground_estimate (np.ndarray): F(i) = CFN(i) - ILC where i is the frequency component (hence have N_freq input channels) of shape (H, W, N_freq)
            ilc_residual (np.ndarray): ILC - CMB of shape (H, W, 1). 
            ilc_map_mwss (np.ndarray): ILC map in MWSS sampling, real, of shape (H, W) (useful for when applying the model).
        """
        H, W, lmax, lam = self.H, self.W, self.lmax, self.lam
        L = lmax + 1
        extract_comp, nsamp, mode = self.extract_comp, self.nsamp, self.mode
        component = self.component_of(realisation, component)
        has_truth = component != "real"  # the observed sky has no processed_cmb, so no ILC - CMB residual
        frequencies = '_'.join(self.frequencies)
        paths = self._residual_paths(realisation, component)
        if self._residual_cache_ok(realisation, component):
            foreground_estimate = np.load(paths["foreground_estimate"])
            ilc_residual = np.load(paths["ilc_residual"]) if has_truth else None
            ilc_map_mwss = np.real(np.load(paths["ilc_mwss"]))  # caches written before 2026-12-08 are complex (imaginary part zero)
        else:
            print(f"Creating residual maps for realisation {realisation}...")
            # The conversions always run in double precision, also for precision=32: s2fft.inverse in single
            # precision puts a ~1e-3 error on every map, which is 1% of ILC - CMB at lmax 511. The SILC / CFN / CMB
            # products are float64 on disk; the differences are taken in double and only the finished maps are cast
            # to the ML precision (self.dtype).
            with jax.experimental.enable_x64():
                # load ilc (already in MW sampling)
                ilc_synth_path = self._resolve_ilc_synth_path(realisation, frequencies, lam, component=component)
                ilc_map_mwss = np.asarray(SamplingConverters.mw_map_2_mwss_map(np.load(ilc_synth_path), L=L))
                # load cmb and convert to MW sampling (simulations only)
                if has_truth:
                    cmb_map_hp = hp.read_map(self.file_templates["processed_cmb"].format(realisation=realisation, lmax=lmax), dtype=np.float64)
                    cmb_map_mw = SamplingConverters.hp_map_2_mw_map(cmb_map_hp, lmax) # highly expensive? involves s2fft.forwards.
                    cmb_map_mwss = np.asarray(SamplingConverters.mw_map_2_mwss_map(cmb_map_mw, L=L))
                # load cfn maps across frequencies and convert to MW sampling
                # ("real" reads the processed_real maps, which have the same beam/unit treatment as a simulated CFN)
                input_key = "processed_real" if component == "real" else component
                cfn_maps_hp = [hp.read_map(self.file_templates[input_key].format(frequency=frequency, realisation=realisation, lmax=lmax), dtype=np.float64) for frequency in self.frequencies]
                cfn_maps_mw = [SamplingConverters.hp_map_2_mw_map(cfn_map_hp, lmax) for cfn_map_hp in cfn_maps_hp]
                cfn_maps_mwss = [np.asarray(SamplingConverters.mw_map_2_mwss_map(cfn_map_mw, L=L)) for cfn_map_mw in cfn_maps_mw]
            # create foreground estimate and ilc residual (double-precision differences, cast on assignment)
            foreground_estimate = np.zeros((H, W, self.n_channels_in), dtype=self.dtype)
            ilc_residual = np.zeros((H, W, 1), dtype=self.dtype) if has_truth else None
            for i, _ in enumerate(self.frequencies):
                foreground_estimate[:, :, i] = cfn_maps_mwss[i] - ilc_map_mwss
                if has_truth:
                    ilc_residual[:, :, 0] = ilc_map_mwss - cmb_map_mwss
            # stored real like the input and target: the MW -> MWSS resampling returns complex with a zero imaginary part
            ilc_map_mwss = np.real(ilc_map_mwss).astype(self.dtype)
            # save the maps (overwrites a stale cache)
            np.save(paths["ilc_mwss"], ilc_map_mwss)
            np.save(paths["foreground_estimate"], foreground_estimate)
            if has_truth:
                np.save(paths["ilc_residual"], ilc_residual)
        return foreground_estimate, ilc_residual, ilc_map_mwss

    def _ilc_synth_path(self, realisation: int, frequencies: str, lam: float, component: str | None = None) -> str:
        """Path of the SILC ilc_synth map for this configuration and mode tag (may not exist)."""
        return self.file_templates["ilc_synth"].format(
            extract_comp=self.extract_comp, mode=self.mode, component=self.component_of(realisation, component),
            frequencies=frequencies, realisation=realisation, lmax=self.lmax,
            N_directions=self.N_directions, lam=lam, nsamp=self.nsamp,
        )

    def _resolve_ilc_synth_path(self, realisation: int, frequencies: str, lam: float, component: str | None = None):
        """Path of the SILC ilc_synth map; raises if it has not been produced for this mode/configuration."""
        path = self._ilc_synth_path(realisation, frequencies, lam, component)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Could not find the ilc_synth map for realisation {realisation}: {path}\n"
                f"Run the SILC pipeline (step_ilc) for this configuration (mode '{self.mode}') first."
            )
        return path

    def _residual_paths(self, realisation: int, component: str | None = None) -> dict:
        """Paths of the cached model input (foreground_estimate), target (ilc_residual) and ILC map (ilc_mwss)."""
        kw = dict(component=self.component_of(realisation, component), frequencies='_'.join(self.frequencies), realisation=realisation,
                  lmax=self.lmax, N_directions=self.N_directions, lam=self.lam, nsamp=self.nsamp, mode=self.mode,
                  precision=self.precision)
        # the templates end in _float{precision}: the precision the maps are stored in. Untagged files are the older (with inprecise s2fft transform)
        return {key: self.file_templates[key].format(**kw) for key in ("foreground_estimate", "ilc_residual", "ilc_mwss")}

    def _residual_inputs(self, realisation: int, component: str | None = None) -> list:
        """Files the cached maps are built from: the ilc_synth map, the input frequency maps and (simulations) processed_cmb."""
        component = self.component_of(realisation, component)
        lmax = self.lmax
        input_key = "processed_real" if component == "real" else component
        inputs = [self._ilc_synth_path(realisation, '_'.join(self.frequencies), self.lam, component)]
        inputs += [self.file_templates[input_key].format(frequency=frequency, realisation=realisation, lmax=lmax) for frequency in self.frequencies]
        if component != "real":
            inputs.append(self.file_templates["processed_cmb"].format(realisation=realisation, lmax=lmax))
        return inputs

    def _residual_cache_ok(self, realisation: int, component: str | None = None) -> bool:
        """True when the cached maps exist and none of their inputs (SILC re-run, reprocessed maps) is newer."""
        component = self.component_of(realisation, component)
        paths = self._residual_paths(realisation, component)
        needed = [paths["foreground_estimate"], paths["ilc_mwss"]] + ([paths["ilc_residual"]] if component != "real" else [])
        if not all(os.path.exists(p) for p in needed):
            return False
        cached = min(os.path.getmtime(p) for p in needed)
        newer = [p for p in self._residual_inputs(realisation, component) if os.path.exists(p) and os.path.getmtime(p) > cached]
        if newer:
            print(f"[Data] Cached input/target maps for realisation {realisation} are older than {newer[0]}; regenerating.")
            return False
        return True

    def signed_log_transform(self, x: tf.Tensor):
        return jnp.sign(x) * jnp.log1p(jnp.abs(x) / self.a)

    def transform(self, x: tf.Tensor):
        """ Apply a signed-log transform followed by z-score normalization.

        Parameters:
            x (tf.Tensor): Input tensor.
        Returns:
            tf.Tensor: Transformed and normalized tensor.
        """
        if not hasattr(self, "_cached_stats"):
            stats = self.load_normalization_stats()
            if stats is None:
                train_idx, _, _ = self._split_indices()
                stats = self.find_dataset_mean_std(indices=train_idx)
            self._cached_stats = stats
        (self.signed_log_F_mean,
         self.signed_log_R_mean,
         self.signed_log_F_std,
         self.signed_log_R_std) = self._cached_stats
        # Apply signed-log transform
        signed_log_x = self.signed_log_transform(x)
        
        # determine whether input is F or R by checking number of channels.
        if x.shape[-1] == 1:  
            signed_log_mean = self.signed_log_R_mean
            signed_log_std = self.signed_log_R_std
        else:  # Multiple channels input
            signed_log_mean = self.signed_log_F_mean
            signed_log_std = self.signed_log_F_std
    
        return (signed_log_x - signed_log_mean) / signed_log_std
    
    def inverse_signed_log_transform(self, y: tf.Tensor):
        """Inverse of the signed-log transform.
        
        Parameters:
            y (tf.Tensor): Signed-log transformed tensor.
        Returns:
            tf.Tensor: Original tensor.
        """
        return jnp.sign(y) * self.a * jnp.expm1(jnp.abs(y))

    def inverse_transform(self, z: tf.Tensor):
        """Invert the data transform (reverse z-score normalization then reverse signed-log transform).
        
        Parameters:
            z (tf.Tensor): Normalized transformed tensor.  
        Returns:
            tf.Tensor: Original tensor.
        """
        # Determine whether input is F or R by checking number of channels
        if z.shape[-1] == 1:  
            signed_log_mean = self.signed_log_R_mean
            signed_log_std = self.signed_log_R_std
        else:  # Multiple channels input
            signed_log_mean = self.signed_log_F_mean
            signed_log_std = self.signed_log_F_std

        # Reverse z-score normalization
        y = z * signed_log_std + signed_log_mean
        
        # Reverse signed-log transform
        return self.inverse_signed_log_transform(y)
    
    def _data_generator(self, indices, random, shuffle: bool = False):
        """Define a data generator for lazy loading of data.
        
        Parameters:
            indices (list): List of realisation indices to process.
            shuffle (bool): Go through the indices in a new random order on every call (seeded: shuffle_seed + pass number).
        """
        if shuffle:
            indices = np.random.default_rng([self.shuffle_seed, self._shuffle_pass]).permutation(indices)
            self._shuffle_pass += 1
            self._train_order = indices  # order of the pass in progress (only the training set is shuffled)
        for realisation in indices:
            if random:
                F, R = self.create_random_mwss_maps(realisation)
                yield F.astype(self.dtype), R.astype(self.dtype)
            else:
                F, R, _ = self.create_residual_mwss_maps(realisation)
                # Apply signed-log transform + z-score normalization + cast
                F = self.transform(F).astype(self.dtype)
                R = self.transform(R).astype(self.dtype)
                yield F, R

    def _make_dataset(self, indices, random, drop_remainder: bool, shuffle: bool = False):
        """Build a tf.data.Dataset from a data generator.
        This creates a lazy-loading dataset that processes only the specified indices when requested.
        
        Parameters:
            indices (list): List of realisation indices to process.
        
        Returns:
            tf.data.Dataset: A tf dataset containing the processed data.
        """
        tf_dtype = tf.float64 if self.precision == 64 else tf.float32
        signature = (
            tf.TensorSpec((self.H, self.W, len(self.frequencies)), tf_dtype),
            tf.TensorSpec((self.H, self.W, 1), tf_dtype),
        ) # tell the generator the type of data it will yield
        ds = tf.data.Dataset.from_generator(
            lambda: self._data_generator(indices, random=random, shuffle=shuffle),
            output_signature=signature
        )
        ds = ds.batch(self.batch_size, drop_remainder=drop_remainder)
        if getattr(self, "prefetch", False):
            ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds

    def produce_residuals(self):
        """Produce and save the residual maps for all realisations."""
        for realisation in range(self.realisations):
            if self.random == False:
                self.create_residual_mwss_maps(realisation)
            else:
                self.create_random_mwss_maps(realisation)

    @staticmethod
    def _normalize_split(split):
        """Normalize split ratios to (train, validation, test)."""
        if len(split) == 2:
            train_ratio, remaining_ratio = split
            validation_ratio = remaining_ratio / 2.0
            test_ratio = remaining_ratio / 2.0
            split = [train_ratio, validation_ratio, test_ratio]
        elif len(split) != 3:
            raise ValueError(f"split must have 2 or 3 values, got {split}.")

        split = np.asarray(split, dtype=float)
        if np.any(split < 0):
            raise ValueError(f"split values must be non-negative, got {split.tolist()}.")
        total = float(np.sum(split))
        if not np.isclose(total, 1.0):
            raise ValueError(f"split must sum to 1.0, got {split.tolist()} (sum={total}).")
        return split.tolist()

    def prepare_data(self):
        """Split indices and return train/validation/test generators.
        
        Returns:
            tuple: Training, validation, and test datasets plus their sizes.
        NOTE: It is recommended to run produce_residuals before running this in the training code.
        """
        random = self.random
        train_idx, val_idx, test_idx = self._split_indices()

        # Freeze normalization on the training split only, then reuse it for all splits.
        if not random:
            stats = self.load_normalization_stats()
            self._cached_stats = stats if stats is not None else self.find_dataset_mean_std(indices=train_idx)

        # TODO: k-fold cross-validation is better.
        train_ds = self._make_dataset(train_idx, random, drop_remainder=True, shuffle=self.shuffle)  # only the training order is shuffled
        drop_remainder_val = len(val_idx) >= self.batch_size
        if not drop_remainder_val:
            print(f"[WARN] Validation set size ({len(val_idx)}) < batch_size ({self.batch_size}); "
                  "using drop_remainder=False for validation dataset.")
        val_ds = self._make_dataset(val_idx, random, drop_remainder=drop_remainder_val)

        drop_remainder_test = len(test_idx) >= self.batch_size
        if not drop_remainder_test:
            print(f"[WARN] Test set size ({len(test_idx)}) < batch_size ({self.batch_size}); "
                  "using drop_remainder=False for test dataset.")
        test_ds = self._make_dataset(test_idx, random, drop_remainder=drop_remainder_test)
        print("Data generators prepared. Train size:", len(train_idx), "Validation size:", len(val_idx), "Test size:", len(test_idx))
        return train_ds, val_ds, test_ds, len(train_idx), len(val_idx), len(test_idx), drop_remainder_val, drop_remainder_test

    def find_dataset_mean_std(self, indices=None): 
        """Compute normalization statistics for a chosen subset of realizations.
        
        Returns:
            tuple: A tuple containing 4 numpy arrays: (F_mean, R_mean, F_std, R_std).
            F_mean, F_std (np.ndarray) have shape (num_channels,).
            R_mean, R_std (np.ndarray) have shape (1,).
        """
        if self.component == "real":
            raise ValueError(
                "Normalization statistics must be fitted on the simulations the model was trained on, not on the "
                "observed sky. Construct CMBFreeILC(component='real', stats_component='cfn', ...) with the training "
                "realisations/split and prepare the statistics on the 'cfn' instance first."
            )
        if indices is None:
            if hasattr(self, "_cached_stats"):
                return self._cached_stats
            indices, _, _ = self._split_indices()

        indices = np.asarray(indices, dtype=int)
        if indices.size == 0:
            raise ValueError("Cannot compute normalization statistics from an empty split.")

        F_mean_sum = np.zeros(self.n_channels_in, dtype=np.float64) #per channel mean
        R_mean_sum = 0 # only one output channel
        F_std_sum = np.zeros(self.n_channels_in, dtype=np.float64) #per channel std
        R_std_sum = 0 # only one output channel

        # TODO: normalisation statistics are fitted full-sky, also for masked runs. The signed-log z-score is nearly
        # linear inside the mask, so this is a scaling rather than a bias, but fitting the statistics in-mask (weights =
        # area weights x mask, as for the pixel loss) would be cleaner for masked runs.
        # area weights of the MWSS rings, (H, 1, 1) so they broadcast over (H, W, C): a plain pixel mean over the
        # equiangular grid over-counts the polar rows (same weighting as the pixel loss in train.py and the MSE in inference.py)
        w = np.asarray(quadrature.quad_weights(self.grid_L, sampling="mwss"), dtype=np.float64)[:, None, None]
        w_sum = float(np.sum(w) * self.W)

        # fit normalization on the training set only, then reuse for val and test.
        # TODO (masked ML): these statistics are full-sky, masked pixels included. The --masked option only enters the
        # training loss/accuracy and the evaluation metrics, not the data handler, so masked and unmasked runs share the
        # same norm_stats file and the Galactic plane inflates the per-channel std. To fit on unmasked pixels only,
        # multiply w by the MWSS mask here (and key normalization_stats_path on the mask so the two are not overwritten).
        for realisation in indices:
            F, R, _ = self.create_residual_mwss_maps(realisation) # load maps
            signed_log_F = np.asarray(self.signed_log_transform(F), dtype=np.float64)
            signed_log_R = np.asarray(self.signed_log_transform(R), dtype=np.float64)
            # plain (unweighted) pixel statistics, replaced by the area-weighted ones below
            # F_mean_sum += np.mean(signed_log_F, axis=(0, 1))  # Sum over H and W
            # R_mean_sum += np.mean(signed_log_R, axis = (0, 1))
            # F_std_sum += np.std(signed_log_F, axis=(0, 1))  # Sum over H and W
            # R_std_sum += np.std(signed_log_R, axis = (0, 1))
            F_mean = np.sum(w * signed_log_F, axis=(0, 1)) / w_sum  # weighted mean over H and W, per channel
            R_mean = np.sum(w * signed_log_R, axis=(0, 1)) / w_sum
            F_mean_sum += F_mean
            R_mean_sum += R_mean
            F_std_sum += np.sqrt(np.sum(w * (signed_log_F - F_mean) ** 2, axis=(0, 1)) / w_sum)  # weighted std
            R_std_sum += np.sqrt(np.sum(w * (signed_log_R - R_mean) ** 2, axis=(0, 1)) / w_sum)

        n_stats = float(indices.size)
        signed_log_F_mean = F_mean_sum / n_stats
        signed_log_R_mean = R_mean_sum / n_stats
        signed_log_F_std = F_std_sum / n_stats
        signed_log_R_std = R_std_sum / n_stats

        stats = (signed_log_F_mean, signed_log_R_mean, signed_log_F_std, signed_log_R_std)
        if np.array_equal(indices, self._split_indices()[0]):
            self._cached_stats = stats
            print(f"Saved normalization statistics to: {self.save_normalization_stats(stats, indices)}")
        return stats

    def normalization_stats_path(self) -> str:
        """Path of the train-split normalization statistics of stats_component for this data configuration,
        under the model run folder ML/models/<run_id>/."""
        if not self.run_id:
            raise ValueError("run_id is required to locate the normalization statistics (ML/models/<run_id>/norm_stats_*.npz).")
        n_train = len(self._split_indices()[0])
        return self.file_templates["ml_norm_stats"].format(run_id=self.run_id, component=self.stats_component, frequencies='_'.join(self.frequencies), lmax=self.lmax, N_directions=self.N_directions, lam=self.lam, nsamp=self.nsamp, mode=self.mode, n_train=n_train)

    def save_normalization_stats(self, stats, train_idx) -> str:
        """Persist (F_mean, R_mean, F_std, R_std) with the training indices they were fitted on. Returns the path."""
        signed_log_F_mean, signed_log_R_mean, signed_log_F_std, signed_log_R_std = stats
        path = self.normalization_stats_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, signed_log_F_mean=np.asarray(signed_log_F_mean, dtype=np.float64), signed_log_R_mean=np.asarray(signed_log_R_mean, dtype=np.float64),
                 signed_log_F_std=np.asarray(signed_log_F_std, dtype=np.float64), signed_log_R_std=np.asarray(signed_log_R_std, dtype=np.float64),
                 train_indices=np.asarray(train_idx, dtype=int), a=np.float64(self.a))
        self.save_pysm_split(os.path.splitext(path)[0] + "_split.csv")
        return path

    def save_pysm_split(self, path: str) -> None:
        """Varied PySM set (cfn-pysm) only: write the realisations of every split with their foreground set
        (utils.pysm_set) to a csv next to the normalization statistics fitted on that training split."""
        names = [self.stats_component] if len(self.components) == 1 else self.components
        if not any(str(name).partition("-")[2] == PYSM_SET for name in names):
            return
        rows = ["split,realisation,component,a,f,s,d,dust_realisation"]
        for split, indices in self.get_split_indices().items():
            for realisation in indices:
                component = self.component_of(int(realisation), "+".join(names))
                models = [""] * 5
                if component.partition("-")[2] == PYSM_SET:
                    keys, dust_realisation = pysm_set(int(realisation))
                    models = [key[len("pysm_"):] for key in keys] + [f"r{dust_realisation:05d}"]
                rows.append(",".join([split, str(int(realisation)), component] + models))
        with open(path, "w") as f:
            f.write("\n".join(rows) + "\n")
        print(f"Saved the train/validation/test realisations and their PySM foreground sets to: {path}")

    def _stale_stats_source(self, stats_path: str) -> str | None:
        """A train-split input/target map of stats_component newer than the saved statistics, or None."""
        stats_mtime = os.path.getmtime(stats_path)
        for realisation in self._split_indices()[0]:
            paths = self._residual_paths(int(realisation), self.stats_component)
            for p in (paths["foreground_estimate"], paths["ilc_residual"]):
                if os.path.exists(p) and os.path.getmtime(p) > stats_mtime:
                    return p
        return None

    def load_normalization_stats(self):
        """Load the persisted train-split statistics of stats_component, or None if they have not been fitted yet
        or are older than the maps they describe (then they are refitted; with frozen_stats this is an error)."""
        path = self.normalization_stats_path()
        if not os.path.exists(path):
            return None
        stale = self._stale_stats_source(path)
        if stale is not None:
            msg = f"normalization statistics {path} are older than the input/target map {stale}"
            if self.frozen_stats:
                raise RuntimeError(
                    f"[Data] {msg}: the model of run '{self.run_id}' was trained on earlier SILC outputs. "
                    "Train a new run_id on the current maps (or restore the earlier SILC outputs)."
                )
            print(f"[Data] {msg}; refitting on the training split.")
            return None
        with np.load(path) as f:
            if "train_indices" in f and not np.array_equal(f["train_indices"], self._split_indices()[0]):
                msg = f"normalization statistics {path} were fitted on a different training split"
                if self.frozen_stats:
                    raise RuntimeError(f"[Data] {msg} than the one of this configuration (--realisations / --split).")
                print(f"[Data] {msg}; refitting on the training split.")
                return None
            return (f["signed_log_F_mean"], f["signed_log_R_mean"], f["signed_log_F_std"], f["signed_log_R_std"])

    def missing_residual_realisations(self) -> list:
        """Realisation IDs whose input/target maps are not on disk yet or are older than their SILC inputs. Empty for
        a real-map instance: the single observed sky is checked when it is read (create_residual_mwss_maps with
        component='real')."""
        if self.component == "real":
            return []
        lmax = self.lmax
        missing = []
        for realisation in range(self.realisations):
            if self.random:
                exists = os.path.exists(self.file_templates["test_foreground_estimate"].format(realisation=realisation, lmax=lmax, N_directions=self.N_directions)) and os.path.exists(self.file_templates["test_ilc_residual"].format(realisation=realisation, lmax=lmax, N_directions=self.N_directions))
            else:
                exists = self._residual_cache_ok(realisation)
            if not exists:
                missing.append(realisation)
        return missing

    def unprepared_reasons(self) -> list:
        """Why the inputs are not ready (empty once the maps exist and the statistics of stats_component are saved)."""
        reasons = []
        missing = self.missing_residual_realisations()
        if missing:
            reasons.append(f"{len(missing)} of {self.realisations} realisations have no cached input/target maps (first missing: realisation {missing[0]})")
        if not self.random and self.load_normalization_stats() is None:
            reasons.append(f"no normalization statistics for '{self.stats_component}' at {self.normalization_stats_path()}"
                           + (" (fit them on the simulation instance first)" if self.component == "real" else ""))
        return reasons
    

    # ---------------- mask ----------------
    # A mask is a pixel-domain weight (1 = observed, 0 = masked), not a band-limited sky signal. It is therefore
    # resampled onto the MW / MWSS grids in pixel space (bilinear interpolation of the pixel-averaged HEALPix
    # mask), not through a beam + harmonic transform, which rings and gives weights outside [0, 1].

    def load_mask_hp(self) -> np.ndarray:
        """Load the binary mask (Galactic coordinates): the Planck 2018 common CMB intensity mask (NSIDE 2048,
        fsky~0.78), with mask_index = 1..30 that mask of masks_fsky_078_to_099 (NSIDE 256, fsky 0.78 -> 0.99), or with
        residual_mask = K the K-th ILC residual mask (increasing fsky) of this SILC configuration (NSIDE 256, RING)."""
        if self.residual_mask is not None:
            pattern = self.file_templates["mask_residual"].format(
                mode=self.mode, extract_comp=self.extract_comp, component=self.stats_component,
                frequencies='_'.join(self.frequencies), lmax=self.lmax, N_directions=self.N_directions, lam=self.lam,
                nsamp=self.nsamp)
            paths = sorted(glob.glob(pattern))  # the fsky tags have the same width, so this is increasing fsky
            if not 1 <= int(self.residual_mask) <= len(paths):
                raise FileNotFoundError(f"ILC residual mask {self.residual_mask} requested, but {len(paths)} mask file(s) match {pattern}")
            path = paths[int(self.residual_mask) - 1]
            mask = np.load(path).astype(np.float64)
            print(f"ILC residual mask {int(self.residual_mask):02d} of {len(paths)} loaded from {path} (fsky={mask.mean():.4f}).")
            return mask
        if self.mask_index is not None:
            pattern = self.file_templates["mask_fsky"].format(index=int(self.mask_index))
            paths = glob.glob(pattern)
            if len(paths) != 1:
                raise FileNotFoundError(f"Expected one mask file for mask index {self.mask_index}, found {len(paths)}: {pattern}")
            mask = hp.read_map(paths[0], dtype=np.float64)
            print(f"Mask {int(self.mask_index):02d} loaded from {paths[0]} (fsky={mask.mean():.4f}).")
            return mask
        mask_path = self.file_templates["mask"]
        if not os.path.exists(mask_path):
            import urllib.request
            url = self.download_templates["mask"]
            os.makedirs(os.path.dirname(mask_path) or ".", exist_ok=True)
            print(f"Downloading mask from {url} ...")
            urllib.request.urlretrieve(url, mask_path)
        mask = hp.read_map(mask_path, dtype=np.float64)
        print(f"Mask loaded from {mask_path} (fsky={mask.mean():.4f}).")
        return mask
        # Previous mask: Planck 2015 HFI Galactic-plane masks HFI_Mask_GalPlane-apo{apodization}_2048_R2.00.fits,
        # one field per retained sky fraction, selected with load_mask_hp(fsky, apodization):
        # get_index = {0.2: 0, 0.4: 1, 0.6: 2, 0.7: 3, 0.8: 4, 0.9: 5, 0.97: 6, 0.99: 7}  # GAL020 .. GAL099
        # mask = hp.read_map(self.file_templates["mask"].format(apodization=apodization), field=get_index[fsky])

    def mask_hp(self, apodisation_deg: float = 2.0) -> np.ndarray:
        """Mask at the HEALPix NSIDE used for this lmax, apodised: 0 in the masked region, rising smoothly to 1 over
        ~apodisation_deg inside the observed sky: Gaussian smoothing S of the pixel-averaged binary mask, mapped to
        2S-1 (0 at the binary edge, 1 about one apodisation scale inside), clipped to [0, 1] and capped by the binary
        mask so holes stay masked. 0 keeps the binary mask. Computed once per instance and apodisation (cached)."""
        cache = self.__dict__.setdefault("_mask_hp", {})
        if apodisation_deg not in cache:
            nside = HPTools.get_nside_from_lmax(self.lmax)
            mask = hp.ud_grade(self.load_mask_hp(), nside_out=nside)  # pixel average, no harmonic step
            if apodisation_deg > 0:
                smooth = hp.smoothing(mask, fwhm=np.radians(apodisation_deg))
                mask = np.minimum(np.clip(2.0 * smooth - 1.0, 0.0, 1.0), mask)
                print(f"Mask apodised over {apodisation_deg} deg: fsky={mask.mean():.4f}, <M^2>={np.mean(mask**2):.4f}.")
            cache[apodisation_deg] = mask
        return cache[apodisation_deg]
