# skyclean/ml/inference_wavelet.py
"""
Inference of the wavelet NN pathway (wavelet_nn_plan.md): one network per wavelet block.

    predict     W^ML_s = W^ILC_s - NN_s(X_s)                 -> ml_wavelet_coeffs (format of trimmed_maps)
    synthesise  T^ML = S[{W^ML_s}]  (the SILC synthesis)     -> cleaned CMB map (MW sampling)
    evaluate    figure and alm of the saved map              (Inference.predict_and_visualise_real_sky)
"""
import os

import numpy as np
import jax.numpy as jnp
import s2fft
from flax import nnx, serialization

from skyclean.silc import SamplingConverters
from skyclean.silc.file_templates import FileTemplates, register_pixel_ps_component_template, register_mixture_component_template
from skyclean.silc.map_tools import MWTools
from skyclean.silc.utils import ilc_mode
from .data_wavelet import CMBFreeILCWavelet, double_precision, nn_grid_to_mw, wavelet_blocks
from .inference import Inference
from .model import S2_UNET
from .train import cast_like, resolve_checkpoint_target, resolve_filter_type

ML_TAG = "ml-wavelet"  # the {ml} tag of the cleaned map of this pathway (utils.ml_tag gives the map-level tags)


class InferenceWavelet(Inference):
    """
    Inference with the networks of all wavelet blocks of a run (simulations, N_directions = 1, double precision).

    Holds one data handler (self.handlers[s]) and one model (self.models[s]) per block s; self.data_handler is the
    handler of block 0, which the inherited evaluation code uses for the split and the component of a realisation.
    The models are read from ML_wavelet/models/<run_id>/scale_<s>/: the latest checkpoint of every block, or epoch
    `checkpoint_epoch` of every block. The outputs go to
    ML_wavelet/cmb_prediction/<run_id>/checkpoint_<e0>-...-<eJ>/ (the checkpoint epochs of blocks 0..J).
    """

    def __init__(self, extract_comp, component, frequencies, realisations, lmax, N_directions=1, lam=2.0, chs=None,
                 directory="data/", seed=0, rn: int = 30, batch_size: int = 32, epochs: int = 120,
                 learning_rate: float = 1e-3, momentum: float = 0.9, nsamp: int = 1200, deproject: list | None = None,
                 pcilc_eps: float | None = None, run_id: str | None = None, filter_type: str | None = "auto",
                 split: list | None = None, checkpoint_epoch: int | None = None):
        """The arguments of Inference without the mask, precision and model_path ones, plus
        checkpoint_epoch: use this epoch of every block instead of each block's latest checkpoint.

        Inference.__init__ is not called: it builds the map-level data handler, which would produce the map-level
        input/target maps of every realisation. The attributes the inherited methods read are set here instead."""
        if N_directions != 1:
            raise ValueError(f"The wavelet NN pathway supports N_directions = 1 only, got {N_directions}.")
        self.extract_comp = extract_comp
        self.component = component
        self.frequencies = frequencies
        self.realisations = realisations
        self.lmax = lmax
        self.N_directions = N_directions
        self.lam = lam
        self.chs = chs if chs is not None else [512, 256, 128, 64]
        self.filter_type = resolve_filter_type(filter_type, N_directions)
        self.directory = directory
        self.seed = seed
        self.model_path = None
        self.rn = rn
        self.batch = batch_size
        self.epochs = epochs
        self.lr = learning_rate
        self.momentum = momentum
        self.nsamp = nsamp
        self.deproject = deproject
        self.pcilc_eps = pcilc_eps
        self.mask_index = None
        self.residual_mask = None
        self.masked = False
        self.run_id = (run_id or "").strip()
        if not self.run_id:
            raise ValueError("run_id must be provided for inference outputs.")

        self.file_templates = FileTemplates(directory)
        for part in str(self.component).split("+"):  # every part of a mixed training tag "A+B"
            register_pixel_ps_component_template(self.file_templates.file_templates, self.file_templates.output_directories, part)
            register_mixture_component_template(self.file_templates.file_templates, self.file_templates.output_directories, part)
        self.model = None
        self.config = None
        self.loaded_checkpoint_path = None
        self.loaded_checkpoint_epoch = None

        self.n_levels = len(self.chs) - 1
        self.blocks = wavelet_blocks(int(self.lmax), self.n_levels)
        self.handlers = [
            CMBFreeILCWavelet(
                extract_comp=self.extract_comp, component=self.component, frequencies=self.frequencies,
                realisations=self.realisations, lmax=self.lmax, N_directions=self.N_directions, lam=self.lam,
                nsamp=self.nsamp, deproject=self.deproject, pcilc_eps=self.pcilc_eps, batch_size=1,
                directory=self.directory, run_id=self.run_id,
                frozen_stats=True,  # predictions must be de-normalised with the statistics the model was trained on
                scale=block.scale, n_levels=self.n_levels, produce_residuals=False,
                **({} if split is None else {"split": split}),
            )
            for block in self.blocks
        ]
        self.data_handler = self.handlers[0]
        self.checkpoint_epoch = checkpoint_epoch
        self.checkpoint_files = None   # one checkpoint file per block
        self.checkpoint_epochs = None  # its epoch
        self.models = {}               # scale -> model

    # ---------------- checkpoints and models ----------------
    def block_model_dir(self, scale: int) -> str:
        """Run folder of block `scale`: ML_wavelet/models/<run_id>/scale_<s>."""
        models = self.file_templates.wavelet_ml_directories["ml_wavelet_models"]
        return os.path.join(models, self.run_id, f"scale_{int(scale)}")

    def resolve_checkpoints(self) -> list[int]:
        """Locate the checkpoint of every block (all blocks: their epochs name the output folder). Returns the epochs."""
        if self.checkpoint_epochs is None:
            files, epochs = [], []
            for block in self.blocks:
                run_dir = self.block_model_dir(block.scale)
                try:
                    _, ckpt_file, epoch = resolve_checkpoint_target(run_dir, epoch=self.checkpoint_epoch)
                except FileNotFoundError as e:
                    raise FileNotFoundError(
                        f"No checkpoint for block s{block.scale} of run '{self.run_id}' ({e}). Every block needs a "
                        f"trained network: --mode train --scales {block.scale}.") from e
                files.append(str(ckpt_file))
                epochs.append(int(epoch))
            self.checkpoint_files, self.checkpoint_epochs = files, epochs
        return self.checkpoint_epochs

    @property
    def checkpoint_tag(self) -> str:
        """The checkpoint epochs of blocks 0..J joined by '-', e.g. 300-300-212-187-300."""
        return "-".join(str(e) for e in self.resolve_checkpoints())

    def load_model(self, force_load=False, scales=None):
        """Build S2_UNET on the network grid of every block in `scales` (default: all) and load its checkpoint.
        Returns {scale: model}."""
        self.resolve_checkpoints()
        for scale in (range(len(self.blocks)) if scales is None else scales):
            if scale in self.models:
                continue
            block = self.blocks[scale]
            model = S2_UNET(block.L_nn, len(self.frequencies), chs=self.chs, filter_type=self.filter_type,
                            rngs=nnx.Rngs(self.seed))
            graphdef, empty_state = nnx.split(model)
            with open(self.checkpoint_files[scale], "rb") as f:
                bytes_data = f.read()
            template = {"model": nnx.to_pure_dict(empty_state), "opt": {}, "epoch": 0}
            restored = cast_like(template, serialization.from_bytes(template, bytes_data))
            nnx.replace_by_pure_dict(empty_state, restored["model"])
            self.models[scale] = nnx.merge(graphdef, empty_state)
            print(f"[Inference] Block s{scale}: loaded {self.checkpoint_files[scale]}")
        self.model = self.models
        return self.models

    # ---------------- paths ----------------
    def _prediction_dir(self, product: str) -> str:
        return os.path.join(self.file_templates.wavelet_ml_directories["ml_wavelet_cmb_prediction"], self.run_id,
                            f"checkpoint_{self.checkpoint_tag}", product)

    def ml_wavelet_coeffs_path(self, scale: int, realisation: int, component: str | None = None) -> str:
        """Path of W^ML_s of one realisation."""
        return self.file_templates.file_templates["ml_wavelet_coeffs"].format(
            run_id=self.run_id, checkpoints=self.checkpoint_tag, mode=ilc_mode(deproject=self.deproject, pcilc_eps=self.pcilc_eps),
            component=self.data_handler.component_of(realisation, component), extract_comp=self.extract_comp,
            frequencies='_'.join(self.frequencies), scale=int(scale), realisation=realisation, lmax=self.lmax,
            N_directions=self.N_directions, lam=self.lam, nsamp=self.nsamp)

    def ml_map_path(self, realisation: int, component: str | None = None) -> str:
        """Path of the cleaned CMB map of one realisation: the ilc_ml file name with {ml} = ml-wavelet and the
        checkpoint epochs of all blocks, under .../checkpoint_<e0>-...-<eJ>/ilc_ml_maps/."""
        filename = os.path.basename(self.file_templates.file_templates["ilc_ml"].format(
            mode=ilc_mode(deproject=self.deproject, pcilc_eps=self.pcilc_eps), ml=ML_TAG, extract_comp=self.extract_comp,
            frequencies='_'.join(self.frequencies), component=self.data_handler.component_of(realisation, component),
            realisation=realisation, lmax=self.lmax, N_directions=self.N_directions, lam=self.lam, nsamp=self.nsamp,
            rn=self.rn, batch=self.batch, epochs=self.epochs, lr=self.lr, momentum=self.momentum,
            chs="_".join(str(n) for n in self.chs)))
        stem, ext = os.path.splitext(filename)
        return os.path.join(self._prediction_dir("ilc_ml_maps"), f"{stem}_ckpt{self.checkpoint_tag}{ext}")

    # ---------------- predict ----------------
    def _predict_block_residual(self, scale: int, realisation: int, component: str | None = None) -> np.ndarray:
        """The network estimate of the residual of block `scale` on its network grid (MWSS, L_nn), in map units:
        X_s -> transform -> NN_s -> inverse_transform. Shape (L_nn + 1, 2 L_nn), float64."""
        if scale not in self.models:
            self.load_model(scales=[scale])
        handler = self.handlers[scale]
        X, _, _ = handler.create_residual_mwss_maps(realisation, component=component)
        X_norm = jnp.expand_dims(jnp.asarray(handler.transform(X), dtype=jnp.float64), axis=0)
        R_pred = handler.inverse_transform(self.models[scale](X_norm))
        return np.asarray(jnp.squeeze(R_pred, axis=(0, 3)), dtype=np.float64)

    def predict_wavelet_coeffs(self, realisation: int, scales=None, component: str | None = None, save_result: bool = True) -> dict:
        """
        ML-cleaned wavelet coefficients of one realisation, W^ML_s = W^ILC_s - R^_s, for the blocks in `scales`
        (default: all). R^_s is the network estimate resampled from the network grid back to the SILC grid of the
        block (MW, L_s). Each block is saved as ml_wavelet_coeffs with the shape and dtype of its trimmed_maps file.
        Returns {scale: W^ML_s}.
        """
        coeffs = {}
        for scale in (range(len(self.blocks)) if scales is None else scales):
            block, handler = self.blocks[scale], self.handlers[scale]
            comp = handler.component_of(realisation, component)
            R_nn = self._predict_block_residual(scale, realisation, component=component)
            with double_precision():
                R_mw = nn_grid_to_mw(R_nn, block.L_nn, block.L_s, method=handler.method)
                trimmed = np.load(handler._trimmed_path(realisation, comp))  # W^ILC_s as SILC wrote it: (1, L_s, 2 L_s - 1)
                W_ml = (handler.load_ilc_block(realisation, component) - R_mw).reshape(trimmed.shape).astype(trimmed.dtype)
            if W_ml.shape != trimmed.shape or W_ml.dtype != trimmed.dtype:
                raise RuntimeError(f"ml_wavelet_coeffs of block s{scale}: {W_ml.shape} {W_ml.dtype}, trimmed_maps: {trimmed.shape} {trimmed.dtype}.")
            if save_result:
                path = self.ml_wavelet_coeffs_path(scale, realisation, component)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                np.save(path, W_ml)
            coeffs[scale] = W_ml
        return coeffs

    # ---------------- synthesise ----------------
    def synthesise(self, realisation: int, component: str | None = None, save_result: bool = True, coeffs=None) -> np.ndarray:
        """
        Cleaned CMB map of one realisation: the SILC wavelet synthesis (MWTools.inverse_wavelet_transform, the call
        that makes ilc_synth from trimmed_maps) of the saved ml_wavelet_coeffs of all blocks. MW sampling, (L, 2L - 1).

        coeffs: blocks 0..J to synthesise instead of the saved ones, each (1, L_s, 2 L_s - 1) (for tests; pass
        save_result=False with it).
        """
        if coeffs is None:
            paths = [self.ml_wavelet_coeffs_path(block.scale, realisation, component) for block in self.blocks]
            missing = [f"s{block.scale}" for block, p in zip(self.blocks, paths) if not os.path.exists(p)]
            if missing:
                raise FileNotFoundError(
                    f"synthesise needs the ml_wavelet_coeffs of every block; realisation {realisation} has none for "
                    f"{', '.join(missing)} in {os.path.dirname(paths[0])}. Run --mode predict for these blocks first.")
            blocks = [np.load(p) for p in paths]
        else:
            blocks = [np.asarray(coeffs[block.scale]) for block in self.blocks]
        with double_precision():
            cmb_mw = np.real(np.asarray(MWTools.inverse_wavelet_transform(blocks, self.lmax + 1, N_directions=1, lam=float(self.lam))))
        cmb_mw = cmb_mw.astype(np.float64)
        if save_result:
            path = self.ml_map_path(realisation, component)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.save(path, cmb_mw)
            print(f"Saved the wavelet ML CMB map to: {path}")
        return cmb_mw

    # ---------------- evaluate (the parent's predict_and_visualise_real_sky does the figure and the alm) ----------------
    def _predict_realisation_outputs(self, realisation, component=None):
        """The saved cleaned map of `realisation` with the keys Inference.predict_and_visualise_real_sky reads."""
        path = self.ml_map_path(realisation, component)
        if not os.path.exists(path):
            raise FileNotFoundError(f"No wavelet ML CMB map for realisation {realisation}: {path}\nRun --mode synthesise first.")
        L = self.lmax + 1
        cmb_mw = np.load(path)
        handler = self.data_handler
        with double_precision():
            cmb_alm = np.asarray(s2fft.forward(cmb_mw, L=L, sampling="mw", reality=True))
            ilc_path = handler._resolve_ilc_synth_path(realisation, '_'.join(self.frequencies), self.lam, component=component)
            ilc_mwss = np.real(np.asarray(SamplingConverters.mw_map_2_mwss_map(np.load(ilc_path), L=L)))
        return {"residual": None, "ilc_mwss": ilc_mwss, "pred_mwss": None, "cmb_mw": cmb_mw, "cmb_alm": cmb_alm}

    def _save_cmb_prediction(self, cmb_prediction, realisation, component=None):
        """The map was written by synthesise; return its path without saving again (None if it is not there)."""
        path = self.ml_map_path(realisation, component)
        return path if os.path.exists(path) else None
