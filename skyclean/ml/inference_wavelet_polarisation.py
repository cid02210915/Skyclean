# skyclean/ml/inference_wavelet_polarisation.py
"""
Inference of the polarisation wavelet NN: one network per wavelet block (data_wavelet_polarisation.py).

    predict     W^ML_s = W^ILC_s - NN_s(X_s)                      -> ml_wavelet_coeffs, the format of cleaned_wavelets
    synthesise  (E_ML, B_ML) = S[{W^ML_s}], the SILC synthesis     -> EB_alms, the format of the SILC's EB_alms files
    evaluate    the table and figures of InferencePolarisation.evaluate
"""
import os
from functools import cached_property

import jax.numpy as jnp
import numpy as np
import s2wav

from skyclean.silc.polarisation_maps import ProcessPolarisationMaps
from .data_wavelet import double_precision, wavelet_blocks
from .data_wavelet_polarisation import CMBFreeILCWaveletPolarisation
from .inference_polarisation import InferencePolarisation
from .train import resolve_checkpoint_target


class InferenceWaveletPolarisation(InferencePolarisation):
    """
    Inference with the networks of all wavelet blocks of a run (simulations, N_directions = 1, double precision).

    Holds one data handler (self.handlers[s]) and one model (self.model[s]) per block s; self.data_handler is the
    handler of block 0, which the inherited evaluation uses for the split and the true CMB. The models are read from
    <silc_root>/ML_wavelet/models/<run_id>/scale_<s>/: the latest checkpoint of every block, or `checkpoint_epoch` of
    every block. Outputs, under <silc_root>/ML_wavelet/cmb_prediction/<run_id>/checkpoint_<e0>-...-<eJ>/ (the
    checkpoint epochs of blocks 0..J):

        ml_wavelet_coeffs/<component>_r<rrrr>_s<ss>.npy   W^ML_s, shape and type of the SILC's cleaned_wavelets files
        EB_alms/<component>_r<rrrr>.npy                   E and B coefficients of the cleaned map, as the SILC's EB_alms
        evaluation/                                       the files of InferencePolarisation.evaluate
    """
    method_name = "ILC + wavelet ML"

    def __init__(self, *args, **kwargs):
        """The arguments of InferencePolarisation, without model_path (one model folder per block) and with
        precision always 64."""
        if kwargs.setdefault("precision", 64) != 64:
            raise ValueError("The wavelet NN pathway always runs in double precision (precision=64).")
        if kwargs.get("model_path") is not None:
            raise ValueError("The wavelet NN has one model folder per block: give run_id (and checkpoint_epoch), not model_path.")
        super().__init__(*args, **kwargs)

    def _build_data_handler(self, **kwargs):
        self.blocks = wavelet_blocks(kwargs["lmax"], kwargs["n_levels"])
        self.handlers = [CMBFreeILCWaveletPolarisation(scale=block.scale, produce_residuals=False, **kwargs)
                         for block in self.blocks]
        return self.handlers[0]

    @cached_property
    def silc(self):
        """The filter bank and the transforms of the polarisation SILC at the lmax of the run, without its pipeline
        set-up: synthesise() makes the calls of its synthesis step with them."""
        silc = object.__new__(ProcessPolarisationMaps)
        silc.L, silc.N, silc.method = self.lmax + 1, 1, self.data_handler.method
        return silc

    # ---------------- models and paths ----------------
    def load_model(self):
        """Restore the network of every block. Returns {scale: model}."""
        self.model, epochs = {}, []
        for block, handler in zip(self.blocks, self.handlers):
            run_dir = os.path.join(self.silc_root, "ML_wavelet", "models", self.run_id, f"scale_{block.scale}")
            try:
                _, checkpoint_file, epoch = resolve_checkpoint_target(run_dir, epoch=self.checkpoint_epoch)
            except FileNotFoundError as e:
                raise FileNotFoundError(f"No checkpoint for block s{block.scale} of run '{self.run_id}' ({e}). "
                                        f"Every block needs a trained network.") from e
            self.model[block.scale] = self._restore_model(checkpoint_file, handler)
            epochs.append(int(epoch))
        self.loaded_checkpoint_epoch = "-".join(str(epoch) for epoch in epochs)  # e.g. 250-250-250
        return self.model

    def output_dir(self, kind: str) -> str:
        """<silc_root>/ML_wavelet/cmb_prediction/<run_id>/checkpoint_<e0>-...-<eJ>/<kind>/ (created)."""
        if self.model is None:
            self.load_model()
        path = os.path.join(self.silc_root, "ML_wavelet", "cmb_prediction", self.run_id,
                            f"checkpoint_{self.loaded_checkpoint_epoch}", kind)
        os.makedirs(path, exist_ok=True)
        return path

    # ---------------- predict ----------------
    def predict_wavelet_coeffs(self, realisation: int, save: bool = True) -> list:
        """
        ML-cleaned wavelet coefficients of one realisation, W^ML_s = W^ILC_s - R^_s for every block s. R^_s is the
        network estimate of the block's residual (its E part and B part on the network grid), taken back to the form
        the SILC stores the block in. Returns the list of blocks 0..J; each is saved as ml_wavelet_coeffs.
        """
        if self.model is None:
            self.load_model()
        coeffs = []
        for block, handler in zip(self.blocks, self.handlers):
            X, _, ilc_block = handler.create_residual_mwss_maps(realisation)
            x = jnp.asarray(np.asarray(handler.transform(X)), dtype=jnp.float64)[None]
            residual = np.asarray(handler.inverse_transform(np.asarray(self.model[block.scale](x))))[0]
            W_ml = (ilc_block - handler.block_of_nn_maps(residual)).astype(ilc_block.dtype)
            if save:
                np.save(os.path.join(self.output_dir("ml_wavelet_coeffs"),
                                     f"{self.component}_r{realisation:04d}_s{block.scale:02d}.npy"), W_ml)
            coeffs.append(W_ml)
        return coeffs

    # ---------------- synthesise ----------------
    def synthesise(self, coeffs) -> np.ndarray:
        """
        E and B coefficients (healpy layout, shape (2, n_alm)) of the map synthesised from the blocks 0..J: the calls
        of the SILC synthesis step (ProcessPolarisationMaps.step_synthesis), with W^ML_s in place of W^ILC_s.
        """
        L = self.lmax + 1
        with double_precision():
            P = np.asarray(s2wav.synthesis(list(coeffs[1:]), f_scal=coeffs[0], L=L, N=1, J_min=0, lam=2., spin=2,
                                           sampling="mw", reality=False, filters=self.silc.filter_bank))
            return np.array(self.silc._to_EB(self.silc._sht(P, L, spin=2)))

    def predict(self, realisation: int, save: bool = True) -> dict:
        """
        Apply the networks of all blocks to one realisation and synthesise the cleaned E and B.

        Returns the dict of InferencePolarisation.predict: "ilc", "pred" (ilc - ilc_ml: what the networks removed),
        "ilc_ml", "path". "dropped" is not defined here (nan): each block is projected onto its own band, and the
        synthesis filters it again. "pred_grid" and "target_grid" are None.
        """
        ilc_ml = self.synthesise(self.predict_wavelet_coeffs(realisation, save=save))
        ilc = np.asarray(np.load(self.data_handler._ilc_alm_path(realisation, self.component)), dtype=np.complex128)
        path = None
        if save:
            path = os.path.join(self.output_dir("EB_alms"), f"{self.component}_r{realisation:04d}.npy")
            np.save(path, ilc_ml)
        return {"ilc": ilc, "pred": ilc - ilc_ml, "ilc_ml": ilc_ml, "dropped": np.full(2, np.nan),
                "pred_grid": None, "target_grid": None, "path": path}
