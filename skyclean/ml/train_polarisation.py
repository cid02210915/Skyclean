# skyclean/ml/train_polarisation.py
"""
Training of the map-level polarisation network: one network with two outputs, E and B (data_polarisation.py).
"""
import os

from .data_polarisation import CMBFreeILCPolarisation
from .model import S2_UNET
from .train import Train


class TrainPolarisation(Train):
    """
    Train the polarisation network on one run folder of the polarisation SILC.

    The training loop, pixel loss, early stopping, checkpoints and plots are those of Train. Differences:
      - the data handler is CMBFreeILCPolarisation: input (H, W, 2 N_freq), target (H, W, 2);
      - the network has 2 N_freq input channels and 2 output channels (E, B), so chs[0] must be at least 2;
      - the loss is the pixel loss of Train summed over the two outputs. Each output is normalised by its own
        statistics, so E and B count equally; the accuracy is that of the two outputs together;
      - the run folder is <silc_root>/ML/models/<run_id>/;
      - self.lmax is grid_L - 1, the band-limit of the network grid (Train builds the model at self.lmax + 1);
        the lmax of the SILC run is kept as self.lmax_run and self.dataset.lmax;
      - no harmonic loss and no mask yet; the prediction-examples plot shows the first output (E).
    """

    def __init__(self, silc_root: str, frequencies: list, realisations: int, lmax: int, component: str = "cfn", **kwargs):
        """
        Parameters:
            silc_root (str): Run folder of the polarisation SILC, e.g. <directory>/polarisation/SILC/L129_N1_....
            frequencies (list): Frequency channels of the run, as in its file names, e.g. ["040", "050", ...].
            realisations (int): Number of realisations (0 .. realisations - 1).
            lmax (int): Maximum multipole of the SILC run.
            component (str): SILC product the input is built from: "cfn".
            **kwargs: the other arguments of Train (batch_size, split, epochs, learning_rate, chs, rngs, run_id,
                resume_training, eval_every, early_stopping_patience, precision, shuffle, ...).
                chs defaults to [2, 16, 32, 32, 64]; the number of levels, len(chs) - 1, sets the network grid.
        """
        if kwargs.get("chs") is None:
            kwargs["chs"] = [2, 16, 32, 32, 64]
        if (kwargs.get("loss_tag") or "pixel").lower() != "pixel":
            raise NotImplementedError("The polarisation ML has the pixel loss only: the harmonic loss of Train reads one output channel.")
        if kwargs.get("mask_index") is not None or kwargs.get("residual_mask") is not None:
            raise NotImplementedError("The polarisation ML does not support masks yet.")
        if kwargs.get("random_generator"):
            raise NotImplementedError("The polarisation ML has no random-map mode.")
        self.n_levels = len(kwargs["chs"]) - 1
        super().__init__("cmb", component, frequencies, realisations, lmax=lmax, directory=str(silc_root), **kwargs)
        self.lmax_run = self.lmax
        self.lmax = self.dataset.grid_L - 1

    def _build_dataset(self, **kwargs):
        return CMBFreeILCPolarisation(
            silc_root=kwargs["directory"], frequencies=kwargs["frequencies"], realisations=kwargs["realisations"],
            lmax=kwargs["lmax"], component=kwargs["component"], extract_comp=kwargs["extract_comp"], n_levels=self.n_levels,
            batch_size=kwargs["batch_size"], split=kwargs["split"], prefetch=kwargs["prefetch"],
            produce_residuals=kwargs["produce_residuals"], run_id=kwargs["run_id"], frozen_stats=kwargs["frozen_stats"],
            precision=kwargs["precision"], shuffle=kwargs["shuffle"], shuffle_seed=kwargs["shuffle_seed"])

    def _model_dir_path(self) -> str:
        return os.path.join(self.directory, "ML", "models", self.run_id)

    def _build_model(self, L: int):
        return S2_UNET(L, self.dataset.n_channels_in, chs=self.chs, filter_type=self.filter_type, rngs=self.rngs,
                       ch_out=self.dataset.n_channels_out)

    def _plot_title(self) -> str:
        return (
            f"Polarisation (E, B), lmax={self.dataset.lmax}, network grid L={self.dataset.grid_L}, "
            f"Realisations={self.realisations}, Batch={self.batch_size}, lr={self.learning_rate}, Loss={self.loss_tag}"
        )
