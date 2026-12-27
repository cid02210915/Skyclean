# skyclean/ml/train_wavelet_polarisation.py
"""
Training of one network of the polarisation wavelet NN: the network of wavelet block s (data_wavelet_polarisation.py).
"""
import os

from .data_wavelet_polarisation import CMBFreeILCWaveletPolarisation
from .train_polarisation import TrainPolarisation


class TrainWaveletPolarisation(TrainPolarisation):
    """
    Train the network of one wavelet block s (0 = scaling function, j + 1 = wavelet band j) of a polarisation SILC run.

    The training loop, loss, model and checks are those of TrainPolarisation. Differences, as TrainWavelet has them:
      - the data handler is CMBFreeILCWaveletPolarisation(scale=s): input and target of the block on its network grid;
      - the run folder is <silc_root>/ML_wavelet/models/<run_id>/scale_<s>/;
      - always double precision; the training order is shuffled every epoch unless shuffle=False is passed.
    """

    def __init__(self, *args, scale: int, **kwargs):
        """scale: disk index of the block. *args, **kwargs: the arguments of TrainPolarisation."""
        if kwargs.setdefault("precision", 64) != 64:
            raise ValueError("The wavelet NN pathway always runs in double precision (precision=64).")
        kwargs.setdefault("shuffle", True)
        self.scale = int(scale)
        super().__init__(*args, **kwargs)

    def _build_dataset(self, **kwargs):
        return CMBFreeILCWaveletPolarisation(
            silc_root=kwargs["directory"], frequencies=kwargs["frequencies"], realisations=kwargs["realisations"],
            lmax=kwargs["lmax"], component=kwargs["component"], extract_comp=kwargs["extract_comp"], n_levels=self.n_levels,
            batch_size=kwargs["batch_size"], split=kwargs["split"], prefetch=kwargs["prefetch"],
            produce_residuals=kwargs["produce_residuals"], run_id=kwargs["run_id"], frozen_stats=kwargs["frozen_stats"],
            precision=kwargs["precision"], shuffle=kwargs["shuffle"], shuffle_seed=kwargs["shuffle_seed"], scale=self.scale)

    def _model_dir_path(self) -> str:
        return os.path.join(self.directory, "ML_wavelet", "models", self.run_id, f"scale_{self.scale}")

    def _plot_title(self) -> str:
        block = self.dataset.block
        levels = ", ".join(str(block.L_nn // 2 ** i) for i in range(self.n_levels))
        return f"Block s{self.scale} ({block.name}), network levels L = ({levels})\n{super()._plot_title()}"
