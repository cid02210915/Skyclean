# skyclean/ml/train_wavelet.py
"""
Training of one network of the wavelet NN pathway (wavelet_nn_plan.md): the network of wavelet block s.
"""
import os

from skyclean.silc.file_templates import FileTemplates
from .data_wavelet import CMBFreeILCWavelet
from .train import Train


class TrainWavelet(Train):
    """
    Train the network of one wavelet block s (0 = scaling function, j + 1 = wavelet band j).

    The training loop, loss, early stopping, checkpoints and plots are those of Train. Differences:
      - the data handler is CMBFreeILCWavelet(scale=s): input X_s, target T_s on the network grid of the block;
      - the run folder is ML_wavelet/models/<run_id>/scale_<s>/;
      - self.lmax is L_nn - 1, the band-limit of the block's network grid (Train builds the model at self.lmax + 1);
        the lmax of the run, which is in every file name, is kept as self.lmax_run and self.dataset.lmax;
      - always double precision; the training order is shuffled every epoch unless shuffle=False is passed.
    """

    def __init__(self, *args, scale: int, **kwargs):
        """scale: disk index of the block. *args, **kwargs: the arguments of Train (chs must be given by keyword)."""
        if kwargs.get("chs") is None:
            raise ValueError("TrainWavelet needs chs (by keyword): the number of U-Net levels sets the network grid of the block.")
        if kwargs.setdefault("precision", 64) != 64:
            raise ValueError("The wavelet NN pathway always runs in double precision (precision=64).")
        kwargs.setdefault("shuffle", True)
        self.scale = int(scale)
        self.n_levels = len(kwargs["chs"]) - 1
        super().__init__(*args, **kwargs)
        self.lmax_run = self.lmax
        self.lmax = self.dataset.block.L_nn - 1

    def _build_dataset(self, **kwargs):
        return CMBFreeILCWavelet(scale=self.scale, n_levels=self.n_levels, **kwargs)

    def _plot_title(self) -> str:
        """The configuration line of Train, below the block and the band-limit of each U-Net level of its network."""
        block = self.dataset.block
        levels = ", ".join(str(block.L_nn // 2 ** i) for i in range(self.n_levels))
        return f"Block s{self.scale} ({block.name}), network levels L = ({levels})\n{super()._plot_title()}"

    def _model_dir_path(self) -> str:
        models = FileTemplates(self.directory).wavelet_ml_directories["ml_wavelet_models"]
        return os.path.join(models, self.run_id, f"scale_{self.scale}")
