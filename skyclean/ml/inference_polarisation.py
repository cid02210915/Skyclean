# skyclean/ml/inference_polarisation.py
"""
Map-level ML for polarisation: inference and evaluation (data_polarisation.py, train_polarisation.py).

    predict     (E_ML, B_ML) = (E_ILC, B_ILC) - network output
                saved as harmonic coefficients, in the layout of the EB_alms files of the polarisation SILC
    evaluate    with the true CMB of a simulation: what is left in E and in B before and after the network, per
                multipole band, and how much of the foreground part and of the noise part the network removed
"""
import csv
import os

import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import s2fft
from flax import nnx, serialization

from skyclean.silc import HPTools, SamplingConverters
from .data_polarisation import CMBFreeILCPolarisation
from .data_wavelet import resize_flm
from .model import S2_UNET
from .train import cast_like, resolve_checkpoint_target, resolve_filter_type

FIELDS = ("E", "B")


def default_bands(lmax: int) -> list:
    """Multipole bands [lo, hi) of the evaluation table: 2-9, 10-19, 20-39, 40-79, ... up to lmax."""
    edges = [2, 10]
    while edges[-1] <= lmax:
        edges.append(2 * edges[-1])
    edges[-1] = lmax + 1
    return list(zip(edges[:-1], edges[1:]))


def cross_spectra(a, b=None) -> np.ndarray:
    """C_l of the E coefficients of a with those of b, and the same for B (b = a if not given).
    a, b: healpy layout, shape (2, n_alm). Returns shape (2, lmax + 1)."""
    b = a if b is None else b
    return np.array([hp.alm2cl(a[i], b[i]) for i in range(2)])


def _d_ell(cl) -> np.ndarray:
    """D_l = l (l + 1) C_l / 2 pi in uK^2, from C_l in K^2 (last axis: l = 0 .. lmax)."""
    ell = np.arange(np.shape(cl)[-1])
    return 1e12 * ell * (ell + 1) * np.asarray(cl) / (2 * np.pi)


METHOD_COLOURS = ("C0", "C3", "C2", "C1")


def plot_spectra(methods: dict, path: str, title: str = "", log_y: bool = True):
    """
    EE, BB and EB spectra of the input CMB, the ILC map and the cleaned map(s), in the layout of Fig. 5 of Rogers et
    al. (2016, Spin-SILC, arXiv:1605.01417): three stacked panels on a linear multipole axis, D_l in uK^2, logarithmic
    for EE and BB and linear for EB. Thin lines: spectrum of the difference map, output minus input.

    Parameters:
        methods (dict): {legend name: spectra}, one entry per cleaning method run on the same realisations; spectra is
            the dict evaluate() saves as spectra_<label>.npz. The spectra are averaged over the realisations.
        path (str): File of the figure.
        title (str): Title of the figure.
        log_y (bool): Logarithmic D_l axis in the EE and BB panels, as in the paper; False for a linear axis.
    """
    first = next(iter(methods.values()))
    mean = lambda spectra, key: _d_ell(np.asarray(spectra[key]).mean(axis=0))[..., 2:]
    lmax = np.shape(first["cmb"])[-1] - 1
    ell = np.arange(2, lmax + 1)
    fig, axes = plt.subplots(3, 1, figsize=(7, 9), sharex=True, gridspec_kw={"hspace": 0})
    for i, field in enumerate(FIELDS):
        axes[i].plot(ell, mean(first, "ilc")[i], color="k", label="ILC")
        axes[i].plot(ell, mean(first, "res_ilc")[i], color="k", lw=0.6)
        for (name, spectra), colour in zip(methods.items(), METHOD_COLOURS):
            axes[i].plot(ell, mean(spectra, "ilc_ml")[i], color=colour, label=name)
            axes[i].plot(ell, mean(spectra, "res_ml")[i], color=colour, lw=0.6)
        axes[i].plot(ell, mean(first, "cmb")[i], color="k", ls="--", label="Input")
        axes[i].plot([], [], color="grey", lw=0.6, label="thin: output - input (difference map)")
        if log_y:
            axes[i].set_yscale("log")
        axes[i].set_ylabel(rf"$D_\ell^{{{field}{field}}}\ [\mu\mathrm{{K}}^2]$")
    axes[2].plot(ell, mean(first, "ilc_eb"), color="k")
    for (name, spectra), colour in zip(methods.items(), METHOD_COLOURS):
        axes[2].plot(ell, mean(spectra, "ilc_ml_eb"), color=colour)
    axes[2].plot(ell, mean(first, "cmb_eb"), color="k", ls="--")
    axes[2].set_ylabel(r"$D_\ell^{EB}\ [\mu\mathrm{K}^2]$")
    axes[2].set_xlabel(r"Multipole $\ell$")
    axes[2].set_xlim(0, lmax)
    axes[1].legend(fontsize=8)
    fig.suptitle(title, y=0.92)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_spectra_difference(methods: dict, path: str, title: str = ""):
    """
    Change of the EE and BB spectra by each cleaning method relative to the ILC map, in the layout of Fig. 6 of Rogers
    et al. (2016): Delta D_l = D_l(cleaned map) - D_l(ILC map) in uK^2 on linear axes, the ILC as the dashed zero line.

    Parameters: as plot_spectra.
    """
    lmax = np.shape(next(iter(methods.values()))["cmb"])[-1] - 1
    ell = np.arange(2, lmax + 1)
    fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True, gridspec_kw={"hspace": 0})
    for i, field in enumerate(FIELDS):
        axes[i].axhline(0.0, color="k", ls="--", label="ILC")
        for (name, spectra), colour in zip(methods.items(), METHOD_COLOURS):
            delta = _d_ell((np.asarray(spectra["ilc_ml"]) - np.asarray(spectra["ilc"])).mean(axis=0))[i, 2:]
            axes[i].plot(ell, delta, color=colour, lw=1, label=name)
        axes[i].set_ylabel(rf"$\Delta D_\ell^{{{field}{field}}}\ [\mu\mathrm{{K}}^2]$")
    axes[1].set_xlabel(r"Multipole $\ell$")
    axes[1].set_xlim(0, lmax)
    axes[0].legend(fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(methods) + 1, frameon=False)  # above the panels
    fig.suptitle(title, y=0.99)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def compare_evaluations(folders: dict, label: str, out_dir: str) -> list:
    """
    Put the evaluations of several cleaning methods, run on the same realisations, side by side.

    Parameters:
        folders (dict): {legend name: evaluation folder of the method}; each folder holds metrics_<label>.csv and
            spectra_<label>.npz written by evaluate().
        label (str): Label of the evaluations to compare.
        out_dir (str): Folder for compare_spectra_<label>.png (plot_spectra), compare_spectra_difference_<label>.png
            (plot_spectra_difference) and compare_metrics_<label>.csv.

    Returns:
        list: The rows of compare_metrics_<label>.csv: one dict per field and band with the mean over the realisations
        of res_ilc and, for every method, res_ml, improvement (1 - mean res_ml / mean res_ilc), fg_removed,
        noise_removed and spurious (columns named "<quantity> [<method>]").
    """
    spectra = {name: dict(np.load(os.path.join(folder, f"spectra_{label}.npz"))) for name, folder in folders.items()}
    realisations = [list(s["realisations"]) for s in spectra.values()]
    if any(r != realisations[0] for r in realisations):
        raise ValueError(f"The evaluations '{label}' do not cover the same realisations: {realisations}")
    tables = {}
    for name, folder in folders.items():
        with open(os.path.join(folder, f"metrics_{label}.csv"), newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                key = (row["field"], int(row["ell_min"]), int(row["ell_max"]))
                tables.setdefault(key, {}).setdefault(name, []).append(row)
    rows = []
    for (field, lo, hi), by_method in tables.items():
        mean = lambda name, column: float(np.mean([float(row[column]) for row in by_method[name]]))
        row = {"field": field, "ell_min": lo, "ell_max": hi, "res_ilc": mean(next(iter(folders)), "res_ilc")}
        for name in folders:
            row[f"res_ml [{name}]"] = mean(name, "res_ml")
            row[f"improvement [{name}]"] = 1.0 - mean(name, "res_ml") / mean(name, "res_ilc")
            for column in ("fg_removed", "noise_removed", "spurious"):
                row[f"{column} [{name}]"] = mean(name, column)
        rows.append(row)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"compare_metrics_{label}.csv"), "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    title = f"{label}: mean of {len(realisations[0])} realisation(s)"
    plot_spectra(spectra, os.path.join(out_dir, f"compare_spectra_{label}.png"), title)
    plot_spectra_difference(spectra, os.path.join(out_dir, f"compare_spectra_difference_{label}.png"), title)
    print(f"[InferencePolarisation] Saved the comparison to: {out_dir}")
    return rows


class InferencePolarisation:
    """
    Apply a network trained by TrainPolarisation to the realisations of its SILC run folder, and evaluate it.

    The class does not derive from Inference: the methods of Inference assume one output channel and the file names of
    the temperature pipeline. The checkpoint is read as Inference.load_model reads it.

    Outputs, under <silc_root>/ML/cmb_prediction/<run_id>/:
        EB_alms/checkpoint_<epoch>/<component>_r<rrrr>.npy   E and B coefficients of the cleaned map: healpy layout,
                                                             shape (2, n_alm), in K, as the EB_alms files of the SILC
        evaluation/checkpoint_<epoch>/metrics_<label>.csv    the table of evaluate()
        evaluation/checkpoint_<epoch>/spectra_<label>.npz    the C_l of every realisation behind the table (K^2)
        evaluation/checkpoint_<epoch>/spectra_<label>.png    their mean over the realisations: EE, BB, EB (plot_spectra)
        evaluation/checkpoint_<epoch>/spectra_difference_<label>.png   cleaned minus ILC (plot_spectra_difference)
        evaluation/checkpoint_<epoch>/maps_r<rrrr>.png       E and B maps of one realisation
    """

    method_name = "ILC + ML"  # legend name of the cleaned map in the figures

    def __init__(self, silc_root: str, frequencies: list, realisations: int, lmax: int, component: str = "cfn",
                 chs: list = None, filter_type: str | None = "auto", seed: int = 0, run_id: str | None = None,
                 model_path: str | None = None, checkpoint_epoch: int | None = None, split: list | None = None,
                 precision: int = 32, foregrounds: tuple = ("dust", "sync"), noise: str = "noise"):
        """
        Parameters:
            silc_root, frequencies, realisations, lmax, component: as in TrainPolarisation. realisations and split
                must be those of the training: the normalisation statistics file is named after the training-split size.
            chs (list): Channel list of the trained network; default [2, 16, 32, 32, 64].
            filter_type (str): DISCO filter type of the trained network ("auto": axisymmetric).
            seed (int): Seed of the network skeleton the weights are restored into.
            run_id (str): Run folder under <silc_root>/ML/models; also names the output folder.
            model_path (str): Run folder or checkpoint_<epoch> folder to load instead of <silc_root>/ML/models/<run_id>.
            checkpoint_epoch (int): Epoch to load; None for the latest checkpoint.
            split (list): Train/validation/test split of the training; None for the data handler's default.
            precision (int): 32 or 64, as in the training.
            foregrounds (tuple), noise (str): SILC products EB_alms/<name>_r<rrrr>.npy, the ILC weights of `component`
                applied to one sky component alone (the SILC writes them for every entry of its wavelet_components).
                evaluate() uses them to split the ILC residual into a foreground part and a noise part.
        """
        self.run_id = (run_id or "").strip()
        if not self.run_id:
            raise ValueError("run_id must be provided: it locates the model and names the outputs.")
        self.silc_root = str(silc_root)
        self.component = component
        self.lmax = int(lmax)
        self.chs = list(chs) if chs is not None else [2, 16, 32, 32, 64]
        self.filter_type = resolve_filter_type(filter_type, 1)
        self.seed = seed
        self.model_path = model_path
        self.checkpoint_epoch = checkpoint_epoch
        self.foregrounds = tuple(foregrounds)
        self.noise = noise
        self.model = None
        self.loaded_checkpoint_path = None
        self.loaded_checkpoint_epoch = None
        self.data_handler = self._build_data_handler(
            silc_root=self.silc_root, frequencies=frequencies, realisations=realisations, lmax=self.lmax,
            component=component, n_levels=len(self.chs) - 1, batch_size=1, run_id=self.run_id,
            frozen_stats=True,  # predictions must be de-normalised with the statistics the model was trained on
            precision=precision, **({} if split is None else {"split": split}))

    def _build_data_handler(self, **kwargs):
        """The data handler of the run (InferenceWaveletPolarisation builds one per wavelet block)."""
        return CMBFreeILCPolarisation(**kwargs)

    # ---------------- model ----------------
    def load_model(self):
        """Build the network of TrainPolarisation and restore its weights from the checkpoint."""
        target = self.model_path or os.path.join(self.silc_root, "ML", "models", self.run_id)
        _, checkpoint_file, epoch = resolve_checkpoint_target(os.path.abspath(target), epoch=self.checkpoint_epoch)
        self.model = self._restore_model(checkpoint_file, self.data_handler)
        self.loaded_checkpoint_path = str(checkpoint_file)
        self.loaded_checkpoint_epoch = int(epoch)
        return self.model

    def _restore_model(self, checkpoint_file, handler):
        """The network on the grid of `handler`, with the weights of a checkpoint file of Train."""
        model = S2_UNET(handler.grid_L, handler.n_channels_in, chs=self.chs, filter_type=self.filter_type,
                        rngs=nnx.Rngs(self.seed), ch_out=handler.n_channels_out)
        graphdef, state = nnx.split(model)
        template = {"model": nnx.to_pure_dict(state), "opt": {}, "epoch": 0}  # the layout Train saves
        with open(checkpoint_file, "rb") as f:
            restored = cast_like(template, serialization.from_bytes(template, f.read()))
        nnx.replace_by_pure_dict(state, restored["model"])
        model = nnx.merge(graphdef, state)
        model.eval()
        print(f"[InferencePolarisation] Loaded the checkpoint: {checkpoint_file}")
        return model

    def output_dir(self, kind: str) -> str:
        """<silc_root>/ML/cmb_prediction/<run_id>/<kind>/checkpoint_<epoch>/ of the loaded checkpoint (created)."""
        if self.model is None:
            self.load_model()
        path = os.path.join(self.silc_root, "ML", "cmb_prediction", self.run_id, kind,
                            f"checkpoint_{self.loaded_checkpoint_epoch}")
        os.makedirs(path, exist_ok=True)
        return path

    # ---------------- inference ----------------
    def predict(self, realisation: int, save: bool = True) -> dict:
        """
        Apply the network to one realisation and form the cleaned E and B.

        The network output is a pair of scalar maps on the network grid. Only its multipoles 2 <= l <= lmax are
        subtracted from the ILC map: E and B have no multipole below 2, and the SILC run has none above lmax.

        Parameters:
            realisation (int): The realisation number.
            save (bool): Save the cleaned coefficients (see the class docstring).

        Returns a dict (coefficients: healpy layout, shape (2, n_alm) for E and B, in K):
            "ilc"          coefficients of the ILC map
            "pred"         coefficients of the network output at 2 <= l <= lmax, its estimate of ILC - CMB
            "ilc_ml"       coefficients of the cleaned map, ilc - pred
            "dropped"      fraction of the power of the network output outside 2 <= l <= lmax, for E and B
            "pred_grid"    the network output on the network grid, shape (H, W, 2)
            "target_grid"  ILC - CMB on the network grid, shape (H, W, 2) (the training target)
            "path"         file of the cleaned coefficients, None if not saved
        """
        if self.model is None:
            self.load_model()
        d = self.data_handler
        F, R, _ = d.create_residual_mwss_maps(realisation)
        x = jnp.asarray(np.asarray(d.transform(F)).astype(d.dtype))[None]
        pred_grid = np.asarray(d.inverse_transform(np.asarray(self.model(x))))[0]

        pred = np.zeros((2, hp.Alm.getsize(self.lmax)), dtype=np.complex128)
        dropped = np.zeros(2)
        with jax.experimental.enable_x64():  # the transforms run in double precision, as in the data handler
            for i in range(2):
                flm = np.array(s2fft.forward(np.asarray(pred_grid[..., i], dtype=np.float64), L=d.grid_L,
                                             sampling="mwss", method=d.method, reality=True))
                total = np.sum(np.abs(flm) ** 2)
                flm[:2] = 0.0
                flm = resize_flm(flm, self.lmax + 1)
                dropped[i] = 1.0 - np.sum(np.abs(flm) ** 2) / total if total > 0 else 0.0
                pred[i] = SamplingConverters.mw_alm_2_hp_alm(flm, self.lmax)
        ilc = np.asarray(np.load(d._ilc_alm_path(realisation, self.component)), dtype=np.complex128)
        ilc_ml = ilc - pred

        path = None
        if save:
            path = os.path.join(self.output_dir("EB_alms"), f"{self.component}_r{realisation:04d}.npy")
            np.save(path, ilc_ml)
        return {"ilc": ilc, "pred": pred, "ilc_ml": ilc_ml, "dropped": dropped, "pred_grid": pred_grid,
                "target_grid": np.asarray(R), "path": path}

    def predict_test_set(self, save: bool = True) -> dict:
        """Cleaned E and B coefficients of every held-out test realisation: {realisation: array of shape (2, n_alm)}."""
        outputs = {int(r): self.predict(int(r), save=save)["ilc_ml"] for r in self.data_handler.get_split_indices()["test"]}
        if save:
            print(f"[InferencePolarisation] Saved the test-set predictions to: {self.output_dir('EB_alms')}")
        return outputs

    # ---------------- evaluation ----------------
    def truth(self, realisation: int) -> dict:
        """E and B coefficients (healpy layout, shape (2, n_alm), K) of the true CMB ("cmb") and, where the SILC
        products of the single components exist, of the foreground part ("fg") and the noise part ("noise") of the
        ILC map."""
        d = self.data_handler
        out = {"cmb": d._eb_alm_of_map(d._cmb_path(realisation), "processed CMB map")}
        paths = [d._ilc_alm_path(realisation, name) for name in self.foregrounds + (self.noise,)]
        if all(os.path.exists(path) for path in paths):
            parts = [np.asarray(np.load(path), dtype=np.complex128) for path in paths]
            out["fg"], out["noise"] = sum(parts[:-1]), parts[-1]
        return out

    def evaluate(self, realisations: list | None = None, label: str | None = None, bands: list | None = None,
                 save: bool = True, n_maps: int = 1) -> list:
        """
        Compare the ILC map and the cleaned map with the true CMB, for E and B and per multipole band.

        <a, b> is the mean over the sphere of the product of two maps, restricted to a band:
        sum over the band of (2l + 1) C_l^{ab} / 4 pi. With r = ILC - CMB (the ILC residual) and p the network output,
        one row per realisation, field (E or B) and band holds (powers in uK^2):

            cmb, res_ilc, res_ml    <CMB, CMB>, <r, r> and <r - p, r - p>: the CMB, and the residual before and after
            improvement             1 - res_ml / res_ilc (the accuracy of the training, in map units)
            fg, noise               <f, f> and <n, n> of the two parts of r = f + n: the ILC weights applied to the
                                    foregrounds alone and to the noise alone
            fg_removed,             b_f and b_n of the least-squares fit p = b_f f + b_n n + rest: the fraction of
            noise_removed           each part that the network output holds (1: all of it removed, 0: none)
            spurious                <rest, rest>: power the network adds that is in neither part
            cmb_ilc, cmb_ml         <ILC, CMB> / <CMB, CMB> and the same for the cleaned map: the CMB amplitude in
                                    each map, 1 if unbiased. One realisation scatters around it by chance; the mean
                                    over realisations with different CMB tests that the network removes no CMB
            pred_dropped            in the all-multipoles row: fraction of the power of the network output outside
                                    2 <= l <= lmax, which is not subtracted (see predict)

        The columns add up: res_ilc = fg + noise + 2 <f, n> and
        res_ml = (1 - b_f)^2 fg + (1 - b_n)^2 noise + 2 (1 - b_f)(1 - b_n) <f, n> + spurious.

        Parameters:
            realisations (list): Realisations to evaluate; None for the held-out test split.
            label (str): Name of the output files; default "test" for the test split, "custom" otherwise.
            bands (list): Multipole bands [lo, hi); None for default_bands(lmax). The first rows are all multipoles.
            save (bool): Save the cleaned coefficients, the table, the spectra and the figures.
            n_maps (int): Number of realisations to draw the map figure for.

        Returns:
            list: The rows of the table, one dict per realisation, field and band.
        """
        d = self.data_handler
        split = d.get_split_indices()
        set_of = {int(r): name for name, indices in split.items() for r in indices}
        if realisations is None:
            realisations, label = [int(r) for r in split["test"]], label or "test"
        label = label or "custom"
        bands = [(2, self.lmax + 1)] + list(bands if bands is not None else default_bands(self.lmax))
        weights = (2 * np.arange(self.lmax + 1) + 1) / (4 * np.pi)

        rows, spectra = [], {}
        for count, realisation in enumerate(int(r) for r in realisations):
            out, true = self.predict(realisation, save=save), self.truth(realisation)
            res, p = out["ilc"] - true["cmb"], out["pred"]
            cl = {"cmb": cross_spectra(true["cmb"]), "res_ilc": cross_spectra(res), "res_ml": cross_spectra(res - p),
                  "pred": cross_spectra(p), "res_ilc_x_cmb": cross_spectra(res, true["cmb"]),
                  "pred_x_cmb": cross_spectra(p, true["cmb"]), "ilc": cross_spectra(out["ilc"]),
                  "ilc_ml": cross_spectra(out["ilc_ml"])}
            if "fg" in true:
                f, n = true["fg"], true["noise"]
                cl.update({"fg": cross_spectra(f), "noise": cross_spectra(n), "fg_x_noise": cross_spectra(f, n),
                           "pred_x_fg": cross_spectra(p, f), "pred_x_noise": cross_spectra(p, n)})
                closure = np.sum(weights * cross_spectra(res - f - n)) / np.sum(weights * cl["res_ilc"])
                if closure > 1e-3:
                    print(f"[InferencePolarisation] Warning: the foreground and noise parts do not add up to the ILC "
                          f"residual of realisation {realisation} (relative power of the difference {closure:.1e}).")
            elif count == 0:
                print("[InferencePolarisation] No SILC products of the single components: the residual is not split.")
            for key, value in cl.items():
                spectra.setdefault(key, []).append(value)
            for key, alm in (("cmb", true["cmb"]), ("ilc", out["ilc"]), ("ilc_ml", out["ilc_ml"])):
                spectra.setdefault(key + "_eb", []).append(hp.alm2cl(alm[0], alm[1]))  # E x B of one map

            for i, field in enumerate(FIELDS):
                for lo, hi in bands:
                    s = {key: float(np.sum(weights[lo:hi] * value[i, lo:hi])) for key, value in cl.items()}
                    row = {"realisation": realisation, "set": set_of.get(realisation, ""), "field": field,
                           "ell_min": lo, "ell_max": hi - 1, "cmb": 1e12 * s["cmb"], "res_ilc": 1e12 * s["res_ilc"],
                           "res_ml": 1e12 * s["res_ml"], "improvement": 1.0 - s["res_ml"] / s["res_ilc"],
                           "fg": np.nan, "noise": np.nan, "fg_removed": np.nan, "noise_removed": np.nan,
                           "spurious": np.nan, "cmb_ilc": 1.0 + s["res_ilc_x_cmb"] / s["cmb"],
                           "cmb_ml": 1.0 + (s["res_ilc_x_cmb"] - s["pred_x_cmb"]) / s["cmb"],
                           "pred_dropped": out["dropped"][i] if (lo, hi) == bands[0] else np.nan}
                    if "fg" in s:
                        gram = np.array([[s["fg"], s["fg_x_noise"]], [s["fg_x_noise"], s["noise"]]])
                        overlap = np.array([s["pred_x_fg"], s["pred_x_noise"]])
                        fit = np.linalg.lstsq(gram, overlap, rcond=None)[0]
                        row.update({"fg": 1e12 * s["fg"], "noise": 1e12 * s["noise"], "fg_removed": fit[0],
                                    "noise_removed": fit[1], "spurious": 1e12 * (s["pred"] - fit @ overlap)})
                    rows.append(row)
            totals = rows[-2 * len(bands)], rows[-len(bands)]  # the all-multipoles rows of E and B
            print(f"[InferencePolarisation] r{realisation:04d} ({totals[0]['set']}): residual before -> after in uK^2, "
                  + ", ".join(f"{x['field']} {x['res_ilc']:.4f} -> {x['res_ml']:.4f} ({x['improvement']:+.3f})" for x in totals))
            if save and count < n_maps:
                self._plot_maps(realisation, true["cmb"], res, p,
                                os.path.join(self.output_dir("evaluation"), f"maps_r{realisation:04d}.png"))

        # (n_realisations, 2, lmax + 1) for E and B; (n_realisations, lmax + 1) for the E x B spectra "<map>_eb"
        spectra = {key: np.array(value) for key, value in spectra.items()}
        if save:
            out_dir = self.output_dir("evaluation")
            with open(os.path.join(out_dir, f"metrics_{label}.csv"), "w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            np.savez(os.path.join(out_dir, f"spectra_{label}.npz"), ell=np.arange(self.lmax + 1),
                     realisations=np.array(realisations), **spectra)
            title = f"{label}: mean of {len(realisations)} realisation(s), checkpoint {self.loaded_checkpoint_epoch}"
            plot_spectra({self.method_name: spectra}, os.path.join(out_dir, f"spectra_{label}.png"), title)
            plot_spectra_difference({self.method_name: spectra},
                                    os.path.join(out_dir, f"spectra_difference_{label}.png"), title)
            print(f"[InferencePolarisation] Saved the evaluation to: {out_dir}")
        return rows

    # ---------------- figures ----------------
    def _plot_maps(self, realisation: int, cmb, residual, pred, path: str):
        """E (top) and B (bottom) of one realisation: true CMB, ILC residual, network output, residual after it."""
        nside = HPTools.get_nside_from_lmax(self.lmax)
        panels = [("true CMB", cmb), ("ILC - CMB", residual), ("network output", pred), ("ILC + ML - CMB", residual - pred)]
        fig = plt.figure(figsize=(22, 7))
        for i, field in enumerate(FIELDS):
            maps = [1e6 * hp.alm2map(np.ascontiguousarray(alm[i]), nside, lmax=self.lmax) for _, alm in panels]
            limits = [np.percentile(np.abs(maps[0]), 99.5)] + 3 * [np.percentile(np.abs(maps[1]), 99.5)]
            for j, ((name, _), m, limit) in enumerate(zip(panels, maps, limits)):
                hp.mollview(m, sub=(2, 4, 4 * i + j + 1), title=f"{field}: {name} [r{realisation:04d}]", unit=r"$\mu$K",
                            min=-limit, max=limit, cmap="RdBu_r", format="%.3g", fig=fig.number)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
