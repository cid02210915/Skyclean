# Contributor: Qixing Deng.
# Adapted from: https://github.com/astro-informatics/s2ai
# Original code by: Matthew A. Price, Kevin Mulder, Jason D. McEwen
# License: MIT

import argparse
import subprocess
import json
import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import nnx, serialization
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import s2fft
from s2fft.sampling import s2_samples
import healpy as hp
import functools
import orbax.checkpoint as ocp
import atexit
import re
from pathlib import Path
from datetime import datetime
import os
import shutil

from .model import S2_UNET
from .data import CMBFreeILC
from skyclean.silc.utils import create_dir
from skyclean.silc.file_templates import FileTemplates


_CHECKPOINT_DIR_PATTERN = re.compile(r"^checkpoint_(\d+)$")


def parse_checkpoint_epoch_from_dir(path: str | Path) -> int | None:
    """Return the epoch encoded in a checkpoint_<epoch> directory name."""
    match = _CHECKPOINT_DIR_PATTERN.match(Path(path).name)
    if match is None:
        return None
    return int(match.group(1))


def checkpoint_dir_for_epoch(run_dir: str | Path, epoch: int) -> Path:
    """Return the canonical checkpoint_<epoch> directory inside a run."""
    return Path(run_dir) / f"checkpoint_{int(epoch)}"


def checkpoint_file_for_epoch(run_dir: str | Path, epoch: int) -> Path:
    """Return the canonical checkpoint file path inside a run."""
    return checkpoint_dir_for_epoch(run_dir, epoch) / f"checkpoint_epoch_{int(epoch)}.msgpack"


def find_latest_checkpoint_dir(run_dir: str | Path) -> tuple[Path, int]:
    """Return the latest checkpoint_<epoch> directory inside a run."""
    run_path = Path(run_dir)
    if not run_path.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_path}")
    latest_epoch = -1
    latest_dir = None
    for path in run_path.iterdir():
        if not path.is_dir():
            continue
        epoch = parse_checkpoint_epoch_from_dir(path)
        if epoch is None:
            continue
        if epoch > latest_epoch:
            latest_epoch = epoch
            latest_dir = path
    if latest_dir is None:
        raise FileNotFoundError(f"No checkpoint_<epoch> directories found under: {run_path}")
    return latest_dir, latest_epoch


def resolve_checkpoint_dir(run_dir: str | Path, epoch: int | None = None) -> tuple[Path, int]:
    """Resolve a checkpoint_<epoch> directory inside a run."""
    if epoch is None:
        return find_latest_checkpoint_dir(run_dir)
    ckpt_dir = checkpoint_dir_for_epoch(run_dir, epoch)
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_dir}")
    return ckpt_dir, int(epoch)


def resolve_checkpoint_file(run_dir: str | Path, epoch: int | None = None) -> tuple[Path, int]:
    """Resolve a checkpoint file inside a run."""
    ckpt_dir, resolved_epoch = resolve_checkpoint_dir(run_dir, epoch)
    ckpt_file = checkpoint_file_for_epoch(run_dir, resolved_epoch)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint file does not exist: {ckpt_file}")
    return ckpt_file, resolved_epoch


def resolve_checkpoint_target(path: str | Path, epoch: int | None = None) -> tuple[Path, Path, int]:
    """Resolve a run dir or checkpoint_<epoch> dir to its canonical checkpoint file."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {target}")
    direct_epoch = parse_checkpoint_epoch_from_dir(target)
    if direct_epoch is not None:
        if epoch is not None and int(epoch) != direct_epoch:
            raise FileNotFoundError(
                f"Requested checkpoint epoch {int(epoch)} does not match directory: {target}"
            )
        ckpt_file = checkpoint_file_for_epoch(target.parent, direct_epoch)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"Checkpoint file does not exist: {ckpt_file}")
        return target, ckpt_file, direct_epoch
    ckpt_file, resolved_epoch = resolve_checkpoint_file(target, epoch)
    ckpt_dir = checkpoint_dir_for_epoch(target, resolved_epoch)
    return ckpt_dir, ckpt_file, resolved_epoch


def cast_like(template, restored):
    """Cast every array of a restored checkpoint to the dtype of the matching template leaf, so a checkpoint
    saved in the other precision (--precision 32 / 64) continues in the precision of the current run."""
    return jax.tree.map(lambda t, r: np.asarray(r, dtype=np.asarray(t).dtype), template, restored)


def _get_physical_id(jax_device_id: int = 0) -> str:
    """Map JAX device ID to physical GPU ID using CUDA_VISIBLE_DEVICES."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis:
        ids = [x.strip() for x in vis.split(",") if x.strip()]
        return ids[min(jax_device_id, len(ids) - 1)]
    return str(jax_device_id)


def print_gpu_usage(stage_name: str, jax_device_id: int = 0):
    """Print GPU memory usage for monitoring."""
    gpus = [d for d in jax.devices() if d.platform == "gpu"]
    if not gpus:
        print(f"[GPU Memory] {stage_name}: no GPU visible to JAX")
        return
    jax_device_id = min(jax_device_id, len(gpus) - 1)
    phys_id = _get_physical_id(jax_device_id)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={phys_id}", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        used_mb, total_mb = [float(x) for x in out.split(",")]
        used_gb = used_mb / 1024.0
        total_gb = total_mb / 1024.0
        pct = (used_mb / total_mb) * 100.0 if total_mb > 0 else float("nan")
        print(f"[GPU Memory] {stage_name}: {pct:.2f}% ({used_gb:.2f}/{total_gb:.2f} GB)")
    except Exception as e:
        print(f"[GPU Memory] {stage_name}: failed to query GPU memory ({e!r})")


def _fingerprint(*arrays) -> tuple:
    """Exact checksum of host arrays (sum of their raw words). A training sample is the same bit for bit every time
    it is read, so a different fingerprint means the data changed on the way from disk to the training step."""
    return tuple(int(np.ascontiguousarray(a).view(f"u{a.dtype.itemsize}").sum(dtype=np.uint64)) for a in arrays)


def _describe_difference(bad: np.ndarray, good: np.ndarray) -> str:
    """Where and how `bad` differs from `good` (same shape): count, extent in the flattened array, size of the values."""
    bad, good = bad.ravel(), good.ravel()
    idx = np.flatnonzero(bad != good)  # nan != nan, so non-finite entries count as differences
    if idx.size == 0:
        return "no value differs"
    values = bad[idx]
    finite = values[np.isfinite(values)]
    largest = f"{np.abs(finite).max():.3g}" if finite.size else "none finite"
    return (f"{idx.size} of {bad.size} values differ (flat index {idx[0]}..{idx[-1]}), "
            f"{values.size - finite.size} non-finite, max |value| {largest} (clean max {np.abs(good).max():.3g})")


def resolve_filter_type(filter_type: str | None, N_directions: int = 1) -> str:
    """Resolve the DISCO filter type, deriving it from the wavelet directionality."""
    if filter_type in (None, "auto"):
        return "axisymmetric" if int(N_directions) == 1 else "directional"
    return str(filter_type)


class Train:
    def __init__(self, extract_comp: str, component: str, frequencies: list, realisations: int,
                 lmax: int = 1024, N_directions: int = 1, lam: float = 2.0, nsamp: int = 1200, deproject: list | None = None,
                 pcilc_eps: float | None = None,
                 batch_size: int = 32, split: list = [0.8, 0.1, 0.1], epochs: int = 120,
                 learning_rate: float = 1e-3, momentum: float = 0.9, chs: list = None, rngs: nnx.Rngs = nnx.Rngs(0),
                 directory: str = "data/", resume_training: bool = False, loss_tag: str | None = 'pixel',
                 random_generator: bool = False, eval_every: int = 1, eval_steps: int = -1,
                 prefetch: bool = False, run_id: str | None = None,
                 early_stopping_patience: int = 2, early_stopping_min_delta: float = 1e-3,
                 filter_type: str | None = "auto", mask_index: int | None = None, residual_mask: int | None = None,
                 precision: int = 32, shuffle: bool = False, shuffle_seed: int = 0):

        self.component = component
        self.extract_comp = extract_comp
        self.frequencies = frequencies
        self.realisations = realisations
        self.lmax = lmax
        self.N_directions = N_directions
        self.lam = lam
        self.nsamp = nsamp
        self.batch_size = batch_size
        self.split = split
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.chs = chs if chs is not None else [512, 256, 128, 64]
        self.rngs = rngs
        self.directory = directory
        self.resume_training = resume_training
        self.loss_tag = (loss_tag or "pixel").lower()
        self.eval_every = eval_every
        self.eval_steps = eval_steps
        self.prefetch = prefetch
        self.shuffle = shuffle  # new order of the training realisations every epoch (seeded by shuffle_seed)
        self.run_id = (run_id or datetime.now().strftime("%Y%m%d_%H%M%S")).strip()
        self.filter_type = resolve_filter_type(filter_type, N_directions)
        self.deproject = deproject  # components deprojected by the cILC inputs, e.g. ["tsz"]; None for the plain ILC
        self.pcilc_eps = pcilc_eps
        self.early_stopping_patience = early_stopping_patience # how many epochs to wait for improvement before stopping
        self.early_stopping_min_delta = early_stopping_min_delta # minimum improvement in eval loss to reset patience counter

        if self.loss_tag not in {"pixel", "harmonic"}:
            raise ValueError(f"Unsupported loss_tag={self.loss_tag!r}. Use 'pixel' or 'harmonic'.")
        if self.eval_every < 1:
            raise ValueError(f"eval_every must be >= 1, got {self.eval_every}.")
        if self.early_stopping_patience < 1:
            raise ValueError(
                f"early_stopping_patience must be >= 1, got {self.early_stopping_patience}."
            )
        if self.early_stopping_min_delta < 0:
            raise ValueError(
                f"early_stopping_min_delta must be >= 0, got {self.early_stopping_min_delta}."
            )
        if not self.run_id:
            raise ValueError("run_id cannot be empty.")
        self.random_generator = random_generator

        self.dataset = self._build_dataset(extract_comp=extract_comp, component=component, frequencies=frequencies,
                                           realisations=realisations, lmax=lmax, N_directions=N_directions, lam=lam,
                                           nsamp=nsamp, deproject=deproject, pcilc_eps=pcilc_eps,
                                           batch_size=batch_size, split=split, directory=directory,
                                           random=random_generator, prefetch=prefetch,
                                           produce_residuals=False, run_id=self.run_id,
                                           frozen_stats=resume_training,  # a resumed run must keep the statistics its checkpoint saw
                                           mask_index=mask_index,  # mask of the masked loss: None = Planck 2018 common mask
                                           residual_mask=residual_mask,  # or ILC residual mask K
                                           precision=precision,  # 32 or 64: data and network precision (sets jax_enable_x64)
                                           shuffle=shuffle, shuffle_seed=shuffle_seed)

        self.model_dir = os.path.abspath(self._model_dir_path())
        os.makedirs(self.model_dir, exist_ok=True)

    def _build_dataset(self, **kwargs):
        """The data handler of the run (TrainWavelet builds the handler of one wavelet block instead)."""
        return CMBFreeILC(**kwargs)

    def _model_dir_path(self) -> str:
        """Folder of the run's checkpoints, log and statistics: ML/models/<run_id> (overridden by TrainWavelet)."""
        return os.path.join(FileTemplates(self.directory).output_directories["ml_models"], self.run_id)

    def _build_model(self, L: int):
        """The network of the run at band-limit L (TrainPolarisation builds it with its own input and output channels)."""
        return S2_UNET(L, len(self.frequencies), chs=self.chs, filter_type=self.filter_type, rngs=self.rngs)

    @staticmethod
    def clear_gpu_cache():
        """Clear JAX and Python GC cache to free GPU memory."""
        import gc
        print("[GPU Memory] Clearing cache...")
        jax.clear_caches()
        gc.collect()
        jax.block_until_ready(jnp.array([1.0]))
        print("[GPU Memory] Cache cleared")

    # ========== 核心：100%兼容flax 0.10.6的Checkpoint逻辑 ==========
    def _get_ckpt_path(self, epoch: int) -> Path:
        """Get path for checkpoint file."""
        return self._get_epoch_output_dir(epoch) / f"checkpoint_epoch_{epoch}.msgpack"

    def _get_epoch_output_dir(self, epoch: int) -> Path:
        """Get the per-epoch output directory used for plots and exported checkpoints."""
        return Path(self.model_dir) / f"checkpoint_{epoch}"

    def _find_latest_checkpoint(self) -> tuple[Path | None, int]:
        """Find the latest saved checkpoint in the run directory or nested epoch folders."""
        try:
            latest_file, latest_epoch = resolve_checkpoint_file(self.model_dir)
        except FileNotFoundError:
            return None, 0
        return latest_file, latest_epoch

    def _export_checkpoint_to_epoch_dir(self, checkpoint_path: Path, epoch: int) -> Path:
        """Copy a checkpoint into the canonical checkpoint_<epoch> directory."""
        outdir = self._get_epoch_output_dir(epoch)
        outdir.mkdir(parents=True, exist_ok=True)
        dst_ckpt = self._get_ckpt_path(epoch)
        if checkpoint_path.resolve() != dst_ckpt.resolve():
            shutil.copy2(checkpoint_path, dst_ckpt)
        return dst_ckpt

    def save_model(self, model, optimizer, epoch) -> bool:
        """用flax原生serialization保存，彻底解决版本兼容问题"""
        try:
            # 1. 拆分模型和优化器，拿到纯state
            _, state = nnx.split((model, optimizer))
            pure_state = nnx.to_pure_dict(state)

            # 2. 构建checkpoint字典
            ckpt_data = {
                "model": pure_state[0],
                "opt": pure_state[1],
                "epoch": epoch,
            }

            # 3. 只用你环境里绝对有的flax.serialization保存
            bytes_data = serialization.to_bytes(ckpt_data)

            ckpt_path = Path(self.model_dir) / "checkpoint_latest.msgpack"
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            with open(ckpt_path, "wb") as f:
                f.write(bytes_data)

            return True
        except Exception as e:
            print(f"[ERROR] Checkpoint save failed at epoch {epoch}: {e}")
            import traceback
            traceback.print_exc()  # 打印完整报错，方便排查
            return False

    def load_model_for_training(self, model, optimizer) -> int:
        """Load the newest checkpoint (flax 0.10.6 compatible).

        Candidates are the per-epoch checkpoint_latest.msgpack left by an interrupted run and the
        latest completed checkpoint_<epoch> directory; whichever holds the higher epoch wins.
        """
        # Build the template from the joint split because the serialized optimizer
        # state shape differs from splitting the optimizer in isolation.
        _, empty_state = nnx.split((model, optimizer))
        pure_state = nnx.to_pure_dict(empty_state)
        template = {
            "model": pure_state[0],
            "opt": pure_state[1],
            "epoch": 0
        }

        candidates = []  # (path, epoch expected from the directory name or None)
        root_latest = Path(self.model_dir) / "checkpoint_latest.msgpack"
        if root_latest.is_file():
            candidates.append((root_latest, None))
        try:
            _, dir_file, dir_epoch = resolve_checkpoint_target(self.model_dir)
            candidates.append((dir_file, dir_epoch))
        except FileNotFoundError:
            pass
        if not candidates:
            raise FileNotFoundError(f"[Checkpoint] Resume requested but no checkpoint could be resolved under: {self.model_dir}")

        best = None  # (epoch, path, restored)
        for path, expected_epoch in candidates:
            try:
                with open(path, "rb") as f:
                    restored = cast_like(template, serialization.from_bytes(template, f.read()))
            except Exception as e:
                raise RuntimeError(f"[Checkpoint] Failed to load resume checkpoint from {path}") from e
            restored_epoch = int(restored["epoch"])
            if expected_epoch is not None and restored_epoch != int(expected_epoch):
                raise ValueError(
                    f"[Checkpoint] Loaded epoch {restored_epoch} does not match latest detected epoch {expected_epoch} "
                    f"from {path}")
            if best is None or restored_epoch > best[0]:
                best = (restored_epoch, path, restored)
        restored_epoch, latest_file, restored = best
        print(f"[Checkpoint] Loading from {latest_file}")

        try:
            # Restore each piece into the joint split layout saved in the checkpoint.
            nnx.replace_by_pure_dict(empty_state[0], restored["model"])
            nnx.replace_by_pure_dict(empty_state[1], restored["opt"])
            nnx.update((model, optimizer), empty_state)

            print(f"[Checkpoint] Loaded successfully from epoch {restored_epoch}")
            return restored_epoch

        except Exception as e:
            raise RuntimeError(f"[Checkpoint] Failed to load resume checkpoint from {latest_file}") from e

    # ========== 补全所有辅助方法 ==========
    def save_run_config(self, config: dict) -> str:
        """Save training configuration to config.json for reproducibility."""
        os.makedirs(self.model_dir, exist_ok=True)
        path = os.path.join(self.model_dir, "config.json")

        payload = dict(config)
        payload["run_id"] = self.run_id
        payload["model_dir"] = self.model_dir
        payload["filter_type"] = self.filter_type
        payload["created_at"] = datetime.now().isoformat(timespec="seconds")

        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)

        print(f"[Config] Saved to {path}")
        return path

    def _training_log_path(self) -> str:
        """Get path for training log file."""
        return os.path.join(self.model_dir, "training_log.npy")

    def _load_training_log(self) -> dict | None:
        """Load existing training log if available."""
        p = self._training_log_path()
        if not os.path.exists(p):
            return None

        try:
            obj = np.load(p, allow_pickle=True).item()
            if not isinstance(obj, dict):
                return None

            needed = {"train_loss", "train_accuracy", "eval_loss", "eval_accuracy"}
            if not needed.issubset(set(obj.keys())):
                return None

            return obj
        except Exception as e:
            print(f"[WARN] Failed to load training log: {e}")
            return None

    def _save_training_log(self, metrics_history: dict) -> None:
        """Save training metrics history to disk."""
        os.makedirs(self.model_dir, exist_ok=True)
        np.save(self._training_log_path(), metrics_history)

    def _early_stopping_state_from_history(self, metrics_history: dict) -> tuple[float, int, int | None]:
        """Recover early-stopping state from saved validation-loss history."""
        best_eval_loss = float("inf")
        epochs_without_improvement = 0
        best_epoch = None

        eval_losses = metrics_history.get("eval_loss", [])
        for epoch, loss in enumerate(eval_losses, start=1):
            if not np.isfinite(loss):
                continue
            if loss < best_eval_loss - self.early_stopping_min_delta:
                best_eval_loss = float(loss)
                epochs_without_improvement = 0
                best_epoch = epoch
            else:
                epochs_without_improvement += 1

        return best_eval_loss, epochs_without_improvement, best_epoch

    def _finalize_training_outputs(
        self,
        metrics_history: dict,
        model,
        optimizer,
        test_batch,
        test_realisation_ids,
        final_epoch: int,
        latest_checkpoint_epoch: int | None,
        latest_checkpoint_saved: bool,
        best_epoch: int | None,
    ) -> None:
        """Persist final plots, logs, and the selected checkpoint directory."""
        outdir = os.path.join(self.model_dir, f"checkpoint_{final_epoch}")
        os.makedirs(outdir, exist_ok=True)

        np.save(os.path.join(outdir, "training_log.npy"), metrics_history)
        # the checkpoint is exported before the plots, so a plotting error cannot leave the run without it
        if latest_checkpoint_saved and latest_checkpoint_epoch is not None:
            latest_ckpt = Path(self.model_dir) / "checkpoint_latest.msgpack"
            self._export_checkpoint_to_epoch_dir(latest_ckpt, final_epoch)
            if latest_ckpt.is_file():
                latest_ckpt.unlink()

        try:
            self.plot_training_metrics(metrics_history)
        except Exception as e:
            print(f"[Plot] WARNING: the training-metrics plot failed ({type(e).__name__}: {e}); continuing.")
        if test_batch is not None and len(test_realisation_ids) > 0:
            try:
                self.plot_examples(
                    metrics_history,
                    model,
                    test_batch,
                    test_realisation_ids,
                    n_examples=self.batch_size,
                )
            except Exception as e:
                print(f"[Plot] WARNING: the prediction-examples plot failed ({type(e).__name__}: {e}); continuing.")
        else:
            print("[Plot] Skipping final example plot because the test split is empty.")

        summary = {
            "final_epoch": final_epoch,
            "best_epoch": best_epoch,
            "latest_checkpoint_epoch": latest_checkpoint_epoch,
        }
        # Save summary to JSON for easy reference and potential programmatic access
        summary_path = Path(outdir) / "checkpoint_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)

    # ========== Loss & Accuracy Functions ==========
    @staticmethod
    def pix_loss_fn_from_pred(pred_residuals, residuals, norm_quad_weights, mask_mwss):
        """Pixel-wise loss function."""
        diff_sq = (pred_residuals - residuals) ** 2
        mask = jnp.asarray(mask_mwss)

        if mask.ndim == 2:
            mask = mask[None, :, :, None]
        elif mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask[None, :, :, :]
        else:
            raise ValueError(f"Unexpected mask shape: {mask.shape}")

        w_t = jnp.asarray(norm_quad_weights)[None, :, None, None]
        weights = w_t * mask
        num = jnp.sum(diff_sq * weights)
        den = jnp.sum(weights) + 1e-12
        return num / den

    @staticmethod
    def pix_acc_fn_from_pred(pred_residuals, residuals, norm_quad_weights, mask_mwss):
        """Pixel-wise accuracy function."""
        delta_ilc = residuals
        pred_delta_ilc = pred_residuals
        mask = jnp.asarray(mask_mwss)

        if mask.ndim == 2:
            mask = mask[None, :, :, None]
        elif mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask[None, :, :, :]
        else:
            raise ValueError(f"Unexpected mask shape: {mask.shape}")

        w_t = jnp.asarray(norm_quad_weights)[None, :, None, None]
        weights = w_t * mask

        diff_ilc_sq = delta_ilc ** 2
        mse_ilc = jnp.sum(diff_ilc_sq * weights) / (jnp.sum(weights) + 1e-24)

        diff_clean_sq = (delta_ilc - pred_delta_ilc) ** 2
        mse_clean = jnp.sum(diff_clean_sq * weights) / (jnp.sum(weights) + 1e-24)

        return 1.0 - mse_clean / mse_ilc

    @staticmethod
    def harm_loss_fn_from_pred(pred_residuals, residuals, norm_quad_weights, mask_mwss, L: int = 1024):
        """Harmonic domain loss function (MWSS sampling, batched over axis 0)."""
        mask = jnp.asarray(mask_mwss)

        if mask.ndim == 2:
            mask = mask[:, :, None]
        elif mask.ndim == 3 and mask.shape[-1] == 1:
            pass
        else:
            raise ValueError(f"Unexpected mask shape: {mask.shape}")

        pred_residuals = pred_residuals * mask
        residuals = residuals * mask
        pred_maps = pred_residuals[..., 0]
        target_maps = residuals[..., 0]

        # Maps are MWSS sampled (L+1, 2L); vmap once over the batch axis.
        forward = functools.partial(s2fft.forward, L=L, sampling="mwss", method="jax_cuda")
        forward_b = jax.vmap(forward, in_axes=0, out_axes=0)

        pred_spec = forward_b(pred_maps)
        target_spec = forward_b(target_maps)
        losses = optax.l2_loss(jnp.abs(target_spec), jnp.abs(pred_spec))
        return jnp.mean(losses)

    @staticmethod
    def harm_acc_fn_from_pred(pred_residuals, residuals, norm_quad_weights, mask_mwss, L):
        """Harmonic domain accuracy function (MWSS sampling, batched over axis 0)."""
        delta_ilc = residuals
        pred_delta_ilc = pred_residuals
        mask = jnp.asarray(mask_mwss)

        if mask.ndim == 2:
            mask = mask[None, :, :, None]
        elif mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask[None, :, :, :]
        else:
            raise ValueError(f"Unexpected mask shape: {mask.shape}")

        delta_ilc = delta_ilc * mask
        pred_delta_ilc = pred_delta_ilc * mask
        delta_ilc_maps = delta_ilc[..., 0]
        pred_delta_ilc_maps = pred_delta_ilc[..., 0]

        # Maps are MWSS sampled (L+1, 2L); vmap once over the batch axis.
        forward = functools.partial(s2fft.forward, L=L, sampling="mwss", method="jax_cuda")
        forward_batch = jax.vmap(forward, in_axes=0, out_axes=0)

        alm_ilc = forward_batch(delta_ilc_maps)
        alm_pred = forward_batch(pred_delta_ilc_maps)
        mse_ilc = jnp.mean(jnp.abs(alm_ilc) ** 2)
        mse_clean = jnp.mean((jnp.abs(alm_ilc) - jnp.abs(alm_pred)) ** 2)
        return 1.0 - mse_clean / (mse_ilc + 1e-24)

    def loss_and_acc_fn(self, model, images, residuals, norm_quad_weights, mask_mwss):
        """Compute loss and accuracy based on loss_tag."""
        pred_residuals = model(images)

        if self.loss_tag == "pixel":
            loss = Train.pix_loss_fn_from_pred(pred_residuals, residuals, norm_quad_weights, mask_mwss)
            accuracy = Train.pix_acc_fn_from_pred(pred_residuals, residuals, norm_quad_weights, mask_mwss)
        else:
            loss = Train.harm_loss_fn_from_pred(pred_residuals, residuals, norm_quad_weights, mask_mwss,
                                                L=self.lmax + 1)
            accuracy = Train.harm_acc_fn_from_pred(pred_residuals, residuals, norm_quad_weights, mask_mwss,
                                                   L=self.lmax + 1)

        return loss, accuracy

    # ========== Training & Evaluation Steps ==========
    @functools.partial(jax.jit, static_argnums=0)
    def train_step(self, graphdef, state, images, residuals, norm_quad_weights, mask_mwss, host_power):
        """Single training step (JIT compiled).

        The update is applied only if the loss and the gradient are finite and the batch on the device has the power
        (mean square of the input and of the target) that was measured on the host before the transfer, host_power.
        Otherwise the weights, the optimizer state and the metrics come back unchanged: one bad batch costs one step
        instead of turning every weight into nan. Also returns
        [loss, gradient norm, input power, target power, applied (1 or 0)] of this step.
        """
        old_state = state
        model, optimizer, metrics = nnx.merge(graphdef, state)
        model.train()

        (loss, accuracy), grads = nnx.value_and_grad(self.loss_and_acc_fn, has_aux=True)(
            model, images, residuals, norm_quad_weights, mask_mwss
        )
        grad_norm = optax.global_norm(grads)
        # mean over one axis first: short sums keep the single-precision result accurate to ~1e-7
        power = jnp.stack([jnp.mean(jnp.mean(jnp.square(b), axis=2)) for b in (images, residuals)])
        applied = (jnp.isfinite(loss) & jnp.isfinite(grad_norm)
                   & jnp.all(jnp.abs(power - host_power) <= 1e-3 * host_power))  # False when either power is nan

        optimizer.update(grads)
        metrics.update(loss=loss, accuracy=accuracy)
        _, state = nnx.split((model, optimizer, metrics))
        # keep the old value of everything the step changed unless the step is applied (constants pass through)
        state = jax.tree.map(lambda new, old: new if new is old else jnp.where(applied, new, old), state, old_state)
        return state, jnp.stack([loss, grad_norm, power[0], power[1], applied.astype(loss.dtype)])

    @functools.partial(jax.jit, static_argnums=0)
    def eval_step(self, graphdef, state, images, residuals, norm_quad_weights, mask_mwss):
        """Single evaluation step (JIT compiled)."""
        model, optimizer, metrics = nnx.merge(graphdef, state)
        model.eval()

        loss, accuracy = self.loss_and_acc_fn(model, images, residuals, norm_quad_weights, mask_mwss)
        metrics.update(loss=loss, accuracy=accuracy)
        _, state = nnx.split((model, optimizer, metrics))
        return state

    def _verify_batch(self, batch_x, batch_y, realisations, known_samples: set, where: str):
        """Check on the host that every sample of a training batch is what the disk holds, before it goes to the GPU.

        A sample is trusted once two independent reads agree bit for bit; its fingerprint is then kept in
        known_samples, so from the second epoch on the check is one checksum per sample. A delivered sample that is
        not known is read again directly: if the reads disagree the difference is printed and the clean read replaces
        the delivered one. Returns (batch_x, batch_y, usable); usable is False when no two reads of a sample agree.
        """
        for i, realisation in enumerate(realisations):
            delivered = _fingerprint(batch_x[i], batch_y[i])
            if delivered in known_samples:
                continue
            fresh = self._reload_sample(realisation)
            if _fingerprint(*fresh) == delivered:
                known_samples.add(delivered)
                continue
            print(f"[Guard] {where}: realisation {int(realisation)} arrived different from a fresh read | "
                  f"input: {_describe_difference(batch_x[i], fresh[0])} | "
                  f"target: {_describe_difference(batch_y[i], fresh[1])}")
            if _fingerprint(*fresh) not in known_samples:
                again = self._reload_sample(realisation)
                if _fingerprint(*again) == delivered:  # the first fresh read was the odd one
                    print(f"[Guard] {where}: a second fresh read agrees with the delivered sample; keeping it.")
                    known_samples.add(delivered)
                    continue
                if _fingerprint(*again) != _fingerprint(*fresh):
                    print(f"[Guard] {where}: three reads of realisation {int(realisation)} all differ; batch not used.")
                    return batch_x, batch_y, False
                known_samples.add(_fingerprint(*fresh))
            print(f"[Guard] {where}: the fresh read is the trusted version of realisation {int(realisation)}; using it.")
            batch_x, batch_y = np.array(batch_x), np.array(batch_y)
            batch_x[i], batch_y[i] = fresh
        return batch_x, batch_y, True

    def _reload_sample(self, realisation):
        """Read one training sample (input, target) straight from the dataset, outside the tf.data pipeline."""
        F, R = next(self.dataset._data_generator([realisation], random=False))
        return np.asarray(F), np.asarray(R)

    # ========== Main Training Procedure ==========
    def execute_training_procedure(self, masked: bool = False):
        """Execute full training pipeline."""
        print("[Train] Starting training procedure...")
        print(f"[Train] Run ID: {self.run_id} | Epochs: {self.epochs} | Batch size: {self.batch_size}")
        Train.clear_gpu_cache()

        L = self.lmax + 1
        print_gpu_usage("Before dataset creation")
        print("[Data] Constructing CMB-Free ILC dataset...")

        train_ds, val_ds, test_ds, n_train, n_val, n_test, drop_remainder_val, drop_remainder_test = self.dataset.prepare_data()
        split_indices = self.dataset.get_split_indices()

        print(f"[Data] Prefetch {'enabled' if self.prefetch else 'disabled'}.")
        print(f"[Data] Shuffle of the training order {'enabled' if self.shuffle else 'disabled'}.")

        print(f"[Data] Dataset ready - Train: {n_train} samples | Validation: {n_val} samples | Test: {n_test} samples")
        print(
            "[Data] Persisted split IDs - "
            f"Train: {len(split_indices['train'])} | "
            f"Validation: {len(split_indices['val'])} | "
            f"Test: {len(split_indices['test'])}"
        )
        print_gpu_usage("After dataset creation")

        if n_val == 0:
            raise ValueError("Validation set is empty! Increase realisations or adjust split.")
        if n_test == 0:
            print("[WARN] Test set is empty. Final blind evaluation is not available for this split.")

        training_batches_per_epoch = n_train // self.batch_size
        validation_batches_per_epoch = n_val // self.batch_size if drop_remainder_val else (
            n_val + self.batch_size - 1
        ) // self.batch_size

        train_iter, val_iter = iter(tfds.as_numpy(train_ds)), iter(tfds.as_numpy(val_ds))

        model = self._build_model(L)
        print(f"[Model] Channel configuration: {self.chs} | filter_type: {self.filter_type}")
        print_gpu_usage("After model creation")

        optimizer = nnx.Optimizer(model, optax.adam(self.learning_rate))
        print_gpu_usage("After optimizer creation")

        # Resume training setup
        start_epoch = 1
        metrics_history = {
            "train_loss": [], "train_accuracy": [],
            "eval_loss": [], "eval_accuracy": []
        }

        if self.resume_training:
            loaded_epoch = self.load_model_for_training(model, optimizer)
            start_epoch = loaded_epoch + 1
            loaded_history = self._load_training_log()
            if loaded_history:
                # Align the log with the loaded checkpoint: drop entries from epochs beyond it
                # (e.g. an interrupted run) and pad with NaN if the log is shorter.
                for key in metrics_history:
                    values = [float(v) for v in loaded_history[key][:loaded_epoch]]
                    if len(values) != len(loaded_history[key]):
                        print(f"[Train] Truncated {key} history from {len(loaded_history[key])} to {loaded_epoch} entries")
                    values += [float("nan")] * (loaded_epoch - len(values))
                    metrics_history[key] = values
                print(f"[Train] Resumed metrics history from epoch {loaded_epoch}")
            if loaded_epoch >= self.epochs:
                print(
                    f"[Train] Resume checkpoint already reached epoch {loaded_epoch}, "
                    f"which is >= requested total epochs {self.epochs}. Nothing to do."
                )
                return

        best_eval_loss, epochs_without_improvement, best_epoch = self._early_stopping_state_from_history(
            metrics_history)
        best_checkpoint_saved = best_epoch is not None
        latest_checkpoint_epoch = None
        latest_checkpoint_saved = False
        final_epoch = start_epoch - 1
        diverged = False

        metrics = nnx.MultiMetric(loss=nnx.metrics.Average("loss"), accuracy=nnx.metrics.Average("accuracy"))

        test_batch = next(iter(test_ds)) if n_test > 0 else None
        test_realisation_ids = split_indices["test"]
        norm_quad_weights = model.input_conv.conv.quad_weights.value / (4 * L)
        graphdef, state = nnx.split((model, optimizer, metrics))

        # Mask configuration: the model always sees the full sky; only the loss/accuracy are restricted to the
        # mask (pixel loss: weights = quadrature weights * mask; harmonic loss: spectra of the masked maps).
        _, by0 = next(iter(tfds.as_numpy(train_ds.take(1))))
        if not masked:
            mask_mwss = jnp.ones_like(jnp.asarray(by0[0][..., :1]), dtype=self.dataset.dtype)  # (H, W, 1): one mask for every output channel
            print(f"[Mask] Training WITHOUT mask (shape: {mask_mwss.shape})")
        else:
            # mask on the MWSS grid as (H, W, 1), in the data precision: bilinear interpolation of the HEALPix mask, values kept in [0, 1]
            L = self.dataset.lmax + 1
            theta, phi = np.meshgrid(s2_samples.thetas(L, "mwss"), s2_samples.phis_equiang(L, "mwss"), indexing="ij")
            mask_mwss = np.clip(hp.get_interp_val(self.dataset.mask_hp(), theta.ravel(), phi.ravel()).reshape(theta.shape), 0.0, 1.0)
            mask_mwss = jnp.asarray(mask_mwss[..., None].astype(self.dataset.dtype), dtype=self.dataset.dtype)
            if mask_mwss.shape != by0[0].shape:
                raise ValueError(f"Mask shape {mask_mwss.shape} does not match the target maps {by0[0].shape}.")
            mask_name = "the Planck common mask" if self.dataset.mask_index is None else f"mask {int(self.dataset.mask_index):02d}"
            if self.dataset.residual_mask is not None:
                mask_name = f"ILC residual mask {int(self.dataset.residual_mask):02d}"
            print(f"[Mask] Training WITH {mask_name} (shape: {mask_mwss.shape})")

        print_gpu_usage("Before training loop")

        # Guard against bad batches (see _verify_batch and train_step). The host check needs repeatable samples and
        # the order of the current pass, so it is off for random maps and with prefetch (which reads ahead).
        verify_host = not (self.random_generator or self.prefetch)
        known_samples = set()
        train_ids = np.asarray(split_indices["train"])

        for epoch in range(start_epoch, self.epochs + 1):
            # Training phase
            step_records = []  # (step, realisations, host power, device diagnostics) of every dispatched step
            for step in range(training_batches_per_epoch):
                batch_x, batch_y = next(train_iter)
                order = self.dataset._train_order if self.dataset.shuffle else train_ids
                realisations = order[step * self.batch_size:(step + 1) * self.batch_size]
                if verify_host:
                    batch_x, batch_y, usable = self._verify_batch(
                        batch_x, batch_y, realisations, known_samples, f"epoch {epoch} step {step}")
                    if not usable:
                        continue
                host_power = np.array([np.square(b).mean(axis=2, dtype=np.float64).mean() for b in (batch_x, batch_y)],
                                      dtype=batch_y.dtype)  # summed in double
                state, step_diag = self.train_step(graphdef, state, jnp.asarray(batch_x), jnp.asarray(batch_y),
                                                   norm_quad_weights, mask_mwss, jnp.asarray(host_power))
                step_records.append((step, realisations, host_power, step_diag))

                if epoch == 1 and step == 0:
                    print_gpu_usage("After first training step")

            for step, realisations, host_power, step_diag in step_records:
                loss, grad_norm, power_x, power_y, applied = np.asarray(step_diag)
                if not applied:
                    print(f"[Guard] epoch {epoch} step {step}: update skipped | loss {loss:.4g} | gradient norm "
                          f"{grad_norm:.4g} | power (input, target) on device {power_x:.6g}, {power_y:.6g} | "
                          f"on host {host_power[0]:.6g}, {host_power[1]:.6g} | realisations {realisations.tolist()}")

            nnx.update((model, optimizer, metrics), state)
            train_iter = iter(tfds.as_numpy(train_ds))

            # Record training metrics
            train_metrics = metrics.compute()
            for metric, value in train_metrics.items():
                metrics_history[f"train_{metric}"].append(float(np.asarray(value))) # convert JAX array to float
            metrics.reset()
            # The jitted `state` carries the metric totals; re-split so the reset takes effect there too.
            _, state = nnx.split((model, optimizer, metrics))

            # Evaluation phase
            do_eval = (epoch % self.eval_every == 0)
            if do_eval:
                eval_batches = validation_batches_per_epoch if self.eval_steps <= 0 else min(
                    self.eval_steps, validation_batches_per_epoch
                )

                for _ in range(eval_batches):
                    batch_x, batch_y = next(val_iter)
                    state = self.eval_step(graphdef, state, jnp.asarray(batch_x), jnp.asarray(batch_y),
                                           norm_quad_weights, mask_mwss)

                nnx.update((model, optimizer, metrics), state)
                val_iter = iter(tfds.as_numpy(val_ds))

                eval_metrics = metrics.compute()
                for metric, value in eval_metrics.items():
                    metrics_history[f"eval_{metric}"].append(float(np.asarray(value))) # convert JAX array to float
                metrics.reset()
                _, state = nnx.split((model, optimizer, metrics))

                current_eval_loss = metrics_history["eval_loss"][-1]
                if current_eval_loss < best_eval_loss - self.early_stopping_min_delta:
                    best_eval_loss = current_eval_loss
                    epochs_without_improvement = 0
                    best_epoch = epoch
                    best_checkpoint_saved = True
                    print(f"[EarlyStopping] New best val loss {best_eval_loss:.6f} at epoch {epoch}.")
                else:
                    epochs_without_improvement += 1
                    print(
                        f"[EarlyStopping] No val-loss improvement at epoch {epoch} "
                        f"({epochs_without_improvement}/{self.early_stopping_patience}); "
                        f"best={best_eval_loss:.6f}, current={current_eval_loss:.6f}, "
                        f"min_delta={self.early_stopping_min_delta:.1e}"
                    )

                eval_loss = f"{current_eval_loss:.3f}"
                eval_acc = f"{metrics_history['eval_accuracy'][-1]:.3f}"
            else:
                metrics_history["eval_loss"].append(float("nan"))
                metrics_history["eval_accuracy"].append(float("nan"))
                eval_loss = "nan"
                eval_acc = "nan"

            # Print progress
            print(
                f"[Train] Epoch {epoch:03d}/{self.epochs:03d}: "
                f"Train Loss = {metrics_history['train_loss'][-1]:.3f} | "
                f"Val Loss = {eval_loss} | "
                f"Train Acc = {metrics_history['train_accuracy'][-1]:.3f} | "
                f"Val Acc = {eval_acc}"
                f"{'' if do_eval else f' (eval skipped, eval_every={self.eval_every})'}"
            )
            print_gpu_usage(f"After epoch {epoch}")

            # Stop before the checkpoint is overwritten so the last finite epoch survives on disk.
            if not np.isfinite(metrics_history["train_loss"][-1]):
                print(
                    f"[Train] ABORT: non-finite train loss at epoch {epoch}; "
                    f"keeping the epoch-{final_epoch} checkpoint and stopping."
                )
                for values in metrics_history.values():
                    values.pop()
                diverged = True
                break

            # Save intermediate log
            self._save_training_log(metrics_history)
            self.save_model(model, optimizer, epoch)
            final_epoch = epoch

            if do_eval and epochs_without_improvement >= self.early_stopping_patience:
                print(
                    f"[EarlyStopping] Stopping at epoch {epoch} after "
                    f"{epochs_without_improvement} non-improving validation checks. "
                    f"Best epoch: {best_epoch}, best val loss: {best_eval_loss:.6f}"
                )
                break

        if diverged:
            # Reload the last finite epoch so the plots and exported checkpoint use good weights.
            try:
                restored_epoch = self.load_model_for_training(model, optimizer)
            except FileNotFoundError as e:
                raise RuntimeError("[Train] Non-finite loss before any checkpoint was saved; nothing to keep.") from e
            if restored_epoch != final_epoch:
                raise RuntimeError(
                    f"[Train] Restored epoch {restored_epoch} does not match last finite epoch {final_epoch}.")
            # Absent when the abort hit the first epoch after a resume: that epoch's directory already holds its file.
            latest_checkpoint_saved = (Path(self.model_dir) / "checkpoint_latest.msgpack").is_file()
        else:
            latest_checkpoint_saved = self.save_model(model, optimizer, final_epoch)
        latest_checkpoint_epoch = final_epoch if latest_checkpoint_saved else None

        if not best_checkpoint_saved:
            best_epoch = final_epoch
            best_checkpoint_saved = latest_checkpoint_saved

        self._finalize_training_outputs(
            metrics_history=metrics_history,
            model=model,
            optimizer=optimizer,
            test_batch=test_batch,
            test_realisation_ids=test_realisation_ids,
            final_epoch=final_epoch,
            latest_checkpoint_epoch=latest_checkpoint_epoch,
            latest_checkpoint_saved=latest_checkpoint_saved,
            best_epoch=best_epoch,
        )
        print(f"[Train] All results saved to: {self.model_dir}") # model_dir = run-id folder


    def _plot_title(self) -> str:
        """Configuration line in the titles of the two training plots (TrainWavelet adds the block and its network grid)."""
        return (
            f"lmax={self.dataset.lmax}, λ={self.lam}, nsamp={self.nsamp}, Realisations={self.realisations}, "
            f"Batch={self.batch_size}, lr={self.learning_rate}, Loss={self.loss_tag}"
        )

    def plot_training_metrics(self, metrics_history: dict) -> None:
        """Plot training/evaluation loss and accuracy curves."""
        fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(10, 4))
        total_epochs = len(metrics_history["train_loss"])
        epochs = np.arange(1, total_epochs + 1)

        train_loss = np.asarray(metrics_history["train_loss"], dtype=float)
        train_acc = np.asarray(metrics_history["train_accuracy"], dtype=float)
        eval_loss = np.asarray(metrics_history["eval_loss"], dtype=float)
        eval_acc = np.asarray(metrics_history["eval_accuracy"], dtype=float)

        eval_loss_valid = np.isfinite(eval_loss)
        eval_acc_valid = np.isfinite(eval_acc)
        eval_loss_plot = eval_loss.copy()
        eval_acc_plot = eval_acc.copy()

        if np.any(eval_loss_valid) and np.any(~eval_loss_valid):
            eval_loss_plot = np.interp(epochs, epochs[eval_loss_valid], eval_loss[eval_loss_valid])
        if np.any(eval_acc_valid) and np.any(~eval_acc_valid):
            eval_acc_plot = np.interp(epochs, epochs[eval_acc_valid], eval_acc[eval_acc_valid])

        ax1.plot(epochs, train_loss, 'b-', label='Training', linewidth=2)
        if np.any(eval_loss_valid):
            ax1.plot(epochs, eval_loss_plot, 'r-', label='Validation', linewidth=2)
        ax1.set_title('Loss Curve')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        ax3.plot(epochs, train_acc, 'b-', label='Training', linewidth=2)
        if np.any(eval_acc_valid):
            ax3.plot(epochs, eval_acc_plot, 'r-', label='Validation', linewidth=2)
        ax3.set_title('Accuracy Curve')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Accuracy')
        ax3.grid(True, alpha=0.3)
        ax3.legend()

        fig.suptitle(f"Training Metrics (Epoch {total_epochs})\n{self._plot_title()}", fontsize=11, y=1.02)
        plt.tight_layout()

        outdir = os.path.join(self.model_dir, f"checkpoint_{total_epochs}")
        os.makedirs(outdir, exist_ok=True)
        plot_path = os.path.join(outdir, "training_metrics.png")
        plt.savefig(plot_path, bbox_inches='tight', dpi=150)
        plt.close()

    def plot_examples(self, metrics_history, model, test_batch, realisation_ids, n_examples: int = 1):
        """Plot input/output/prediction examples."""
        foreground, residual = test_batch
        batch_n = int(foreground.shape[0])
        n_plot = min(n_examples, batch_n, len(realisation_ids))

        if n_plot == 0:
            print("[Plot] No examples to plot (empty test batch)")
            return

        display_channel = 0
        display_frequency = self.frequencies[display_channel]
        fig, ax = plt.subplots(n_plot, 5, figsize=(25, 5 * n_plot))
        if n_plot == 1:
            ax = ax.reshape(1, -1)

        for row in range(n_plot):
            realisation_id = int(realisation_ids[row])
            input_display = jnp.asarray(foreground[row, :, :, display_channel])
            model_input = jnp.asarray(foreground[row:row + 1, :, :, :])
            output_ex = jnp.asarray(residual[row, :, :, 0])
            pred_ex = model(model_input)[0, :, :, 0]
            residual_ex = pred_ex - output_ex

            input_vmin = float(jnp.min(input_display))
            input_vmax = float(jnp.max(input_display))
            target_pred_vmin = float(min(jnp.min(output_ex), jnp.min(pred_ex)))
            target_pred_vmax = float(max(jnp.max(output_ex), jnp.max(pred_ex)))
            res_max = max(abs(jnp.min(residual_ex)), abs(jnp.max(residual_ex)))
            res_vmin, res_vmax = float(-res_max), float(res_max)

            im0 = ax[row, 0].imshow(input_display, vmin=input_vmin, vmax=input_vmax)
            plt.colorbar(im0, ax=ax[row, 0], shrink=0.6)
            ax[row, 0].set_title(f"Input: CFN - ILC (f{display_frequency}, Realisation {realisation_id})")

            im1 = ax[row, 1].imshow(output_ex, vmin=target_pred_vmin, vmax=target_pred_vmax)
            plt.colorbar(im1, ax=ax[row, 1], shrink=0.6)
            ax[row, 1].set_title(f"Target: ILC - CMB (Realisation {realisation_id})")

            im2 = ax[row, 2].imshow(pred_ex, vmin=target_pred_vmin, vmax=target_pred_vmax)
            plt.colorbar(im2, ax=ax[row, 2], shrink=0.6)
            ax[row, 2].set_title(f"Prediction (Realisation {realisation_id})")

            im3 = ax[row, 3].imshow(residual_ex, vmin=res_vmin, vmax=res_vmax, cmap='RdBu_r')
            plt.colorbar(im3, ax=ax[row, 3], shrink=0.6)
            ax[row, 3].set_title(f"Residual: Prediction - Target (Realisation {realisation_id})")

            ax[row, 4].hist(output_ex.flatten(), bins=30, alpha=0.6, color='red', density=True, label='Ground Truth')
            ax[row, 4].hist(pred_ex.flatten(), bins=30, alpha=0.6, color='blue', density=True, label='Prediction')
            ax[row, 4].set_title(f"Distribution (Realisation {realisation_id})")
            ax[row, 4].set_xlabel("Pixel Value")
            ax[row, 4].set_ylabel("Density")
            ax[row, 4].grid(True, alpha=0.3)
            ax[row, 4].legend()

        total_epochs = len(metrics_history["train_loss"])
        fig.suptitle(f"Prediction Examples (Epoch {total_epochs})\n{self._plot_title()}", fontsize=16)
        plt.tight_layout()

        outdir = os.path.join(self.model_dir, f"checkpoint_{total_epochs}")
        os.makedirs(outdir, exist_ok=True)
        plot_path = os.path.join(outdir, "prediction_examples.png")
        plt.savefig(plot_path, bbox_inches='tight', dpi=300)
        plt.close()


# ========== Main Entry Point ==========
def main():
    jax.config.update("jax_enable_x64", False)
    print(f"[Init] JAX 64-bit mode: {jax.config.jax_enable_x64}")

    parser = argparse.ArgumentParser(description="Train CMB-Free ILC S2_UNET model")

    parser.add_argument('--extract-comp', type=str, default="cmb", help='Component to extract')
    parser.add_argument('--component', type=str, default="cfn", help='Components to use (cfn/cfne/cfne_circ/cfne_pix_N)')
    parser.add_argument('--frequencies', nargs='+', default=["030", "044", "070"], help='List of frequencies')
    parser.add_argument('--realisations', type=int, default=1000, help='Number of data realisations')
    parser.add_argument('--lmax', type=int, default=1023, help='Maximum multipole')
    parser.add_argument('--N-directions', type=int, default=1, help='Number of wavelet directions')
    parser.add_argument('--lam', type=float, default=2.0, help='Wavelet dilation parameter')
    parser.add_argument('--nsamp', type=int, default=1200, help='Number of Monte Carlo samples used by the ILC inputs')
    parser.add_argument('--deproject', nargs='+', default=None, metavar='COMP',
                        help='SILC outputs that deproject these components (tsz, cib): cILC files tagged cilc-dp-<comps>, or with --pcilc-eps the pcILC files tagged pcilc-dp-<comp>-eps<eps>. Omit for the plain ILC. Must match the SILC run')
    parser.add_argument('--pcilc-eps', type=float, default=None,
                        help='pcILC tolerance on the single --deproject component (files tagged pcilc-dp-<comp>-eps<eps>); must match the SILC run. Omit for the cILC')
    parser.add_argument('--epochs', type=int, default=3, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--split', nargs='+', type=float, default=[0.8, 0.1, 0.1],
                        help='Train/validation/test split ratios')
    parser.add_argument('--directory', type=str, default='/Scratch/matthew/data/', help='Base data directory')
    parser.add_argument('--run-id', type=str, default='test_run', help='Unique run ID')
    parser.add_argument('--random', action='store_true', help='Generate random test maps')
    parser.add_argument('--no-random', dest='random', action='store_false',
                        help='Disable random test map generation (default)')
    parser.set_defaults(random=False)
    parser.add_argument('--loss-tag', type=str, default='pixel', choices=['pixel', 'harmonic'], help='Loss type')
    parser.add_argument('--learning-rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--momentum', type=float, default=0.9, help='Optimiser momentum')
    parser.add_argument('--seed', type=int, default=0, help='Random seed used to initialise the model')
    parser.add_argument('--resume-training', action='store_true', help='Resume from latest checkpoint')
    parser.add_argument('--eval-every', type=int, default=1, help='Run evaluation every N epochs')
    parser.add_argument('--eval-batches', '--eval-steps', dest='eval_batches', type=int, default=-1,
                        help='Number of validation batches per evaluation run. -1 means the full set')
    parser.add_argument('--prefetch', action='store_true',
                        help='Enable tf.data prefetching in training')
    parser.add_argument(
        '--early-stopping-patience',
        type=int,
        default=2,
        help='Number of non-improving validation checks allowed before stopping',
    )
    parser.add_argument(
        '--early-stopping-min-delta',
        type=float,
        default=1e-3,
        help='Minimum validation-loss improvement required to reset early stopping',
    )
    parser.add_argument('--chs', nargs='+', type=int, default=[512, 256, 128, 64], help='Channel configuration')
    parser.add_argument('--filter-type', type=str, default='auto',
                        choices=['auto', 'axisymmetric', 'directional', 'square'],
                        help="DISCO filter type for S2_UNET conv blocks. 'auto' (default) follows "
                             '--N-directions: axisymmetric when it is 1, directional otherwise. '
                             'Changing this changes the weight structure; use a fresh --run-id.')

    args = parser.parse_args()

    trainer = Train(
        extract_comp=args.extract_comp,
        component=args.component,
        frequencies=args.frequencies,
        realisations=args.realisations,
        lmax=args.lmax,
        N_directions=args.N_directions,
        lam=args.lam,
        nsamp=args.nsamp,
        deproject=args.deproject,
        pcilc_eps=args.pcilc_eps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        split=args.split,
        directory=args.directory,
        run_id=args.run_id,
        random_generator=args.random,
        loss_tag=args.loss_tag,
        learning_rate=args.learning_rate,
        momentum=args.momentum,
        rngs=nnx.Rngs(args.seed),
        resume_training=args.resume_training,
        chs=args.chs,
        eval_every=args.eval_every,
        eval_steps=args.eval_batches,
        prefetch=args.prefetch,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        filter_type=args.filter_type,
    )

    trainer.save_run_config(vars(args))
    trainer.dataset.produce_residuals()  # data-preparation step; skips maps that already exist
    trainer.execute_training_procedure()  # training step


if __name__ == '__main__':
    main()