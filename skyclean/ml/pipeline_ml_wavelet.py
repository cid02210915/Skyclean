# skyclean/ml/pipeline_ml_wavelet.py
"""
Pipeline of the wavelet NN pathway: one network per wavelet block (wavelet_nn_plan.md).

First build: simulations only, N_directions = 1, no mask, pixel loss, double precision.
Everything is written under <directory>/ML_wavelet/.
"""
import os
import time

import numpy as np
import jax
from flax import nnx

from skyclean.ml import pipeline_ml  # noqa: F401  sets the environment defaults (GPU choice, TensorFlow on CPU) on import
from skyclean.ml.pipeline_ml import build_parser
from skyclean.ml.data_wavelet import CMBFreeILCWavelet, wavelet_blocks
from skyclean.ml.train_wavelet import TrainWavelet
from skyclean.ml.inference_wavelet import InferenceWavelet
from skyclean.silc.utils import PYSM_SET
from skyclean.silc.custom_s2wav_bandlimits import BANK, BANK_TAG

PIPELINE_STEPS = ("prepare", "train", "predict", "synthesise", "evaluate")


def parse_mode(mode: str) -> list[str]:
    """Split a '+'-joined --mode string into the steps of the wavelet pipeline, returned in execution order."""
    tokens = [t.strip().lower() for t in str(mode).split("+") if t.strip()]
    if not tokens:
        raise ValueError("--mode cannot be empty.")
    unknown = [t for t in tokens if t not in PIPELINE_STEPS]
    if unknown:
        raise ValueError(f"Unknown step(s) in --mode: {unknown}. Choose from {list(PIPELINE_STEPS)}, joined with '+'.")
    if len(set(tokens)) != len(tokens):
        raise ValueError(f"--mode lists a step more than once: {mode!r}")
    return [step for step in PIPELINE_STEPS if step in tokens]


def build_wavelet_parser():
    """The arguments of pipeline_ml.py (build_parser) plus --scales; --mode takes the steps of the wavelet pipeline."""
    parser = build_parser()
    parser.description = "Wavelet NN pipeline for Skyclean ML: one network per wavelet block."
    parser._option_string_actions["--mode"].help = (
        "Which steps to run, joined with '+', from: "
        "'prepare' (per block: the network input/target maps from the SILC wavelet products, and the normalisation "
        "statistics of the training split), "
        "'train' (per block: train its network; reuses prepared maps/statistics, otherwise makes them first), "
        "'predict' (test split: apply the networks and save the ML-cleaned wavelet coefficients of every block), "
        "'synthesise' (test split: wavelet synthesis of those coefficients into the cleaned CMB map; needs every block), "
        "'evaluate' (test split: maps figure per realisation and the alm npz of processed cmb / ILC / wavelet ML). "
        "E.g. prepare+train, predict+synthesise+evaluate, prepare+train+predict+synthesise+evaluate. Default: train."
    )
    parser._option_string_actions["--precision"].help = "Always 64 in the wavelet pipeline (32 is rejected)."
    parser._option_string_actions["--run-id"].help = (
        "Run folder under ML_wavelet/models (one sub-folder scale_<s> per block). Required. The bank tag (non-default "
        "SKYCLEAN_BANK) and _shuffle<seed> are appended unless already there.")
    parser._option_string_actions["--checkpoint-epoch"].help = (
        "predict / synthesise / evaluate: use this epoch of every block. If omitted, the latest checkpoint of each block.")
    parser.set_defaults(precision=64)
    parser.add_argument("--scales", nargs="+", type=int, default=None, metavar="S",
                        help="Blocks that prepare, train and predict act on: 0 = scaling function, j + 1 = wavelet "
                             "band j. Default: every block of this --lmax. The number of blocks and their network "
                             "grids follow from --lmax and the number of U-Net levels, len(--chs) - 1.")
    return parser


def check_supported(args) -> None:
    """Reject the options this build of the wavelet pathway does not handle (wavelet_nn_plan.md, rule 6)."""
    unsupported = []
    if args.N_directions != 1:
        unsupported.append(f"--N-directions {args.N_directions} (only 1)")
    if args.masked:
        unsupported.append("--masked")
    if args.mask_index is not None:
        unsupported.append("--mask-index")
    if args.residual_mask is not None:
        unsupported.append("--residual-mask")
    if (args.loss_tag or "pixel").lower() != "pixel":
        unsupported.append(f"--loss-tag {args.loss_tag} (only the pixel loss)")
    if args.random:
        unsupported.append("--random")
    if args.precision != 64:
        unsupported.append(f"--precision {args.precision} (the wavelet networks always run in double precision)")
    if args.eval_component or args.eval_realisations:
        unsupported.append("--eval-component / --eval-realisations (no apply step yet)")
    if args.model_dir.strip():
        unsupported.append("--model-dir (the block folders are located from --run-id)")
    if unsupported:
        raise ValueError("Not supported by the wavelet NN pipeline yet: " + "; ".join(unsupported) + ".")


def parse_args(argv=None):
    parser = build_wavelet_parser()
    args = parser.parse_args(argv)
    try:
        parse_mode(args.mode)
        check_supported(args)
    except ValueError as e:
        parser.error(str(e))
    return args


def n_levels(args) -> int:
    """Number of U-Net levels; with --lmax it fixes the network grid of every block."""
    return len(args.chs) - 1


def selected_scales(args) -> list[int]:
    """The blocks of --scales (all blocks of the run when omitted), in ascending order."""
    n_blocks = len(wavelet_blocks(int(args.lmax), n_levels(args)))
    if args.scales is None:
        return list(range(n_blocks))
    scales = sorted(set(int(s) for s in args.scales))
    bad = [s for s in scales if not 0 <= s < n_blocks]
    if bad:
        raise ValueError(f"--scales {bad}: lmax {args.lmax} has the blocks 0..{n_blocks - 1}.")
    return scales


def block_dataset(args, scale: int, **kwargs) -> CMBFreeILCWavelet:
    """The data handler of block `scale` for this configuration; the maps are not produced on construction."""
    return CMBFreeILCWavelet(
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
        batch_size=args.batch_size,
        split=args.split,
        directory=args.directory,
        prefetch=args.prefetch,
        run_id=args.run_id.strip(),
        shuffle=args.shuffle,
        shuffle_seed=args.seed,
        scale=scale,
        n_levels=n_levels(args),
        produce_residuals=False,
        **kwargs,
    )


def step_prepare_data(args, scales: list[int]) -> None:
    """
    Data-preparation step, per block: the network input X_s and target T_s of every realisation from the SILC wavelet
    products (wavelet_coeffs, trimmed_maps, processed_cmb_wavelet_coeffs) into ML_wavelet/maps, then the train-split
    normalisation statistics into ML_wavelet/models/<run_id>/scale_<s>/. Existing maps and statistics are kept.
    """
    for scale in scales:
        dataset = block_dataset(args, scale)
        b = dataset.block
        print(f"[Prepare] Block s{scale} ({b.name}): SILC grid L = {b.L_s}, network grid L = {b.L_nn}, maps {dataset.H} x {dataset.W}")
        dataset.produce_residuals()
        if dataset.load_normalization_stats() is None:
            dataset.find_dataset_mean_std()  # fits on the train split and saves norm_stats_*.npz
        print(f"[Prepare] Block s{scale}: input/target maps ready for {args.realisations} realisations; "
              f"statistics: {dataset.normalization_stats_path()}")


def step_train(args, scales: list[int]) -> list[str]:
    """
    Training step: train the network of every selected block, one after the other, each in its own folder
    ML_wavelet/models/<run_id>/scale_<s>/ (config.json, training_log.npy, statistics, checkpoint_<epoch>/ with the
    checkpoint and the two plots). With --resume-training every selected block continues from its own folder.
    Returns the model folders.
    """
    model_dirs = []
    for scale in scales:
        trainer = TrainWavelet(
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
            batch_size=args.batch_size,
            split=args.split,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            momentum=args.momentum,
            chs=args.chs,
            filter_type=args.filter_type,
            rngs=nnx.Rngs(args.seed),
            directory=args.directory,
            resume_training=args.resume_training,
            loss_tag=args.loss_tag,
            eval_every=args.eval_every,
            eval_steps=args.eval_batches,
            prefetch=args.prefetch,
            run_id=args.run_id,
            early_stopping_patience=args.early_stopping_patience,
            early_stopping_min_delta=args.early_stopping_min_delta,
            shuffle=args.shuffle,
            shuffle_seed=args.seed,
            scale=scale,
        )
        b = trainer.dataset.block
        print(f"[Train] Block s{scale} ({b.name}): network grid L = {b.L_nn} | folder {trainer.model_dir}")
        trainer.save_run_config({**vars(args), "scale": scale})
        trainer.dataset.produce_residuals()  # data-preparation step; skips maps that already exist
        trainer.execute_training_procedure(masked=False)
        model_dirs.append(trainer.model_dir)
    return model_dirs


def build_inference(args) -> InferenceWavelet:
    """The inference object of the run: one data handler per block; the models are loaded when first needed."""
    return InferenceWavelet(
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
        chs=args.chs,
        filter_type=args.filter_type,
        directory=args.directory,
        seed=args.seed,
        rn=args.realisations,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        momentum=args.momentum,
        run_id=args.run_id,
        split=args.split,
        checkpoint_epoch=args.checkpoint_epoch,
    )


def test_realisations(inference: InferenceWavelet) -> list[int]:
    """The held-out test split of --component, which predict, synthesise and evaluate act on."""
    test_ids = [int(r) for r in inference.data_handler.get_split_indices()["test"]]
    if not test_ids:
        raise ValueError("The test split is empty; adjust --split / --realisations.")
    return test_ids


def step_predict(args, inference: InferenceWavelet, scales: list[int]) -> None:
    """
    Predict step: for every test realisation and selected block, W^ML_s = W^ILC_s - NN_s(X_s), saved as
    ml_wavelet_coeffs under ML_wavelet/cmb_prediction/<run_id>/checkpoint_<e0>-...-<eJ>/ml_wavelet_coeffs/.
    Every block needs a checkpoint, also the ones not selected: the epochs of all blocks name that folder.
    """
    test_ids = test_realisations(inference)
    inference.load_model(scales=scales)
    print(f"[Predict] Checkpoint epochs of blocks 0..{len(inference.blocks) - 1}: {inference.checkpoint_tag}")
    for realisation in test_ids:
        inference.predict_wavelet_coeffs(realisation, scales=scales)
    print(f"[Predict] Saved the ML wavelet coefficients of blocks {scales} for the test realisations {test_ids} to: "
          f"{os.path.dirname(inference.ml_wavelet_coeffs_path(scales[0], test_ids[0]))}")


def step_synthesise(args, inference: InferenceWavelet) -> None:
    """Synthesise step: the cleaned CMB map of every test realisation from its saved ml_wavelet_coeffs (all blocks),
    under ML_wavelet/cmb_prediction/<run_id>/checkpoint_<e0>-...-<eJ>/ilc_ml_maps/."""
    for realisation in test_realisations(inference):
        inference.synthesise(realisation)


def step_evaluate(args, inference: InferenceWavelet) -> list[str]:
    """
    Evaluate step, on the saved cleaned maps of the test split. Per realisation the figure <map name>_maps.png (ILC,
    wavelet ML, difference); per mixture one npz <map name with r<FIRST>-<LAST>>_alm_fullsky.npz holding
    alm_processed_cmb, alm_ilc, alm_ilc_ml of shape (n_realisations, n_alm) (complex128, K, healpy ordering),
    realisations, component, stats_component, lmax and checkpoint_epochs (one per block). Returns the npz paths.
    """
    test_ids = test_realisations(inference)
    groups = {}  # one group per part of a mixed training tag "A+B"
    for r in test_ids:
        groups.setdefault(inference.data_handler.component_of(r), []).append(r)
    npz_paths = []
    for component, ids in groups.items():
        # the varied PySM set (cfn-pysm) has a random test split, not a range: its npz is named rtest<count>
        label = f"rtest{len(ids)}" if str(component).partition("-")[2] == PYSM_SET else f"r{min(ids):04d}-{max(ids):04d}"
        alms = {}
        for realisation in ids:
            out = inference.predict_and_visualise_real_sky(realisation=realisation, component=component)
            for name, alm in out["alm"].items():
                alms.setdefault(name, []).append(alm)
        stem = os.path.splitext(out["save_path"])[0]
        if len(ids) > 1 or label.startswith("rtest"):
            stem = stem.replace(f"_r{ids[-1]:04d}_", f"_{label}_", 1)
        path = f"{stem}_alm_fullsky.npz"
        np.savez(path, realisations=np.asarray(ids, dtype=int), component=component, stats_component=args.component,
                 checkpoint_epochs=np.asarray(inference.checkpoint_epochs, dtype=int), lmax=int(args.lmax),
                 **{f"alm_{name}": np.asarray(v, dtype=np.complex128) for name, v in alms.items()})
        print(f"[Alm] wrote the full-sky alm of {len(ids)} realisation(s) of '{component}': {path}")
        npz_paths.append(path)
    return npz_paths


def tag_run_id(args) -> None:
    """Append the wavelet bank tag (non-default SKYCLEAN_BANK) and _shuffle<seed> to --run-id, unless already there."""
    if not args.run_id.strip():
        raise ValueError("The wavelet NN pipeline requires --run-id (run folder ML_wavelet/models/<run_id>/scale_<s>/).")
    args.run_id = args.run_id.strip()
    if BANK_TAG and BANK_TAG not in args.run_id:
        args.run_id = f"{args.run_id}{BANK_TAG}"
        print(f"[Bank] SKYCLEAN_BANK={BANK}: run id {args.run_id}")
    shuffle_tag = f"_shuffle{args.seed:02d}"
    if args.shuffle and shuffle_tag not in args.run_id:
        args.run_id = f"{args.run_id}{shuffle_tag}"
        print(f"[Shuffle] --shuffle, --seed {args.seed}: run id {args.run_id}")


def main(argv=None):
    start_time = time.perf_counter()
    args = parse_args(argv)
    jax.config.update("jax_enable_x64", True)  # the wavelet pathway is double precision throughout
    steps = parse_mode(args.mode)
    if args.resume_training and "train" not in steps:
        raise ValueError("--resume-training is only valid when --mode includes 'train'.")
    tag_run_id(args)
    scales = selected_scales(args)
    print(f"[Wavelet NN] run id {args.run_id} | steps {steps} | blocks {scales}")

    if "prepare" in steps:
        print("[Prepare] Starting data preparation...")
        step_prepare_data(args, scales)
        print("[Prepare] Done.")

    if "train" in steps:
        print("[Train] Starting training...")
        step_train(args, scales)
        print("[Train] Done.")

    inference = build_inference(args) if any(s in steps for s in ("predict", "synthesise", "evaluate")) else None

    if "predict" in steps:
        print("[Predict] Starting prediction of the wavelet coefficients...")
        step_predict(args, inference, scales)
        print("[Predict] Done.")

    if "synthesise" in steps:
        print("[Synthesise] Starting synthesis of the cleaned maps...")
        step_synthesise(args, inference)
        print("[Synthesise] Done.")

    if "evaluate" in steps:
        print("[Evaluate] Starting evaluation...")
        step_evaluate(args, inference)
        print("[Evaluate] Done.")

    print(f"[Time] Total pipeline time: {(time.perf_counter() - start_time) / 60.0:.2f} minutes")


if __name__ == "__main__":
    main()
