# Wavelet NN pathway: implementation plan

First build: $N=1$, no mask, $\ell_{\max}=511$, pixel loss, simulations only. One network per block.
The pathway is added next to the current map-level ML; current runs keep their behaviour and their files.

Code facts were read at commit `ecf53c8` and checked against the diff to `0ca6c01` (the `--residual-mask` commit, which does not conflict). Implemented: step 1 (commit `9cf6d6b`), steps 2 and 3 (commit `2019a49`), steps 4 to 10 (uncommitted). Points left for a decision are collected in section 11.

## 0. Rules

1. One step of section 9 at a time. Run that step's checks before starting the next.
2. If a fact stated here does not match the code or the data, stop and report it. Do not adapt silently.
3. Existing commands must behave exactly as before: same outputs, same file names, no new folders created by current runs.
4. The whole wavelet pathway runs in double precision: every spherical transform (`s2fft.forward`, `s2fft.inverse`, `s2wav.analysis`, `s2wav.synthesis`) and the network (section 4).
5. Never call `SILCTools.synthesize_ILC_maps_generalised` with ML coefficients: it writes to the `ilc_synth` file name and would overwrite the ILC map.
6. $N \neq 1$, `--masked`, `--mask-index`, `--residual-mask`, `--loss-tag harmonic` and `--random` are rejected with a clear error in the wavelet pathway for now.
7. No commits or pushes unless the user asks.

---

## 1. What the pathway computes

A "block" $s$ is the scaling function or one wavelet band. With $J$ wavelet bands there are $J+1$ blocks and $J+1$ networks ($J=4$, so 5 networks, at $\ell_{\max}=511$).

$$X^{c}_{s}=W^{\mathrm{CFN},\,c}_{s}-W^{\mathrm{ILC}}_{s}\quad(9\ \text{channels}),\qquad R_{s}=W^{\mathrm{ILC}}_{s}-W^{\mathrm{CMB}}_{s}\quad(1\ \text{channel})$$

$$\hat R_{s}=\mathrm{NN}_{s}\big(X_{s}\big),\qquad W^{\mathrm{ML}}_{s}=W^{\mathrm{ILC}}_{s}-\hat R_{s}$$

At inference at each scale, the wavelet network sees $X_s$ and returns $\hat R_{s}$, then compute $W_s^{\mathrm{ML}}$. The final cleaned ML-recovered CMB map is synthesisesd (by the same function that produces $T^{\mathrm{ILC}}$ today) using Eq.10 (Rogers 2016) with $W^{\mathrm{ML}}$ in place of $W^{\mathrm{ILC}}$, 

$$T^{\mathrm{ML}}(\hat n)=\mathcal S\big[\{W^{\mathrm{ML}}_s\}\big](\hat n).$$

We can use the logic in ``SILCTools.synthesize_ILC_maps_generalised()`` and modify it to create one for ML specifially for synthesis, make sure sampling space is MWSS.

**Side test** (in a notebook, outside the pipeline). Synthesis is linear, so this must equal

$$T^{\mathrm{ML}}(\hat n)=T^{\mathrm{ILC}}(\hat n)-\mathcal S\big[\{\hat R_s\}\big](\hat n),\qquad \hat R_s=W^{\mathrm{ILC}}_s-W^{\mathrm{ML}}_s$$

with $T^{\mathrm{ILC}}$ from `ilc_synth`. In double precision the two forms agreed to $6\times10^{-16}$ in a test at $L=128$.

## 2. Decisions taken

| # | Decision |
|---|---|
| 1 | One network per block, including the scaling function: $J+1$ in total. |
| 2 | A separate `predict` step applies the networks and writes $W^{\mathrm{ML}}_s$ to disk. $\hat R_s$ is not stored; it is `trimmed_maps` minus `ml_wavelet_coeffs`. |
| 3 | $W^{\mathrm{ML}}_s$ has exactly the format of `trimmed_maps` and goes through the same synthesis function (section 3). |
| 4 | Order: predict → synthesise → evaluate. The evaluate code of `inference.py` runs after synthesis, on the saved map. The side test lives in a notebook. |
| 5 | The file product is called `ml_wavelet_coeffs`. |
| 6 | The wavelet NN always runs in precision 64. There is no precision choice and no `_float{precision}` tag in the wavelet file names. |
| 7 | Normalisation, $a$ and the output clip are inherited unchanged from the current ML. Per-block values are future work (section 10). Check the normalisation values by study data range and distribution after new data_wavelet.py is built. |
| 8 | Everything is written under a new `ML_wavelet/` folder next to `ML/`, so one `run_id` serves both pipelines. |
| 9 | New files are named `xxx_wavelet.py`. |
| 10 | Default is unmasked ML. |
| 11 | Input and target are stored as in `data.py` (two files per realisation and block), all blocks in one folder; the block is the `s{scale}` tag of the file name. |
| 12 | The plots of input, target and prediction are saved once, when a block's training ends, as today, and are made robust (step 6). No plots are saved during training. |
| 13 | The training order is shuffled every epoch in the wavelet pathway. The current pipeline shuffles in the same way by default (`--no-shuffle` turns it off). |


## 3. How SILC goes map → wavelet → map today

This is why "doubled" and "trimmed" maps exist, and what $W^{\mathrm{ML}}_s$ must look like.

1. **Wavelet transform** (`process` then `wavelets`). Each CFN map is converted HEALPix → MW at $L=\ell_{\max}+1$ and decomposed with `s2wav.analysis`. Each block is stored at its own band-limit $L_s$: `wavelet_coeffs`.
2. **Double** (`Single_Map_doubleworker`). Each block is taken to harmonic space, zero-padded from $L_s$ to $H=2L_s-1$, and taken back. It is the same function on a finer grid: `doubled_maps`.
   Reason: the ILC multiplies maps pixel by pixel (coefficient × coefficient for the covariance, weight × coefficient for the sum). The product of two maps band-limited at $L_s$ is band-limited at about $2L_s$ (paper Eqs. 17–18), which the $L_s$ grid cannot hold.
3. **Covariance, weights, ILC sum**, all on the doubled grid: `covariance_matrices`, `weight_vector_matrices`, `ilc_maps`.
4. **Trim** (`trim_to_original`). The doubled ILC block is taken to harmonic space, cut back to $\ell<L_s$, and returned to the $L_s$ grid: `trimmed_maps`. The synthesis needs each block at its native $L_s$, and the wavelet of that block is zero above it.
5. **Synthesis** (`synthesize_ILC_maps_generalised` → `MWTools.inverse_wavelet_transform`): `ilc_synth`.

Shapes at $\ell_{\max}=511$, $N=1$. The `wavelet_coeffs` and `trimmed_maps` columns are confirmed on data (step 0); the two middle columns are read from the code:

| `s` | $L_s$ | `wavelet_coeffs` | `doubled_maps`, `ilc_maps` | `weight_vector_matrices` | `trimmed_maps` |
|---|---|---|---|---|---|
| 0 | 65 | (65, 129) | (1, 129, 257) | (1, 129, 257, 9) | (1, 65, 129) |
| 1 | 129 | (129, 257) | (1, 257, 513) | (1, 257, 513, 9) | (1, 129, 257) |
| 2 | 257 | (257, 513) | (1, 513, 1025) | (1, 513, 1025, 9) | (1, 257, 513) |
| 3 | 512 | (512, 1023) | (1, 1023, 2045) | (1, 1023, 2045, 9) | (1, 512, 1023) |
| 4 | 512 | (512, 1023) | (1, 1023, 2045) | (1, 1023, 2045, 9) | (1, 512, 1023) |

`ilc_synth` is (512, 1023). All are MW sampling, float64.

**What this means for the ML step.**

- No doubling is needed. $X_s$, $T_s$ and $W^{\mathrm{ML}}_s$ are sums and differences of blocks; there is no pixel-wise product of two sky maps.
- The pathway reads only `wavelet_coeffs`, `trimmed_maps` and `ilc_synth`. It never reads the doubled products.
- `ml_wavelet_coeffs` for block $s$ is a real float64 array of shape $(1, L_s, 2L_s-1)$ in MW sampling: the same as `trimmed_maps`.
- The list `[s0, s1, …]` is passed to `MWTools.inverse_wavelet_transform(blocks, L, N_directions=1, lam=float(lam))`, the call SILC makes. That function uses `blocks[0][0]` as the scaling map and `blocks[1:]` as the bands.
- The network output is not band-limited. Resampling it from the NN grid back to the $L_s$ grid (section 5) projects it onto the band-limit, the same role the trim plays for the ILC.

Index and naming facts the code relies on:

- The disk index `s` is not the paper's $j$: `s0` is the scaling function $\Phi$, `s{j+1}` is band $j$. `wavelet_transform_from_map` inserts the scaling coefficients at index 0. The comment "Disk scale 0 == first wavelet band" in `map_tools.py` is out of date.
- `wavelet_coeffs`: `{comp}_wavelet_f{frequency}_s{scale}_r{realisation:05d}_lmax{lmax}_N{N_directions}_lam{lam}.npy` (5-digit realisation, key `comp`, squeezed to 2D for $N=1$).
- `trimmed_maps`: `{mode}_ilc_trimmed_{component}_{extract_comp}_f{frequencies}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N_directions}_lam{lam}_nsamp{nsamp}_{btol}.npy`. Read it with the run's full `lmax`; a second copy tagged `lmax{L_s-1}` also exists for the small blocks and must be ignored.
- `scaling_coeffs` is a duplicate of `s0` and is not used.

## 4. Precision

Measured relative error in single precision against double. The first four columns are from CPU (jax 0.5.3, s2fft 1.3.0, s2wav 1.0.4, `method="jax"`). The last column is the project's GPU machine with `method="jax_cuda"`, which confirms the CPU numbers.

| Transform | $L=64$ | $L=128$ | $L=256$ | $L=512$ | $L=512$, GPU |
|---|---|---|---|---|---|
| $a_{\ell m}\to$ map, MW | $2.4\times10^{-5}$ | $9.1\times10^{-5}$ | $3.5\times10^{-4}$ | $1.3\times10^{-3}$ | $1.5\times10^{-3}$ |
| $a_{\ell m}\to$ map, MWSS | 11% | 8.2% | not measured | not measured | 4.3% |
| map $\to a_{\ell m}$ | 7.1% | 5.1% | 3.8% | 2.7% | 2.7% |
| wavelet analysis, per block | 1–10% | 0.5–8% | not measured | not measured | not measured |
| wavelet synthesis | 6.5% | 5.9% | not measured | not measured | not measured |
| MW → MWSS FFT resampling | $4\times10^{-7}$ | $3\times10^{-7}$ | not measured | not measured | $5\times10^{-7}$ |

In double precision every row is below $10^{-11}$ (GPU: $2$–$4\times10^{-12}$).

Time per transform on the GPU at $L=512$: about 0.2 s in double, against 0.04–0.08 s in single.

Precision of each step:

| Step | Precision |
|---|---|
| SILC, including the new `cmb_wavelets` step | double (unchanged) |
| prepare: differences, resampling, files on disk | double |
| normalisation | inherited from `data.py`, in float64 |
| train and predict: the network | double |
| combine, `ml_wavelet_coeffs`, synthesis, $a_{\ell m}$ | double |

Mechanism: the wavelet CLI turns on JAX 64-bit mode for the whole process (as `pipeline_ml.py --precision 64` does), so the transforms and the network are all double. The helper `double_precision()`, which wraps `jax.experimental.enable_x64()`, is then only needed by callers outside the CLI (notebook, tests); whether to keep it is settled at step 3. Tested with jax 0.5.3: transforms inside the scope reach $3\times10^{-13}$ in a process that had already run in single precision, and the process is in single precision again afterwards.

Two facts about s2fft that matter here: `s2fft.forward` and `s2fft.inverse` called without `method=` use the numpy method, which is double whatever the JAX setting; called with `method="jax"` or `"jax_cuda"` they follow the JAX setting.

Cost of the double-precision network, measured on the current pipeline at $\ell_{\max}=511$, $N=1$ (the same $513\times1024$ grid as blocks 3 and 4) on a 24 GB GPU: batch 1 fits (13 GB, 0.75 s per step); batch 2 or more runs out of memory. Blocks 0–2 are 4 to 64 times smaller.

## 5. Blocks and grids at $\ell_{\max}=511$

| `s` | Block | Paper $j$ | $\ell$ range | SILC grid $L_s$ (MW) | NN grid $L^{\mathrm{NN}}_s$ (MWSS) | Array shape on the NN grid |
|---|---|---|---|---|---|---|
| 0 | $\Phi$ | Scal. | 0–64 | 65 | 128 | (129, 256, C) |
| 1 | $\Psi^0$ | 0 | 32–128 | 129 | 128 | (129, 256, C) |
| 2 | $\Psi^1$ | 1 | 64–256 | 257 | 256 | (257, 512, C) |
| 3 | $\Psi^2$ | 2 | 128–511 | 512 | 512 | (513, 1024, C) |
| 4 | $\Psi^3$ | 3 | 256–511 | 512 | 512 | (513, 1024, C) |

$C=9$ for the input and 1 for the target.

Rule, computed from the filters so that new bands need no code change:

- $L_s$: `min(65, L)` for `s = 0`, and `min(ELL_MAX[s-1] + 1, L)` for `s >= 1` (the patched `scal_bandlimit` / `wav_j_bandlimit`).
- $L^{\mathrm{eff}}_s$: one more than the highest multipole where the block's filter from `SimpleHarmonicWindows.build_s2wav_filters` is non-zero (relative threshold $10^{-10}$). Measured at $\ell_{\max}=511$: the filters are non-zero for $\ell$ = 0–63, 33–126, 66–253, 131–507 and 375–511, so $L^{\mathrm{eff}}=64,127,254,508,512$ (the windows reach zero a few multipoles below the band edge).
- $L^{\mathrm{NN}}_s$: the smallest multiple of $2^{\,n}$ that is $\ge \max(L^{\mathrm{eff}}_s,\ 16\cdot2^{\,n-1})$, where $n=$ `len(chs) - 1` is the number of U-Net levels (16 for the default `chs`). Every level of the U-Net then has even $L$. The lower limit $16\cdot2^{\,n-1}$ (128 for the default `chs`) keeps the deepest level, at $L^{\mathrm{NN}}/2^{\,n-1}$, at $L\ge16$ (constant `S2AI_MIN_L` in `data_wavelet.py`). It was added in step 6: the s2ai filters span 5 pixels on each side in $\theta$, so s2ai cannot build a level below $L=10$, and block 0 without a limit ($L^{\mathrm{eff}}=64$, levels 64, 32, 16, 8) fails. The limit was first 10 (block 0 at 80) and was raised to 16 on 2026-12-10, so block 0 has the grid of block 1 (levels 128, 64, 32, 16). With `chs` of three entries ($\ell_{\max}=63$ tests) nothing changes.

Resampling, always inside `double_precision()`:

- **To the NN grid.** If $L_s=L^{\mathrm{NN}}_s$: `s2fft.utils.resampling_jax.mw_to_mwss`. Otherwise: `s2fft.forward` (MW, $L_s$) → resize the $a_{\ell m}$ array to $L^{\mathrm{NN}}_s$ → `s2fft.inverse` (MWSS, $L^{\mathrm{NN}}_s$).
- **Back to the SILC grid.** `s2fft.forward` (MWSS, $L^{\mathrm{NN}}_s$) → resize to $L_s$ → `s2fft.inverse` (MW, $L_s$).
- "Resize" copies the coefficients with $\ell<\min(L_{\rm in},L_{\rm out})$ and matching $m$, and zero-fills the rest. In the MW layout $(L, 2L-1)$, $m$ sits at column $L-1+m$.

## 6. Folders and files

New folder `ML_wavelet/` at the same level as `ML/`. Folders are created on first write, not when `FileTemplates` is constructed, so current runs create nothing new.

```
<directory>/
  wavelet_transforms/wavelet_coeffs/                (existing folder)
      processed_cmb_wavelet_s{scale}_r{realisation:05d}_lmax{lmax}_N{N}_lam{lam}.npy          new: W^CMB_s
  ML_wavelet/
      maps/
          foreground_estimate_{component}_f{frequencies}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N}_lam{lam}_nsamp{nsamp}_{btol}_{mode}.npy
          ilc_residual_from-{component}_f{frequencies}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N}_lam{lam}_nsamp{nsamp}_{btol}_{mode}.npy
      models/{run_id}/scale_{s}/
          config.json, training_log.npy, norm_stats_…_s{scale}_…_ntrain{n_train}.npz
          checkpoint_{epoch}/  checkpoint_epoch_{epoch}.msgpack, training_metrics.png, prediction_examples.png, …
      cmb_prediction/{run_id}/checkpoint_{e0}-{e1}-…-{eJ}/
          ml_wavelet_coeffs/
              {mode}_ml-wavelet_coeffs_{component}_{extract_comp}_f{frequencies}_s{scale}_r{realisation:04d}_lmax{lmax}_N{N}_lam{lam}_nsamp{nsamp}_{btol}.npy
          ilc_ml_maps/
              <the existing ilc_ml file name with {ml} = "ml-wavelet">_ckpt{e0}-{e1}-…-{eJ}.npy
              …_maps.png, …_alm_fullsky.npz
```

| Product | Symbol | Shape | dtype | Sampling |
|---|---|---|---|---|
| `processed_cmb_wavelet_coeffs` | $W^{\mathrm{CMB}}_s$ | as `wavelet_coeffs` of the same `s` | float64 | MW, $L_s$ |
| `foreground_estimate` (wavelet) | $X_s$ | $(L^{\mathrm{NN}}_s+1,\ 2L^{\mathrm{NN}}_s,\ 9)$ | float64 | MWSS, $L^{\mathrm{NN}}_s$ |
| `ilc_residual` (wavelet) | $T_s$ | $(L^{\mathrm{NN}}_s+1,\ 2L^{\mathrm{NN}}_s,\ 1)$ | float64 | MWSS, $L^{\mathrm{NN}}_s$ |
| `ml_wavelet_coeffs` | $W^{\mathrm{ML}}_s$ | $(1,\ L_s,\ 2L_s-1)$ | float64 | MW, $L_s$ |
| cleaned map | $T^{\mathrm{ML}}$ | $(L,\ 2L-1)$ | float64 | MW, $L$ |

Notes:

- This mirrors `ML/maps` (`foreground_estimate`, `ilc_residual`) with a block index `s{scale}` in the file name; all blocks share the one folder. The third file of the current pipeline, `ilc_mwss`, has no counterpart: the ILC block is read from `trimmed_maps`.
- `{e0}-…-{eJ}` are the checkpoint epochs of blocks 0…$J$ used for the prediction. Blocks stop at different epochs, so one number is not enough.
- Disk at 300 realisations: about 98 MB per realisation for the input and target (29 GB), about 10 MB per realisation for `processed_cmb_wavelet_coeffs` (3 GB).

## 7. Pipeline structure

New files, each mirroring an existing one:

| New file | Mirrors | Content |
|---|---|---|
| `skyclean/ml/data_wavelet.py` | `data.py` | block table, `double_precision()`, resampling helpers, `CMBFreeILCWavelet(CMBFreeILC)` |
| `skyclean/ml/train_wavelet.py` | `train.py` | `TrainWavelet(Train)` |
| `skyclean/ml/inference_wavelet.py` | `inference.py` | `InferenceWavelet(Inference)` |
| `skyclean/ml/pipeline_ml_wavelet.py` | `pipeline_ml.py` | the CLI |
| `tests/test_ml_wavelet.py` | | unit tests that need no data |
| `tests/test_ml_wavelet.ipynb` | | checks on real data, including the side test |

Who calls whom:

```
pipeline_ml_wavelet.py     --mode prepare+train+predict+synthesise+evaluate   --scales 0 1 2 3 4
│
├─ step_prepare      for each s:  CMBFreeILCWavelet(scale=s).produce_residuals()          [data_wavelet.py]
│                                 .find_dataset_mean_std()                                 [inherited from data.py]
│
├─ step_train        for each s:  TrainWavelet(scale=s).execute_training_procedure()       [inherited from train.py]
│                                   ├─ CMBFreeILCWavelet(scale=s).prepare_data()           [inherited from data.py]
│                                   └─ S2_UNET(L = L_NN,s , ch_in = 9)                     [model.py, unchanged]
│
├─ step_predict      InferenceWavelet.predict_wavelet_coeffs(realisation)                  [inference_wavelet.py]
│                       for each s:  X_s -> transform -> NN_s -> inverse_transform         (double precision)
│                                    back to MW(L_s);  W^ML_s = W^ILC_s - R^_s
│                                    save ml_wavelet_coeffs
│
├─ step_synthesise   InferenceWavelet.synthesise(realisation)                              [inference_wavelet.py]
│                       load ml_wavelet_coeffs s0..sJ
│                       MWTools.inverse_wavelet_transform(...)                             [silc/map_tools.py, the SILC call]
│                       save the cleaned map
│
└─ step_evaluate     InferenceWavelet.predict_and_visualise_real_sky(realisation, component)   [inherited from inference.py]
                        └─ _predict_realisation_outputs()   overridden: loads the saved map, returns the keys the parent expects
                     then the alm npz, as pipeline_ml.apply_to_realisations writes it
```

- `--scales` selects blocks for `prepare`, `train` and `predict`. `synthesise` needs `ml_wavelet_coeffs` for every block of a realisation and fails with a clear message otherwise.
- `predict`, `synthesise` and `evaluate` act on the test split of `--component`. Applying to other mixtures and to the real sky is a later step (section 10).
- Parallel training is several invocations of `--mode train --scales s`, one per block. They write to different folders and share nothing.

Classes:

- **`CMBFreeILCWavelet(CMBFreeILC)`**, extra argument `scale`. Keeps `self.lmax` as the full $\ell_{\max}$ for file names; sets `self.H`, `self.W` and `self.grid_L` from $L^{\mathrm{NN}}_s$; turns on shuffling of the training split.
  Overrides: `create_residual_mwss_maps` (builds $X_s$, $T_s$; returns the trimmed ILC block as third value), `_residual_paths`, `_residual_inputs`, `_residual_cache_ok`, `normalization_stats_path`.
  Inherited unchanged: the split, `component_of`, `prepare_data`, the generator, `transform` and its inverse, `find_dataset_mean_std`, statistics save/load and staleness checks.
- **`TrainWavelet(Train)`**, extra argument `scale`. Sets `self.lmax = L_NN - 1` (the parent uses `self.lmax + 1` as the model grid), builds a `CMBFreeILCWavelet`, and points `self.model_dir` at `ML_wavelet/models/{run_id}/scale_{s}`. The training loop, loss, early stopping, checkpoints and plots are inherited.
- **`InferenceWavelet(Inference)`**. Holds one data handler and one model per block.
  New: `predict_wavelet_coeffs`, `synthesise`. Overrides: `load_model` (one `S2_UNET` per block, latest checkpoint of each unless told otherwise), `_predict_realisation_outputs`, `_save_cmb_prediction` (returns the path written by `synthesise`; does not save again).
  Inherited unchanged: `predict_and_visualise_real_sky` (figure and $a_{\ell m}$).
  As built: `InferenceWavelet.__init__` does not call `Inference.__init__`, because that constructor builds the map-level `CMBFreeILC` with `produce_residuals=True`, which writes the map-level input/target maps of every realisation into `ML/maps`. It sets the same attributes itself (`inference.py` stays unedited).

Pitfalls found while reading the parent classes:

- `CMBFreeILC.__init__` can call `produce_residuals()` itself. The subclass must call the parent with `produce_residuals=False`, finish its own setup, and only then produce.
- `CMBFreeILC` formats every file name with `self.lmax` and sets `self.H = lmax + 2`, `self.W = 2 * (lmax + 1)`. In the subclass `self.lmax` stays the full value and `H`, `W` are reset.
- `Train.__init__` creates `ML/models/{run_id}` and a `CMBFreeILC`. The two hooks of section 8 exist so the subclass replaces both without creating an empty folder in `ML/models`.
- Folders named `checkpoint_{n}` inside a model folder are treated as checkpoints by `find_latest_checkpoint_dir`. Nothing else may use that name pattern there.
- `predict_and_visualise_real_sky` has `component="real"` as its default. Always pass the component.
- The parent's evaluate code needs `self.file_templates` to remain the `FileTemplates` object and `self.data_handler` to be a valid handler (use the one of block 0).

## 8. Edits to existing files

All keep current behaviour.

| File | Edit |
|---|---|
| `skyclean/silc/file_templates.py` | Add the templates of section 6. Their folders are not added to the auto-created list. |
| `skyclean/silc/map_processing.py` | Add `ProcessMaps.create_cmb_wavelet_transform` and `produce_and_save_cmb_wavelet_transforms`. |
| `skyclean/silc/pipeline.py` | Add `Pipeline.step_cmb_wavelets` and the `--steps cmb_wavelets` choice. It is not part of `all`. |
| `skyclean/ml/pipeline_ml.py` | Split `parse_args()` into `build_parser()` and `parse_args()`. |
| `skyclean/ml/data.py` | Add a `grid_L` property (default `self.lmax + 1`) and use it for the quadrature weights in `find_dataset_mean_std`. The optional shuffle of the training split (`shuffle`, `shuffle_seed`; on by default in `pipeline_ml.py`, `--no-shuffle` turns it off) is already there (step 4). |
| `skyclean/ml/train.py` | Move the dataset construction and the `model_dir` expression of `Train.__init__` into two overridable methods. In `_finalize_training_outputs`, export the checkpoint before plotting and wrap each plot in `try/except`. |

`model.py`, `inference.py` and `norms.py` are not edited.

## 9. Implementation steps

Each step ends with checks. Do not start the next step until they pass.

### Step 0. Baseline, no code change

1. **Shapes.** For one existing realisation, print shape and dtype of `wavelet_coeffs`, `trimmed_maps` (full-`lmax` name) for every `s`, and of `ilc_synth`. Compare with section 3. Done: all 11 files match section 3 exactly, float64.
2. **Precision on the GPU.** `python precision_check.py --L 512 --method jax_cuda`. Compare with section 4. Done: it matches (last column of the table in section 4).

Both are done, so step 0 is complete.

### Step 1. File templates

Edit `file_templates.py` as in section 6.

Checks: every pre-existing key of `file_templates` and `output_directories` has the same value as before; constructing `FileTemplates` on an empty directory creates the same folders as before; each new template formats with the fields listed.

Done. New template keys: `processed_cmb_wavelet_coeffs`, `wavelet_foreground_estimate`, `wavelet_ilc_residual`, `wavelet_ml_norm_stats`, `ml_wavelet_coeffs` (its folder field is `{checkpoints}`). The three `ML_wavelet/` folders are in `FileTemplates.wavelet_ml_directories` (`ml_wavelet_maps`, `ml_wavelet_models`, `ml_wavelet_cmb_prediction`), which is not auto-created. All checks pass, with the default bank and with `SKYCLEAN_BANK=s2wav`.

### Step 2. CMB wavelet coefficients (SILC side)

`create_cmb_wavelet_transform(realisation, N_directions, lam, method)` does what `create_wavelet_transform` does for a CFN map, with two differences: the input is `processed_cmb` (no frequency), and the blocks are saved under `processed_cmb_wavelet_coeffs`. Same reader (`read_map_with_known_order`), same `hp_map_2_mw_map`, same `MWTools.wavelet_transform_from_map`, same squeeze rule for $N=1$. Skip a realisation whose `s0` file exists unless `overwrite`.

Do not use the existing `--wavelet-components cmb` route: it reads the raw downloaded CMB, not `processed_cmb`, and repeats the transform for each frequency.

Checks, on one realisation:

- Shapes and dtype equal those of the CFN `wavelet_coeffs` for every `s`.
- `MWTools.inverse_wavelet_transform` of the saved blocks reproduces the MW map of `processed_cmb` to about $10^{-10}$ relative.
- `git diff` shows no changed line inside `create_wavelet_transform`, `produce_and_save_wavelet_transforms` or `step_wavelets`.

Done, checked on realisation 0 ($\ell_{\max}=511$, $N=1$, default bank): shapes and dtype equal the CFN files for all 5 blocks; the round trip gives a relative rms difference of $6.5\times10^{-12}$; the diff only adds lines. The blocks are saved directly (the unused `scaling_coeffs` duplicate is not written). Command: `python -m skyclean.silc.pipeline … --steps cmb_wavelets` (19 s for one realisation on the GPU; a rerun skips existing files).

### Step 3. Block table and resampling (`data_wavelet.py`, no data needed)

`wavelet_blocks(lmax, n_levels)`, `double_precision()`, `resize_flm`, `mw_to_nn_grid`, `nn_grid_to_mw`.

Checks (`tests/test_ml_wavelet.py`):

- `wavelet_blocks(511, 4)` equals the table of section 5.
- For a random field band-limited below $L^{\mathrm{eff}}$: MW → NN grid → MW returns the input to about $10^{-11}$, for $(L_s, L^{\mathrm{NN}}_s)$ = (65, 64) and for an equal pair such as (32, 32).
- Inside `double_precision()` the outputs are float64; after leaving it, a JAX array created from a Python float is float32.

Done: 7 tests pass (`python -m pytest tests/test_ml_wavelet.py`; 6 before step 6 added the grid limit of section 5 and the round trip of block 0 on its padded grid, now (65, 128)). The table equals section 5. Round trips: $8\times10^{-13}$ for (65, 64), $1\times10^{-13}$ for (32, 32), $3\times10^{-13}$ for (24, 32). `wavelet_blocks` returns `WaveletBlock` rows (`scale`, `name`, `ell_min`, `ell_max`, `L_s`, `L_eff`, `L_nn`, `nn_shape`).

### Step 4. Data class (`data_wavelet.py`, `data.py` hooks)

`CMBFreeILCWavelet` as in section 7. `create_residual_mwss_maps` for a simulation:

1. Load the 9 `wavelet_coeffs` blocks, the `trimmed_maps` block (drop the leading axis) and the `processed_cmb_wavelet_coeffs` block.
2. $X^{c}_{s}=W^{c}_{s}-W^{\mathrm{ILC}}_{s}$, $T_{s}=W^{\mathrm{ILC}}_{s}-W^{\mathrm{CMB}}_{s}$ in float64.
3. Resample each to the NN grid, stack, save as float64.

Shuffling:

- `data.py` already has the option (`CMBFreeILC(shuffle=..., shuffle_seed=...)`, off by default in the class; `pipeline_ml.py` turns it on unless `--no-shuffle` is passed): it reorders the training realisations each time a pass over the training set starts. The wavelet class turns it on.
- A pass starts once per epoch (`execute_training_procedure` re-creates the training iterator after every epoch), so each epoch sees a new order.
- The order comes from a seeded generator (`--seed` plus a pass counter), so a run is reproducible.
- Validation and test are never reordered: the example plot labels its rows by position in the test split.

Checks, on two realisations unless stated:

- File shapes and dtype as in section 6, for every `s`.
- Blocks 3 and 4: the saved $T_s$ equals `mw_to_mwss(trimmed - cmb)` computed independently in the notebook.
- The correlation coefficient between each channel of $X_s$ and $W^{\mathrm{CMB}}_s$ on the NN grid is at chance level.
- A second call loads from cache; touching a `trimmed_maps` file makes it rebuild.
- Shuffle on (a few realisations): two consecutive passes load the same set of training realisations in different orders; the same seed reproduces the same orders; validation and test orders are unchanged.
- Shuffle off, in the parent `CMBFreeILC`: the order and the statistics are identical to before the edit.

Done. `CMBFreeILCWavelet(..., scale=s, n_levels=len(chs) - 1)`: `n_levels` is needed besides `scale` because it sets the network grid. Three additions to the text above: a cached file whose shape is not the network grid of the run is rebuilt (the file names do not record the grid); `component="real"` raises; `load_ilc_block(realisation)` returns $W^{\mathrm{ILC}}_s$ for the predict step. Checked at $\ell_{\max}=511$, $N=1$ on realisations 0 and 1, all 5 blocks:

- shapes and dtype as in section 6; blocks 3 and 4 equal the independent `mw_to_mwss(trimmed - cmb)` exactly;
- cache: a second call takes under 0.01 s (1–16 s to build); a cache older than an input is rebuilt with identical content;
- CMB-free: the correlation of each channel of $X_s$ with $W^{\mathrm{CMB}}_s$ of the same realisation is at most 0.07 in block 0, 0.012 in blocks 1–2 and 0.007 in blocks 3–4, the same size as with the CMB of the other realisation (the null) and as that of $X_s+T_s$ (foregrounds plus noise only). In block 0 the FFP10 foregrounds, which are the same in every realisation, happen to correlate at +0.06 with the CMB of realisation 0;
- the target $T_s$ is anticorrelated with the CMB of its own realisation (−0.31 and −0.45 in block 0, −0.02 to −0.07 in blocks 1–4; null below 0.09 and 0.01): the ILC removes some CMB, which the network is meant to restore;
- shuffle ($\ell_{\max}=63$, realisations 0–9, both blocks): as required; the parent class gives bit-identical statistics, order and batches to the committed `data.py`.

Test inputs produced for this: SILC $N=1$ products for $\ell_{\max}=63$ (030 044 070, realisations 0–9) and for $\ell_{\max}=511$ realisation 1 (7.7 min on the GPU, almost all of it the ILC step).

### Step 5. CLI with `prepare` (`pipeline_ml_wavelet.py`, `pipeline_ml.py`)

Checks: the `git diff` of `pipeline_ml.py` shows the argument definitions moved into `build_parser()` with no argument, default or help text changed; `--mode prepare` of the wavelet CLI writes the maps and one statistics file per block; the rejected options of rule 6 fail with a message.

Done. `build_parser()` holds the 41 arguments unchanged (compared programmatically with the previous `parse_args`). The wavelet CLI adds `--scales`, requires `--run-id`, appends only the bank tag and `_shuffle<seed>` to it, and rejects the options of rule 6 plus `--precision 32`, `--eval-component`, `--eval-realisations` and `--model-dir`. `prepare` at $\ell_{\max}=63$ wrote one statistics file per block.

### Step 6. Training (`train_wavelet.py`, `train.py`)

`TrainWavelet` as in section 7, plus the two `train.py` edits of section 8.

About the plots: today `_finalize_training_outputs` runs after the loop (normal end, early stop, or ABORT with at least one saved checkpoint) and writes `training_metrics.png` and `prediction_examples.png` into `checkpoint_{final_epoch}/`. It is not commented out. It plots first and exports the checkpoint second, so a plotting error leaves the run without its `checkpoint_epoch_{n}.msgpack`. The edit reverses that order and guards the plots. A non-finite loss in the very first epoch still gives no plots: there is no checkpoint to plot from.

Checks:

- A small run of the current pipeline gives the same files as before the `train.py` edit.
- Small wavelet run ($\ell_{\max}=63$: two blocks, both at $L=64$; a few realisations; 2 epochs): each `scale_{s}` folder holds `config.json`, `training_log.npy`, the statistics file and `checkpoint_{n}/` with the checkpoint and both plots.
- Forcing a plot to raise still leaves the checkpoint exported.
- `--resume-training` continues a block from its own folder.

Done. `train.py`: `Train._build_dataset` and `Train._model_dir_path` (the two hooks), and `_finalize_training_outputs` exports the checkpoint first and guards each plot. Current pipeline before/after the edit ($\ell_{\max}=63$, 2 epochs): same files, bit-identical checkpoint. Wavelet run at $\ell_{\max}=63$: each `scale_{s}` folder holds the listed files; no folder appears in `ML/models`. A forced error in both plots leaves `checkpoint_epoch_{n}.msgpack` in place. `--resume-training --scales 1` continued block 1 from epoch 2 to 3. At $\ell_{\max}=511$ (default `chs`, batch 1, one epoch, 2 realisations) all five blocks train after the grid limit of section 5 was added; GPU memory after the first step: 1.0, 1.5, 4.5, 16.5, 16.5 GB for blocks 0 to 4.

### Step 7. Predict (`inference_wavelet.py`)

`predict_wavelet_coeffs(realisation)`, per block: load $X_s$; `transform`; network; `inverse_transform`; then inside `double_precision()`: resample to MW at $L_s$, load `trimmed_maps`, $W^{\mathrm{ML}}_s=W^{\mathrm{ILC}}_s-\hat R_s$, assert shape and dtype equal those of the `trimmed_maps` block, save.

Checks: for every `s`, `ml_wavelet_coeffs` has the shape and dtype of `trimmed_maps`; with the network replaced by a function returning zeros, `ml_wavelet_coeffs` equals `trimmed_maps` exactly.

Done. The network estimate in map units comes from `InferenceWavelet._predict_block_residual`, which the tests replace. Shapes and dtype equal `trimmed_maps`; the zero network gives `trimmed_maps` exactly ($\ell_{\max}=63$ and 511).

### Step 8. Synthesise (`inference_wavelet.py`)

`synthesise(realisation)`: load all blocks in order of `s`, call `MWTools.inverse_wavelet_transform(blocks, L, N_directions=1, lam=float(lam))` inside `double_precision()`, save the map.

Checks:

- **Zero test.** Feeding the `trimmed_maps` blocks gives `ilc_synth` to about $10^{-12}$ relative.
- **Oracle test.** With $\hat R_s$ replaced by the stored $T_s$ (through the same resampling), the map equals the MW map of `processed_cmb` to about $10^{-10}$ relative. This validates the `s`↔$j$ indexing, the signs, step 2, the grid rule and the synthesis in one go.

Done. `synthesise(realisation, coeffs=None)`; `coeffs` lets the tests synthesise blocks that are not on disk. Zero test: the map equals `ilc_synth` exactly (difference 0). Oracle test: $2.1\times10^{-13}$ at $\ell_{\max}=63$, $2.5\times10^{-11}$ at $\ell_{\max}=511$. Side test of section 1: $7\times10^{-16}$. Blocks 1 and 2 at $\ell_{\max}=511$: `trimmed_maps` holds a fraction $10^{-11}$ to $10^{-10}$ of its power at $\ell\ge L^{\mathrm{NN}}_s$ (the ILC weights spread it there), which the network grid drops; the block filter is zero at those $\ell$, so the synthesised map is not affected.

### Step 9. Evaluate

`_predict_realisation_outputs` returns:

- `cmb_mw`: the saved cleaned map;
- `cmb_alm`: its $a_{\ell m}$ in the MW layout $(L, 2L-1)$, computed in double precision;
- `ilc_mwss`: `ilc_synth` resampled with `mw_to_mwss`;
- `residual` and `pred_mwss`: `None`.

The parent then writes the figure and the $a_{\ell m}$. The CLI writes the npz with `alm_processed_cmb`, `alm_ilc`, `alm_ilc_ml`, plus `checkpoint_epochs` (one per block); it has its own copy of the npz writer because the existing one stores a single checkpoint number.

Plot label: in ratio spectrum plots the product of this pathway is labelled "wML CMB".

Example map plot (**can be done later, after the pipeline is finished building**): a figure like the `plot_examples` figure of the current training, drawn with healpy, for a single evaluate realisation. Three maps: `processed_cmb` (the map itself, not its wavelet coefficients), the ILC CMB, and the wavelet ML CMB.

Checks: the three output files exist per test realisation; `alm_ilc` and `alm_processed_cmb` match those of the current pipeline's npz for the same realisation, where one exists.

Done ($\ell_{\max}=63$, test realisation 9). The map, `_maps.png` and `_alm_fullsky.npz` are written; the npz holds `alm_processed_cmb`, `alm_ilc`, `alm_ilc_ml`, `realisations`, `component`, `stats_component`, `lmax` and `checkpoint_epochs`. Against the current pipeline's npz: `alm_processed_cmb` identical, `alm_ilc` to $6\times10^{-9}$ (that run was single precision). The example map plot and the ratio plot labelled "wML CMB" are cells of `run_wavelet_nn.ipynb`, not part of the pipeline.

### Step 10. Checks notebook and documentation

`tests/test_ml_wavelet.ipynb`: shapes, the zero test, the oracle test, the CMB-free check and the side test of section 1. A README section with the commands.

Done. `tests/test_ml_wavelet.ipynb` is executed at $\ell_{\max}=511$, realisation 0; it needs no trained network. README: section "Wavelet NN pipeline". Added on request: `run_wavelet_nn.ipynb` (repository root) runs prepare, train, predict, synthesise and evaluate one step at a time and shows each block's training plots when that block finishes; executed on the $\ell_{\max}=63$ test set (run id `wavelet_demo_lmax63_shuffle42`).

## 10. Left for later

Recorded so they are not lost; none is part of this build.

- **Wavelet-specific normalisation, $a$ and clip.** The wavelet coefficients do not share the value range of the ILC − CMB maps. For now the current values are inherited ($a=10^{-5}$, signed-log then z-norm, clip $\pm6.5$ in normalised units). When this is tuned: per-block values stored with each block's run and read back at inference; the clip needs an argument on `S2_UNET`.
- **Example map plot** of `processed_cmb`, ILC CMB and wavelet ML CMB for one evaluate realisation (step 9).
- **Applying to other mixtures and to the real sky** (`apply`).
- **`--ml-scales`**: use the networks of some blocks only, to measure each block's contribution.
- Masks, $N>1$, higher $\ell_{\max}$, joint fine-tuning through the synthesis.

## 11. Open items

1. **s2ai grid limits.** Decided 2026-12-10: deepest level $L=16$ (`S2AI_MIN_L = 16`), block 0 on the 128 grid (section 5).
2. **Cluster job script.** Not written; to be done later (user, 2026-12-10). The pathway needs one invocation per block.
3. **Run-id tags.** Decided 2026-12-10: no `_<filter-type>` tag; the wavelet CLI appends the bank tag and `_shuffle<seed>` only. Still open: which DISCO filter the networks use. With the default `--filter-type auto` and $N=1$ they are built with the **axisymmetric** filter (as in the current pipeline); `--filter-type directional` has to be passed to get the directional one.
4. **Batch size at $\ell_{\max}=511$.** Blocks 3 and 4 in double precision use 16.5 GB with batch 1 on the 24 GB GPU; batch 2 ran out of memory in the earlier memory measurement. `--batch-size` is one value for all blocks of an invocation; smaller blocks can take a larger batch only through separate `--scales` invocations.
5. **Folder nesting of the predictions.** Section 6 is implemented as written: `cmb_prediction/<run_id>/checkpoint_<e0>-…-<eJ>/ilc_ml_maps/`. The current pipeline nests the other way round (`<run_id>/ilc_ml_maps/checkpoint_<epoch>/`).
6. **`directional_admissibility.png`.** Done 2026-12-10: the two check figures at the end of `SimpleHarmonicWindows.build_s2wav_filters` (`harmonic_response.py`) are commented out, so no window opens and the file is no longer written, in SILC runs as well. The `no_new_figures` helper of the wavelet code is removed.
7. **Untested combinations.** A `+`-joined `--component`, `cfn-pysm` and `--deproject` go through inherited code paths and were not run in the wavelet pathway.
8. **Re-training in an existing run folder.** As in the current pipeline, `train` without `--resume-training` in a folder that already has `checkpoint_<n>/` starts from epoch 1 and leaves the old folders; `predict` takes the highest epoch. Use a new `--run-id` (the notebook refuses to retrain a block that has a checkpoint).
9. **`train.py` overlap.** The step 6 edits sit next to the uncommitted batch-guard edits already in `train.py`; the two are separate hunks of one diff.
