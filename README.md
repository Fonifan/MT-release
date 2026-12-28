# Patient

**This is the final paper version. Its experiments, the changes against the thesis release and the
commands to reproduce them are in `CHANGES.md`.** The text below describes the thesis release, whose
scripts expect the original protocol. Python 3.13 and `requirements.txt` are what the paper version ran with.

Research code for **Latent State Inference as a Mechanism for Fear Extinction
and Spontaneous Recovery**, by Ivan Manoilov and Sebastian Tschiatschek,
University of Vienna.

## Install

Tested with CPU Python 3.12.12. The dependency versions are pinned.

```bash
conda env create -f environment.yml
conda activate patient-extinction
```

Alternatively use a Python 3.12 environment with
`python -m pip install -r requirements.txt`.
Install Inkscape to export the architecture diagram as PNG.
`--svg-only` skips that conversion.

## Run the experiments and generate figures

From the repository root, run

```bash
python run_all.py
```

This trains the reference and eight mechanistic or controller ablations across
seeds 24–29 under abrupt and linear extinction. It completes reference training
before branching the delay intervention. It then trains cause-specific observation
decoders, runs their CS+/CS− continuations, trains pixel-change extinction agents,
and tests both cue branches. It produces plots, six numerical CSV exports and
a JSON metrics export.

Results go under `outputs/current/` with runs, figures, tables and per-stage logs.
The full suite trains 120 agents and executes 468 continuations, with 72
additional copies of the matched fixed-cue controls in the pixel study.
Use a fresh output directory for another run.

```bash
# Smaller execution check across both schedules and every current ablation
python run_all.py --seeds 24 --jobs 2 --output outputs/seed24

# Inspect the commands without running them
python run_all.py --dry-run

# Also run the optional 97-setting sensitivity grid around the current reference
python run_all.py --grid --output outputs/with_grid
```

Grid search uses seed 24 and runs after the main suite. It has a separate output
directory and does not reuse historical runs.

## Generate figures from saved results

The current data archive is separate from Git. Both feature inputs are already
in the checkout.

```bash
python run_all.py --plots-only --archive /path/to/patient-current-data-v3.tar.gz
```

After restoration, the same command can be run without `--archive`.
To plot a newly completed suite, point to its runs directory.

```bash
python run_all.py --plots-only --data-root outputs/seed24/runs \
  --seeds 24 --output outputs/seed24_plots
```

Plots show means and sample SDs. Single-seed runs have no across-seed uncertainty
estimate. No smoothing is applied to freezing or actor probabilities. Some
sampled-action diagnostic plots use within-phase smoothing.

## Inputs and repository layout

`data/cs_features.pt` is the immutable original cue cache.
`data/pixel_path/pixel_features.pt` stores the complete encoded 850-step RGB
crossfade with the original fixed normalization. Original CS+ pixels are excluded.
Reproduction starts from these caches. The procedural images and alternative
cache under `examples/` are separate illustrative inputs.

- `model/patient/` implements the model, training, continuations and diagnostics.
- `data/` implements observation sampling, image loading and feature preparation.
- `experiments/` contains the current experiment and optional grid drivers.
- `analysis/` generates plots and numerical summaries.
- `artifacts/` describes the current archive, runtime and training dependencies.
- `runs/` holds restored evidence and is ignored by Git.
- `outputs/` holds newly executed or regenerated results and is ignored by Git.

Historical grids, controller searches, calibration campaigns and the earlier
shared-decoder cue diagnostic are preserved in the previous external archives.
They are outside the current execution suite.

## Analysis code

The manuscript defines the methods. These modules execute the calculations from
trial logs so the plotted curves and reported table values can be reproduced.
For example, the table code averages the first five final-test trials per seed,
forms the paired condition differences and reports their mean and sample SD
across seeds. It also exports cause counts, avoidance criteria and the actual
reference configuration.

| Files under `analysis/` | Role |
| --- | --- |
| `reproduce_figures.py` | Calls the figure generators used by the root command |
| `make_results_plots.py`, `make_cue_plot.py` | Plot reference, ablation and cue-study trajectories |
| `make_methods_architecture.py` | Generates the architecture illustration |
| `reproduce_tables.py`, `cue_tables.py` | Calculate table values from the logged trials |
| `fetch_data.py` | Unpacks and verifies the saved-data archive when `--archive` is supplied |
| `paths.py`, `__init__.py` | Shared paths and Python package setup |

Three utilities are optional for ordinary execution. `build_data_bundle.py`
creates a distribution archive. `verify_cues.py` compares new outputs with saved
results. `prepare_retained_data.py` rebuilds combined `full.csv` histories for
individual-run diagnostics and campaign completeness checks. Fresh training
creates these histories itself. The main figure and table commands read separate
training and continuation trajectories.

The archive descriptor and extraction manifest under `artifacts/` identify the
saved files and their checksums. The run dependency map identifies shared
reference training for the delay ablation. The archive remains separate from Git.

The input encoder is TorchVision `ResNet18_Weights.IMAGENET1K_V1`. Its original
weight-file SHA-256 is
`f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`.
Fresh experiment runs use the included caches without downloading encoder weights.

To run the separate alternative-input example, use

```bash
bash run_patient_pair.sh outputs/example 24 24 --no-plots --torch-threads 1 \
  --set feature_cache_path=examples/procedural_features.pt
```

This example cache uses earlier normalization and differs from a fresh cache
built with the current fixed-normalization pipeline.
