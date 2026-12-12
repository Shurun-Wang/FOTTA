# FOTTA

Research code for the accepted paper **Fuzzy-Logic Driven Online Test-Time Adaptation for Robust Long-Term Myoelectric Control**.

FOTTA adapts an sEMG gesture recognizer to cross-day signal shifts using unlabeled target windows. It combines prediction entropy and the top-two probability margin through fuzzy rules, updates gesture-class prototypes from high-confidence features, and uses the prototypes to refine low-confidence pseudo-labels before updating the model.

This repository provides the SeNic and GRABMyo benchmark pipeline with an XceptionTime backbone, comparison methods, and simulated stream perturbations.

## Installation

Run the commands from the repository root in a Python virtual environment. Install [PyTorch](https://pytorch.org/get-started/locally/) for your platform, then install the remaining dependencies:

```bash
python -m pip install numpy pandas scipy scikit-learn
```

The benchmark scripts specify `cuda:0`. For a CPU run, pass `--device cpu` to `main.py` or set `dev="cpu"` in the script. On compatible Apple hardware, use `--device mps` with an MPS-enabled PyTorch build.

## Data preparation

Obtain the datasets from their original providers and follow their respective terms. Paths are relative to the repository root.

| Dataset | Expected input | Benchmark split |
| --- | --- | --- |
| [SeNic](https://github.com/BoZhuBo/SeNic) | `datasets/senic/h<SUBJECT>/<DAY>/emg_p<P>_r<R>_<GESTURE>.csv`. Use subjects `0`–`5`, day folders `0`–`9`, and headerless CSVs with eight signal columns. | Day `0` supplies training repetitions `r0` and `r1` and the remaining eligible repetition for validation. Days `1`–`9` supply the target streams. |
| [GRABMyo](https://physionet.org/content/grabmyo/1.1.0/) | `datasets/grabmyo/Session<N>_converted/session<N>_participant<ID>.mat`, with sessions `1`–`3` and participant IDs `1`–`43`. | Session `1` supplies the first five trials for training and the last two for validation. Sessions `2` and `3` supply the target streams. |

The GRABMyo loader expects a MATLAB variable named `DATA_WRIST` indexed by trial and gesture. The first session must contain seven trials, and the loader expects all 17 classes, including rest, with each recording shaped as `samples × 12 wrist channels`. The loader expects converted `.mat` files. Conversion from the original PhysioNet recordings is a separate preparation step.

Both loaders resample signals to 2 kHz, extract 200 ms windows with a 50 ms hop, and normalize each channel using source-training statistics. The benchmark loaders shuffle windows within each target day or session using the run seed. Adaptation then processes that fixed order one window at a time. The model and prototype memory carry across the target days or sessions in each FOTTA run.

## Quick start

Run one subject and seed on each dataset:

```bash
python main.py --dataset senic --subject 0 --algo FOTTA --seed 1 --device cpu
python main.py --dataset grabmyo --subject 1 --algo FOTTA --seed 1 --device cpu
```

`main.py` trains the source model if a matching checkpoint is missing, then runs target evaluation and prints accuracy for each day or session. Checkpoints are stored as `checkpoints/<dataset>/XceptionTime/S<subject>/best_model_<seed>.pth`. Use a fresh checkpoint if you change the source preprocessing or training configuration.

For all benchmark subjects and seeds `1`–`5`, run:

```bash
bash scripts/senic.sh
bash scripts/grabmyo.sh
```

The FOTTA defaults are a 32-window adaptation batch (`--test_batch 32`), an update every 32 windows (`--stride 32`), one gradient step per update (`--adapt_step 1`), prototype momentum `0.1` (`--momentum 0.1`), and fuzzy parameters `k=1`, `c=0.2` (`--fuzzy_par_k 1 --fuzzy_par_c 0.2`). Here `--stride` is the update interval in windows. For a source-only baseline, use `--algo no_adapt`. Other baseline identifiers are `bn_adapt`, `CoTTA`, `SAR`, `DELTA`, `TTIME`, and `T2A`.

## Stream stress tests

Append one of these option sets to a benchmark command:

| Perturbation | Example options |
| --- | --- |
| Electrode shift | `--disrupt electrode_shift --disrupt_ratio 0.5` |
| Additive Gaussian noise at 0 dB SNR | `--disrupt gaussian_noise --disrupt_ratio 0.5` |
| Class imbalance | `--disrupt class_imbalance --imbalance_count 24` |
| Corrupted initial batches | `--disrupt uniform_poor --poor_batches 3` |

The shift and Gaussian noise helpers operate on the specified fraction at the end of each stream. For the default batch size of 32, `--imbalance_count 24` sets the number of windows drawn from the designated dominant class per batch. Use `--disrupt none` for the unperturbed benchmark.

## Repository layout

| Path | Purpose |
| --- | --- |
| `main.py` | Dataset selection, source training, and online evaluation |
| `source_train.py` | Source training and checkpoint selection on the validation split |
| `architectures/XceptionTime.py` | sEMG gesture classifier |
| `methods/FOTTA.py` | Fuzzy confidence stratification, prototype refinement, and model updates |
| `methods/` | Baseline implementations |
| `datasets/` | Dataset loaders and stream perturbations |
| `scripts/` | Benchmark runs across subjects and seeds |

## Citation

If you use this code, please cite **Fuzzy-Logic Driven Online Test-Time Adaptation for Robust Long-Term Myoelectric Control** and the original dataset publications for the data used in your experiments.
