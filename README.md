# PIAD_Ext — Physics-Informed Anomaly Detection for UAVs (extended)

Extension of the [PyTorch](https://pytorch.org/) code for our IEEE RA-L paper

> **"Physics-informed Anomaly Detection for Unmanned Aerial Vehicles"**
> Yifan Guo, Kartik A. Pant, Inseok Hwang — *IEEE Robotics and Automation Letters*, 2025

The original paper treats anomaly detection as a **binary** problem on a single GPS-spoofing
dataset. This repository extends it to **multi-label** detection and identification over four
UAV datasets, adds per-class centroids and a contrastive term to the objective, and ships a
benchmark harness covering nine baselines, wandb sweeps and plotting scripts.

The proposed method is referred to as **PCAD** in code, sweeps and result tables
(`src/main_all.py`, run name `PCAD`). Internally it is the `DeepSADTrainerPhysical` /
`MLP_Physical` stack.

---

## What is new relative to the RA-L code

| | RA-L version | This repository |
|---|---|---|
| Label space | scalar (normal / anomaly) | multi-hot over anomaly classes, several faults may be active at once |
| Objective | Deep SAD + prediction | + multi-label directional contrastive + per-class soft clustering |
| Representation | one center `c` | `c_normal` + one centroid per known anomaly class |
| Output | binary score | binary score, per-class multi-hot prediction, explicit *unknown anomaly* column |
| Datasets | GPS spoofing | Pegasus (Isaac Sim / PX4), ALFA, spoofing (multi-profile), spoofing + wind |
| Baselines | Deep SAD | + RoSAS, SimAD, CATS, TimesNet, NNG-Mix, DASO, SimPro, CCL |
| Experiment mgmt | manual runs | wandb sweeps (`src/sweeps/*.yaml`), export + plotting scripts |

---

## Repository layout

```
src/
  main_all.py          PCAD — the proposed method (main entry point)
  main_<BASELINE>.py   one entry point per baseline
  test_<X>.py          evaluate a saved checkpoint, same metric printout as the mains
  setting.py           global network shape (hd1, hd2, rep) set once per run
  DeepSAD.py           model wrapper: build / train / test / save / load
  optim/
    DeepSAD_trainer_physical.py   PCAD training, validation, test, augmentation
    DeepSAD_trainer.py            vanilla Deep SAD
    ae_trainer.py, vae_trainer.py, SemiDGM_trainer.py
  networks/
    main.py            build_network / build_network_physical / build_network_cats factories
    mlp.py             MLP, MLP_Physical, MLP_Residual, MLP_State_Only, MLP_Autoencoder
    lstm.py, vae.py, dgm.py, transformer.py
  datasets/
    main.py            load_dataset(...) dispatcher
    Pegasus.py ALFA.py spoofing*.py spoof_wind.py Jet.py
    preprocessing.py   create_semisupervised_setting (multi-hot + legacy scalar paths)
    read_*.py          raw-log → .npy preprocessing (ALFA CSVs, ROS bags, C-MAPSS)
    export_wandb.py    pull sweep results into a spreadsheet
  baselines/           baseline implementations, adapted to this project's data interface
  utils/metrics.py     shared metrics (multi-hot, binary, affiliation) and label conversions
  visualization/       result plots, embedding plots, loss landscape, root-cause analysis
  sweeps/*.yaml        wandb sweep configs
data/                  datasets (git-ignored except the committed .npy/.npz archives)
log/                   per-dataset run logs
saved_model/           checkpoints
```

---

## Datasets

`load_dataset` in [src/datasets/main.py](src/datasets/main.py) dispatches by name. The four
datasets wired into every current entry point and sweep:

| Name | Source | Window | Classes (`outlier_classes`) |
|---|---|---|---|
| `Pegasus` | Isaac Sim / PX4 SITL flight logs, `data/Pegasus/dataset.npz` | 20 × 44 | 1 spoofing, 2 replay, 3 gyro bias, 4 motor fault, 5 motor delay, 6 GPS denial, 7 IMU HF noise |
| `ALFA` | ALFA fixed-wing failure dataset, `data/ALFA/*_all.npy` | 40 × 47 | 1 engine, 2/3 aileron (R/L), 4 elevator stuck, 5/6/7 rudder (L/R/zero); codes 8/9 are multi-failure flights and set two bits |
| `spoofing_multi_profile` | GPS spoofing, linear + sinusoid profiles | flat 1200 | 1 linear attack, 2 sinusoid attack |
| `spoofing_wind` | spoofing under wind disturbance | flat 1200 | 1 linear attack, 2 sinusoid attack |

Every dataset yields 5-tuples `(window, label_multihot, semi_target_multihot, index, signal_next)`,
where `signal_next` is the ground-truth sensor vector at `t+1` used by the prediction branch.
Splits are train / val / test, with the validation set carved out as 50 % of the held-out split.

Labels are **multi-hot** of shape `(n_anomaly_classes,)`. `semi_target` encodes supervision:

- all `-1` → unlabeled
- all `0` → labeled normal
- one or more `1`s → labeled anomaly (possibly several classes at once)

The labeled/unlabeled/polluted mixture is built by `create_semisupervised_setting` from three
ratios: `ratio_known_normal`, `ratio_known_outlier`, `ratio_pollution`.

Other dataset classes (`spoofing`, `spoofing_flat`, `spoofing_state_only`, the
`*_other_attack` and `*_unsupervised` variants) are kept from earlier experiments and are still
loadable. `datasets/Jet.py` (C-MAPSS) exists but is not registered in `load_dataset`.

---

## PCAD

Entry point: [src/main_all.py](src/main_all.py). Per-dataset defaults live in `DATASET_CONFIGS`
there; the network shape is published through the `setting` module before anything is built.

### Architecture

`MLP_Physical` ([src/networks/mlp.py](src/networks/mlp.py#L58)) maps a flattened window to a
representation and a one-step-ahead sensor prediction:

```
window (batch, x_dim) ──► Encoder (Linear+BN+LeakyReLU ×2, no bias) ──► z (batch, rep)
                                                                       │
                                                                       ├─► DecoderSimple ──► ŝ_{t+1} (batch, out_dim)
                                                                       └─► project_head (currently unused)
```

With the default `setting_hypers = [256, 512, 256, 2.0]`: hidden dims 256 → 512, `rep = 256`
(the fourth entry, `T`, is currently unused). `x_dim` / `out_dim` are per dataset — Pegasus
880 / 44, ALFA 1880 / 47.

### Objective

```
L = λ_sad·L_sad + λ_pred·L_pred + λ_dir·L_dir + λ_cluster·L_cluster
```

Defaults `λ = {sad: 1.0, pred: 4.8, dir: 5.0, cluster: 1.7}` (`_COEFF` in `main_all.py`;
overridable per run through the sweep `coeff` parameter).

- **`L_sad` — Deep SAD hypersphere.** Labeled normals *and* unlabeled samples minimize
  `‖z − c_normal‖²`; labeled anomalies minimize `1/(‖z − c_normal‖² + ε)`.
- **`L_pred` — physics prediction.** `MSE(ŝ_{t+1}, s_{t+1})`, forcing the encoder to carry the
  system dynamics.
- **`L_dir` — multi-label directional contrastive.** Over labeled samples only. Pairwise cosine
  similarities scaled by `τ = 0.5`; two samples are positives if both are normal or if their
  multi-hot label vectors share at least one active class (`y_i·y_j > 0`). Loss is
  `logsumexp(A/τ over non-self) − mean(A/τ over positives)`.
- **`L_cluster` — soft clustering.** Labeled normals → `c_normal`; each labeled anomaly → the
  centroid of its class; unlabeled samples → their nearest centroid.

Centroids (`c_normal`, `c_outlier_1..K`) are recomputed from labeled samples after every epoch,
with near-zero coordinates pushed off zero and classes absent from a pass keeping their previous
value.

### Augmentation

`aug_mode` (default `'gaussian'`), applied per batch to labeled samples:

- `gaussian` — two extra noisy copies of each labeled sample, σ = 0.05 on both the window and
  `signal_next`.
- `nngmix` — KD-trees over the training pool; each labeled anomaly is mixed with a nearest
  neighbour (normal-pool or anomaly) using `λ ~ Beta(0.2, 0.2)`. The same `λ` is applied to the
  window and to `signal_next`, so the physics pair stays consistent.
- `both` — gaussian, then NNGMix on the result.

### Inference

Two decision rules, selected with `--eval_rule`:

- `threshold` (default) — anomaly score is `‖z − c_normal‖²`; the binary threshold is Youden's
  index on the validation ROC curve, and each known class gets its own Youden threshold on
  `−‖z − c_outlier_k‖²`, also calibrated on validation.
- `probability` — cosine distance to every centroid turned into an inverse-distance
  distribution; anomaly score is `1 − P(normal)`, binary cut at `P(normal) < 0.5`, per-class cut
  at `P(class) > 0.3`.

Either way, samples predicted normal are zeroed out in the multi-hot prediction, and an extra
**unknown-anomaly** column fires when a sample is flagged anomalous but no known class does.
Ground truth is reshaped the same way, so unseen anomaly types are scored explicitly.

### Training schedule

Adam, `lr = 1e-4`, weight decay `5e-7`, batch size 128, 700 epochs with `MultiStepLR`
(milestones `[200, 400, 600, 800]`, γ = 0.1), gradient clipping at norm 1.0. Validation runs
every 100 epochs; the checkpoint with the best validation AUC — network, centroids and per-class
thresholds together — is what gets tested.

### Reported metrics

`main_all.py` prints and logs to wandb: multi-hot F1 (macro / weighted), Hamming accuracy,
macro recall; binary AUC, F1, accuracy, recall, MCC; and affiliation precision/recall/F1
(`p_aff`, `r_aff`, `f_aff`, Huet et al. NeurIPS 2022) for event-level temporal credit.

---

## Baselines

Each baseline has a `main_*.py` (train + evaluate) and most have a `test_*.py` (evaluate a saved
checkpoint with the same printout). All of them consume the same `load_dataset` splits, so
numbers are directly comparable.

| Entry point | Method | Reference |
|---|---|---|
| `main_SAD.py` | Deep SAD | Ruff et al., ICLR 2020 |
| `main_res.py` | PIPDres — residual prediction variant | RA-L paper |
| `main_RoSAS.py` | RoSAS, robust semi-supervised anomaly scoring | KDD 2023 |
| `main_SimAD.py` | SimAD, dissimilarity-based TS anomaly detection | IEEE TNNLS 2025 |
| `main_CATS.py` | CATS, contrastive learning for TS anomaly detection | IEEE BigData 2024 |
| `main_TimesNet.py` | TimesNet (unsupervised, reconstruction error) | ICLR 2023 |
| `main_NNGMix.py` | NNG-Mix pseudo-anomaly generation | — |
| `main_DASO.py` | DASO, distribution-aware pseudo-labels | CVPR 2022 |
| `main_SimPro.py` | SimPro, probabilistic long-tailed SSL | ICML 2024 |
| `main_CCL.py` | CCL, continuous contrastive learning | NeurIPS 2024 |

The image-classification baselines (DASO, SimPro, CCL) were re-implemented with an MLP backbone,
Gaussian-noise augmentation instead of RandAugment, and multi-hot → single-label collapsing; see
each module's docstring in `src/baselines/` for the exact deviations from the original papers.

---

## Installation

```bash
pip install -r requirements.txt
```

Beyond the usual PyTorch / scikit-learn / wandb stack, the requirements pin two git
dependencies: `affiliation` (affiliation metrics) and `PyHessian` / `hessian-eigenthings`
(loss-landscape scripts only). `rosbags` is needed only to re-run `datasets/read_bags_any.py`.

---

## Running

All commands are run from the repository root; entry points resolve `./data`, `./log` and
`./saved_model` relative to it.

### PCAD

```bash
# terminal run, no wandb account needed
python src/main_all.py --dataset Pegasus --no_wandb \
    --ratio_known_normal 0.05 --ratio_known_outlier 0.05 --ratio_pollution 0.05

python src/main_all.py --dataset ALFA --eval_rule probability --save
```

Flags: `--dataset {Pegasus, ALFA, spoofing_multi_profile, spoofing_wind}`, the three label
ratios, `--eval_rule {threshold, probability}`, `--save`, `--no_wandb`. Note that the seed is
currently pinned to 42 inside `__main__` regardless of `--seed` or the sweep value.

Known anomaly classes are taken from `DATASET_CONFIGS` only when `ratio_known_outlier > 0`;
otherwise the run is fully unsupervised on the anomaly side.

### Baselines

Only `main_CATS.py` and `main_SimAD.py` fall back to their own CLI args when no sweep config is
present, so those two run standalone:

```bash
python src/main_CATS.py  --dataset Pegasus --encoder_type mlp
python src/main_SimAD.py --dataset ALFA --d_model 64 --n_layers 2
```

`main_SAD.py`, `main_RoSAS.py`, `main_TimesNet.py`, `main_NNGMix.py`, `main_DASO.py`,
`main_SimPro.py` and `main_CCL.py` read `ratios` and `seed` straight out of `wandb.config`, so
they must be launched by a sweep agent (below) — running them bare raises on the missing config
key. `main_res.py` is pinned to the legacy `spoofing_state_only` dataset.

### Evaluating a checkpoint

```bash
python src/test_CATS.py --checkpoint ./saved_model/cats_checkpoint.pt --dataset Pegasus
python src/test_RoSAS.py --checkpoint ./saved_model/rosas_checkpoint.pt --dataset ALFA
```

`test_physical.py` (PCAD checkpoints, Pegasus only) is currently out of sync with
`load_dataset`: it still passes a `subclasses=` argument that the loader no longer accepts, so it
raises a `TypeError` before evaluating. Drop that argument to use it.

### Sweeps

```bash
wandb sweep src/sweeps/sweep_all.yaml      # then run the printed `wandb agent ...`
```

Sweeps pass `ratios: [ratio_pollution, ratio_known_outlier, ratio_known_normal]` — note the
order — plus `dataset` and `seed`. `sweep_ablation.yaml` additionally bundles the four loss
weights as `coeff: [sad, pred, dir, cluster]`, so a grid produces one run per ablation instead of
the cartesian product. One sweep config exists per method.

### Results and figures

```bash
python src/datasets/export_wandb.py                                  # sweeps → spreadsheet
python src/visualization/plot_results_configs.py --metrics bin_f1 mh_recall test_auc
python src/visualization/plot_results_gap.py --metrics test_auc      # PCAD vs best baseline
python src/visualization/rca_centroid_distance.py --dataset ALFA \
    --checkpoint <ckpt> --classes 2,3 1 4                            # centroid confusion view
```

`plot_results*.py` read a `results.xlsx` whose path is hard-coded at the top of
`plot_results.py`; pass `--xlsx` to point elsewhere. `compute_landscape.py` +
`landscape_disp.py` reproduce the loss-landscape figures.

### Data preparation

The committed `.npy` / `.npz` files under `data/` are ready to use. To rebuild them from raw
logs: `datasets/read_ALFA_single_failure.py` (ALFA CSV topics → windows),
`datasets/read_bags_any.py` (ROS bags → arrays), `datasets/read_Jet.py` (C-MAPSS).

---

## Citation

```bibtex
@article{guo2025physics,
  title={Physics-informed Anomaly Detection for Unmanned Aerial Vehicles},
  author={Guo, Yifan and Pant, Kartik A and Hwang, Inseok},
  journal={IEEE Robotics and Automation Letters},
  year={2025},
  publisher={IEEE}
}
```
