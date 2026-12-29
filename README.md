# WAE-Robot: Action-Anchored JEPA World Models for Real-Time Embodied Control

[![Leaderboard](https://img.shields.io/badge/LatentBench--Robo_Track_1-%231_(79.5%25)-2A9D8F?style=for-the-badge)](https://github.com/WayneJin0918/LatentLab)
[![Pure Euclidean](https://img.shields.io/badge/Open--Source_Euclidean-78.1%25_(%231)-1858A0?style=for-the-badge)](#latentbench-robo-track-1)
[![Companion VAJP](https://img.shields.io/badge/Backbone-VAJP_(arXiv:2612.29977)-6747D8?style=for-the-badge)](https://github.com/Zihan-Zoe/VA-Joint-Predictor)
[![License: MIT](https://img.shields.io/badge/License-MIT-475569?style=for-the-badge)](LICENSE)

**Zihan Jin**, **Shawn Li**, **Dongze Ye**, **Yuehan Qin**, **Yue Zhao**, **Defu Cao**  
*University of Southern California* · Contact: `zihanjin@usc.edu`

> Official code and verified results for **WAE Technical Report: Action-Anchored JEPA World Models for Real-Time Embodied Control** (December 2026).

---

<p align="center">
  <img src="assets/fig_overview.png" alt="WAE Technical Report Results at a Glance" width="100%">
</p>

## Overview

**World-Anchored Encoders (WAE)** is a decoder-free JEPA world model for real-time robot control trained end to end from random initialization with **no distributional regularizer (`lambda_reg = 0`)**, **no EMA teacher**, and **no visual pretraining**.

Instead of pushing latents toward an isotropic Gaussian (`SIGReg` / `VICReg`) or importing a large pretrained visual backbone, WAE anchors its encoder through the robot's own executed actions: one shared bidirectional masked Transformer (from [VAJP](https://github.com/Zihan-Zoe/VA-Joint-Predictor)) predicts masked actions from visible frames that include what each action caused. A collapsed encoder cannot predict actions that vary across states, while the unregularized latent space stays free to keep the low-dimensional, non-convex geometry of the physical workspace.

**Key highlights:**
- **#1 on `LatentBench-Robo` Track 1 from scratch (`8.4M` params):** `79.5%` weighted success (`67.1%` OOD) in the official leaderboard submission, and `78.1%` in this open-source Pure Euclidean MSE release — ahead of every pretrained and regularized entry, with `0/30` collapsed runs and `100%` safety compliance.
- **Millisecond control from one checkpoint:** `5.3 ms` per step for **1-Shot** single-pass readout (`79.4%` PR #4 / `77.8%` Pure Euclidean), `4×` faster than `JAM-Small` (`21.8 ms`), and `9.5 ms` for **Flow-Steer** (`79.5%` / `78.1%`).
- **One shared hyperparameter set across all 10 tasks:** no per-task tuning, no regularizer, no EMA teacher, no pixel decoder.

---

## Quick Start

### 1. Environment Setup

Clone this repository and the official [`LatentLab`](https://github.com/WayneJin0918/LatentLab) benchmark (which provides the MuJoCo / robosuite `LatentBench-Robo` environments and the shared `DualViewResNetSpatialEncoder` backbone):

```bash
git clone https://github.com/Zihan-Zoe/WAE-Robot.git
cd WAE-Robot

# Install PyTorch for your CUDA setup, then:
pip install -r requirements.txt

# Clone LatentLab (install its MuJoCo/robosuite dependencies per its README)
git clone https://github.com/WayneJin0918/LatentLab.git external/LatentLab
```

### 2. Run WAE (Pure Euclidean MSE) on `LatentBench-Robo` Track 1

Fast 1-seed smoke check on a single task:

```bash
python scripts/run_wae_robo_euclidean.py \
  --latentlab-dir external/LatentLab \
  --tasks panda_lift_distractor \
  --quick
```

The quick mode (`900` transitions, `260` updates, one seed) only checks that the pipeline runs end to end; its success rates are not comparable to the full protocol, and Flow-Steer typically needs the full training budget.

Full 10-task × 3-seed benchmark (`2,400` transitions/task, `540` updates, seeds `42, 123, 2026`, `< 2 hours` on a single RTX 6000 Ada):

```bash
python scripts/run_wae_robo_euclidean.py \
  --latentlab-dir external/LatentLab \
  --out outputs/wae_robo_euclidean/wae_pure_euclidean_mse_full3seed.json
```

If MuJoCo / robosuite lives in a separate Python environment, pass `--mj-python /path/to/mujoco/python`. You can also set `LATENTLAB_REPO=/path/to/LatentLab` instead of `--latentlab-dir`.

### 3. Verify All Technical Report Tables (CPU, `< 0.1 s`)

```bash
python scripts/reproduce_tables.py
```

---

## Open-Source Pure Euclidean Release vs. Leaderboard Submission

This repository releases the clean **Pure Euclidean MSE** version of `WAERoboV2` ([`scripts/run_wae_robo_euclidean.py`](scripts/run_wae_robo_euclidean.py)). It is identical to our merged `LatentLab` PR #4 submission (`scripts/repro/run_wae_robo_v2.py`) in architecture, data, seeds, and every hyperparameter except one single-variable change:

```python
# Leaderboard PR #4 (L2-normalized latent MSE)
l_fwd   = F.mse_loss(F.normalize(z1_hat, dim=-1), F.normalize(z1.float(), dim=-1))
l_bwd   = F.mse_loss(F.normalize(z0_hat, dim=-1), F.normalize(z0.detach().float(), dim=-1))
l_bel_z = F.mse_loss(F.normalize(z0_bel, dim=-1), F.normalize(z0.detach().float(), dim=-1))

# Open-source release (Pure Euclidean MSE — preserves latent scale & Euclidean forward R^2)
l_fwd   = F.mse_loss(z1_hat, z1.float())
l_bwd   = F.mse_loss(z0_hat, z0.detach().float())
l_bel_z = F.mse_loss(z0_bel, z0.detach().float())
```

Using plain unnormalized Euclidean MSE aligns the robotic release with standard WAE dynamics modeling, keeps **#1** on `LatentBench-Robo` Track 1 (`78.1%` Flow-Steer / `77.8%` 1-Shot, `+9.5` pts above `#3 JAM-Small`), achieves **`0.820`** mean unnormalized Euclidean forward $R^2$ across all 30 runs, and maintains **`0/30`** collapsed runs and **`100%`** safety.

---

## Results

### `LatentBench-Robo` Track 1

10 manipulation tasks (5 Simple + 5 Hard) × 3 seeds (`42, 123, 2026`), `2,400` transitions/task, `540` `AdamW` updates, one hyperparameter set across all tasks. Weighted SR $= 0.45 \times \mathrm{Simple} + 0.55 \times \mathrm{Hard}$.

| Rank | Method | Visual Encoder | Simple (5T) | Hard (5T) | **Weighted SR** | **OOD** | Latency |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **WAE (Flow-Steer)** | from scratch | `97.2%` | **`65.0%`** | **`79.5%`** | **`67.1%`** | `9.49 ms` |
| **2** | **WAE (1-Shot)** | from scratch | **`97.8%`** | `64.4%` | `79.4%` | **`67.1%`** | `5.26 ms` |
| — | **WAE (Flow-Steer)**† (Pure Euclidean) | from scratch | `96.1%` | `63.3%` | `78.1%` | `62.5%` | `9.61 ms` |
| — | **WAE (1-Shot)**† (Pure Euclidean) | from scratch | `96.1%` | `62.8%` | `77.8%` | `62.9%` | `5.34 ms` |
| 3 | `JAM-Small` | pretrained `DINOv3-S` | `74.4%` | `63.9%` | `68.6%` | `59.2%` | `21.8 ms` |
| 4 | `GramReg-WAM` | scratch + GramReg | `56.1%` | `50.0%` | `52.7%` | `44.2%` | `7.00 ms` |
| 5 | `GramReg-WAM` (+MPC) | scratch + GramReg | `57.2%` | `48.3%` | `52.3%` | `46.2%` | `13.2 ms` |
| 6 | `LeWAM` (+Noise-Steer) | scratch + `SIGReg` | `58.3%` | `34.4%` | `45.2%` | `37.9%` | `6.32 ms` |
| 7 | `Flow-Diffusion` | scratch | `52.8%` | `36.7%` | `43.9%` | `33.3%` | `2.92 ms` |
| 8 | `LeWAM` (Direct Flow) | scratch + `SIGReg` | `60.6%` | `28.3%` | `42.8%` | `32.1%` | `4.25 ms` |
| 9 | `DINO-WM` | frozen `DINOv2-S` | `67.2%` | `18.3%` | `40.3%` | `33.3%` | `6.91 ms` |
| 10 | `LeWM + GramReg` | scratch + GramReg | `36.1%` | `38.9%` | `37.6%` | `34.2%` | `6.87 ms` |
| 11 | `LeWM` (+SFT actor) | scratch + `SIGReg` | `42.8%` | `28.3%` | `34.8%` | `32.5%` | `2.00 ms` |
| 12 | `HA-CALI+GRU` | scratch | `39.4%` | `13.9%` | `25.4%` | `24.6%` | `2.53 ms` |
| 13 | `TD-MPC2` | scratch | `31.1%` | `0.6%` | `14.3%` | `10.4%` | `3.87 ms` |

<p align="center">
  <img src="assets/fig_latentbench_robo_track1.png" alt="LatentBench-Robo Track 1 Leaderboard and Hard Tasks" width="100%">
</p>

### Ablation 1: Removing `SIGReg` Preserves Non-Convex `TwoRoom` Geometry

Same randomly initialized `ViT-Tiny` + bidirectional masked Transformer (`8.2M` params, single-stage, 300 episodes, seed 42):

| Readout | Anchor | $\lambda_{\mathrm{reg}}$ | EffRank | State $R^2$ | Cross-wall | 1-Shot SR | Planner SR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Mask | `SIGReg` | `0.09` | `41.6` | `0.947` | `8.59%` | `54.0%` | `56.0%` |
| Mask | **WAE** | **`0`** | **`4.9`** | **`0.994`** | **`0.00%`** | **`92.0%`** | **`88.0%`** |
| Flow | `SIGReg` | `0.09` | `21.4` | `0.675` | `15.5%` | `26.0%` | `20.0%` |
| Flow | **WAE** | **`0`** | **`5.8`** | **`0.947`** | **`0.09%`** | **`66.0%`** | **`88.0%`** |

<p align="center">
  <img src="assets/fig_tworoom_geometry.png" alt="TwoRoom Latent Geometry With and Without SIGReg" width="96%">
</p>

### Ablation 2: Anchoring on Consequences vs. Single-Frame Action Prediction

As offline data move from `100%` expert demonstrations to `0%` (pure random play) on the controlled `LatentLab` anti-collapse backbone (3 seeds), WAE keeps a `0.715` cube-state $R^2$ (`+0.137` over `1-Frame BPTT`):

| Expert Share | WAE Cube $R^2$ | `1-Frame BPTT` $R^2$ | $\Delta R^2$ | `1-Frame BPTT` SR |
| :---: | :---: | :---: | :---: | :---: |
| `100%` | **`0.847`** | `0.749` | `+0.098` | `100.0%` |
| `50%` | **`0.755`** | `0.659` | `+0.096` | `58.3%` |
| `15%` | **`0.736`** | `0.608` | `+0.128` | `2.8%` |
| `0%` | **`0.715`** | `0.578` | **`+0.137`** | `0.0%` |

---

## Repository Structure

```text
WAE-Robot/
├── README.md
├── LICENSE
├── requirements.txt
├── scripts/
│   ├── run_wae_robo_euclidean.py               # Open-source Pure Euclidean MSE WAE runner (LatentBench-Robo Track 1)
│   └── reproduce_tables.py                     # Reproduces & asserts Tables 1, 2, 3, and per-task breakdowns
├── results/
│   ├── README.md
│   ├── wae_pure_euclidean_mse_full3seed.json   # Verified 10-task x 3-seed Pure Euclidean MSE results
│   ├── latentbench_robo_track1_pr4.json        # Official LatentBench-Robo Track 1 PR #4 results
│   ├── tworoom_sigreg_vs_wae.json              # Verified TwoRoom SIGReg vs. WAE results
│   └── expert_ratio_sweep.json                 # Verified expert-to-random 3-seed sweep
└── assets/
    ├── fig_overview.{png,pdf}
    ├── fig_latentbench_robo_track1.{png,pdf}
    └── fig_tworoom_geometry.{png,pdf}
```

---

## Citation

If you find this repository or technical report useful, please cite:

```bibtex
@misc{jin2026waerobot,
  title={WAE Technical Report: Action-Anchored JEPA World Models for Real-Time Embodied Control},
  author={Zihan Jin and Shawn Li and Dongze Ye and Yuehan Qin and Yue Zhao and Defu Cao},
  year={2026},
  howpublished={Technical Report},
  url={https://github.com/Zihan-Zoe/WAE-Robot}
}

@misc{jin2026vajp,
  title={{VAJP}: A Masked Video-Action {JEPA} for Millisecond Control and Physical Adaptation},
  author={Zihan Jin and Dongze Ye and Shawn Li and Yuehan Qin and Defu Cao and Yue Zhao},
  year={2026},
  eprint={2612.29977},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.29977}
}
```

## Acknowledgments

We thank Weiyang Jin and the [`LatentLab`](https://github.com/WayneJin0918/LatentLab) community for maintaining the open `LatentBench-Robo` benchmark and its `CollapseGuard` audit.

## License

Released under the [MIT License](LICENSE).
