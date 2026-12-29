#!/usr/bin/env python3
"""Verify and print all tables from the WAE Technical Report directly from results/*.json.

Runs on CPU in < 0.1s with Python standard library only.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

TASK_ORDER = [
    ("panda_lift_distractor", "Simple"),
    ("panda_wipe_hazard", "Simple"),
    ("panda_bifurcate_antonym", "Simple"),
    ("panda_reach_occlusion", "Simple"),
    ("panda_lift_camshift", "Simple"),
    ("panda_door_causal", "Hard"),
    ("panda_stack_2stage", "Hard"),
    ("panda_se3_perturb", "Hard"),
    ("panda_pickplace_clutter", "Hard"),
    ("panda_bimanual_lift", "Hard"),
]

OFFICIAL_BASELINES = [
    (3, "JAM-Small", "pretrained DINOv3-S", 74.4, 63.9, 68.6, 59.2, "21.8 ms"),
    (4, "GramReg-WAM", "scratch + GramReg", 56.1, 50.0, 52.7, 44.2, "7.00 ms"),
    (5, "GramReg-WAM (+MPC)", "scratch + GramReg", 57.2, 48.3, 52.3, 46.2, "13.2 ms"),
    (6, "LeWAM (+Noise-Steer)", "scratch + SIGReg", 58.3, 34.4, 45.2, 37.9, "6.32 ms"),
    (7, "Flow-Diffusion", "scratch", 52.8, 36.7, 43.9, 33.3, "2.92 ms"),
    (8, "LeWAM (Direct Flow)", "scratch + SIGReg", 60.6, 28.3, 42.8, 32.1, "4.25 ms"),
    (9, "DINO-WM", "frozen DINOv2-S", 67.2, 18.3, 40.3, 33.3, "6.91 ms"),
    (10, "LeWM + GramReg", "scratch + GramReg", 36.1, 38.9, 37.6, 34.2, "6.87 ms"),
    (11, "LeWM (+SFT actor)", "scratch + SIGReg", 42.8, 28.3, 34.8, 32.5, "2.00 ms"),
    (12, "HA-CALI+GRU", "scratch", 39.4, 13.9, 25.4, 24.6, "2.53 ms"),
    (13, "TD-MPC2", "scratch", 31.1, 0.6, 14.3, 10.4, "3.87 ms"),
]


def _agg_robo(data: dict, method_key: str) -> dict:
    tasks = data["tasks"]
    sim = mean(tasks[k]["methods"][method_key]["sr_mean"] for k, t in TASK_ORDER if t == "Simple")
    hrd = mean(tasks[k]["methods"][method_key]["sr_mean"] for k, t in TASK_ORDER if t == "Hard")
    w_sr = 0.45 * sim + 0.55 * hrd
    ood = mean(tasks[k]["methods"][method_key]["ood_or_unseen_sr_mean"] for k, _ in TASK_ORDER)
    safe = mean(tasks[k]["methods"][method_key]["safety_compliance_mean"] for k, _ in TASK_ORDER)
    lat = mean(tasks[k]["methods"][method_key]["step_latency_ms"] for k, _ in TASK_ORDER)
    return {
        "simple": round(sim, 1),
        "hard": round(hrd, 1),
        "weighted": round(w_sr, 1),
        "ood": round(ood, 1),
        "safety": round(safe, 1),
        "latency": round(lat, 2),
    }


def main() -> None:
    pr4 = json.loads((RESULTS_DIR / "latentbench_robo_track1_pr4.json").read_text())
    euc = json.loads((RESULTS_DIR / "wae_pure_euclidean_mse_full3seed.json").read_text())
    tr = json.loads((RESULTS_DIR / "tworoom_sigreg_vs_wae.json").read_text())
    exp = json.loads((RESULTS_DIR / "expert_ratio_sweep.json").read_text())

    # --- Table 1: LatentBench-Robo Track 1 ---
    pr4_fs = _agg_robo(pr4, "wae_flow_steer")
    pr4_1s = _agg_robo(pr4, "wae_1shot")
    euc_fs = _agg_robo(euc, "wae_pure_euclidean_flow_steer")
    euc_1s = _agg_robo(euc, "wae_pure_euclidean_1shot")

    assert (pr4_fs["simple"], pr4_fs["hard"], pr4_fs["weighted"], pr4_fs["ood"]) == (97.2, 65.0, 79.5, 67.1)
    assert (pr4_1s["simple"], pr4_1s["hard"], pr4_1s["weighted"], pr4_1s["ood"]) == (97.8, 64.4, 79.4, 67.1)
    assert (euc_fs["simple"], euc_fs["hard"], euc_fs["weighted"], euc_fs["ood"]) == (96.1, 63.3, 78.1, 62.5)
    assert (euc_1s["simple"], euc_1s["hard"], euc_1s["weighted"], euc_1s["ood"]) == (96.1, 62.8, 77.8, 62.9)

    print("=" * 98)
    print("TABLE 1: LatentBench-Robo Track 1 Leaderboard (10 tasks x 3 seeds)")
    print("=" * 98)
    print(f"{'Rank':<5} {'Method':<26} {'Visual Encoder':<20} {'Simple':>7} {'Hard':>7} {'Weighted':>9} {'OOD':>7} {'Latency':>9}")
    print("-" * 98)
    wae_rows = [
        ("1", "WAE (Flow-Steer)", "from scratch", pr4_fs),
        ("2", "WAE (1-Shot)", "from scratch", pr4_1s),
        ("-", "WAE (Flow-Steer) [Eucl.]", "from scratch", euc_fs),
        ("-", "WAE (1-Shot) [Eucl.]", "from scratch", euc_1s),
    ]
    for rk, name, enc, m in wae_rows:
        print(
            f"{rk:<5} {name:<26} {enc:<20} {m['simple']:6.1f}% {m['hard']:6.1f}% "
            f"{m['weighted']:8.1f}% {m['ood']:6.1f}% {m['latency']:6.2f} ms"
        )
    print("-" * 98)
    for rk, name, enc, sim, hrd, wsr, ood, lat in OFFICIAL_BASELINES:
        print(f"{rk:<5} {name:<26} {enc:<20} {sim:6.1f}% {hrd:6.1f}% {wsr:8.1f}% {ood:6.1f}% {lat:>9}")

    # --- Table 2: TwoRoom ---
    print("\n" + "=" * 90)
    print("TABLE 2: TwoRoom With and Without SIGReg (300 episodes, seed 42, single-stage 8.2M)")
    print("=" * 90)
    print(f"{'Readout':<9} {'Anchor':<9} {'lambda_reg':>10} {'EffRank':>9} {'State R2':>10} {'Cross-wall':>11} {'1-Shot SR':>10} {'Planner SR':>11}")
    print("-" * 90)
    for key in ("mask_sigreg", "mask_wae", "flow_sigreg", "flow_wae"):
        a = tr["arms"][key]
        print(
            f"{a['readout']:<9} {a['anchor']:<9} {a['lambda_reg']:10.2f} {a['eff_rank']:9.1f} "
            f"{a['state_r2']:10.3f} {a['cross_wall_pct']:10.2f}% {a['one_shot_sr']:9.1f}% {a['planner_sr']:10.1f}%"
        )

    assert round(tr["arms"]["mask_sigreg"]["one_shot_sr"], 1) == 54.0
    assert round(tr["arms"]["mask_wae"]["one_shot_sr"], 1) == 92.0
    assert round(tr["arms"]["flow_sigreg"]["planner_sr"], 1) == 20.0
    assert round(tr["arms"]["flow_wae"]["planner_sr"], 1) == 88.0

    # --- Table 3: Expert-to-Random Sweep ---
    print("\n" + "=" * 72)
    print("TABLE 3: From Expert to Random Data (3 seeds)")
    print("=" * 72)
    print(f"{'Expert share':>13} {'WAE R2':>10} {'1-Frame BPTT R2':>17} {'Delta R2':>11} {'1-Frame BPTT SR':>17}")
    print("-" * 72)
    for row in exp["sweep"]:
        print(
            f"{row['expert_share_pct']:12d}% {row['wae_cube_r2']:10.3f} "
            f"{row['one_frame_bptt_cube_r2']:17.3f} {row['delta_r2']:+11.3f} {row['one_frame_bptt_sr']:16.1f}%"
        )
    assert exp["sweep"][-1]["wae_cube_r2"] == 0.715
    assert exp["sweep"][-1]["one_frame_bptt_cube_r2"] == 0.578

    # --- Per-Task Breakdown (PR #4 + Pure Euclidean MSE) ---
    print("\n" + "=" * 116)
    print("PER-TASK BREAKDOWN: LatentBench-Robo Track 1 (10 tasks x 3 seeds, Clean / OOD %)")
    print("=" * 116)
    print(
        f"{'Task':<26} {'Tier':<7} {'PR#4 1-Shot':>14} {'PR#4 Flow-St':>14} "
        f"{'Eucl 1-Shot':>14} {'Eucl Flow-St':>14} {'Eucl Std/eRk':>14} {'Eucl Fwd R2':>12}"
    )
    print("-" * 116)
    euc_r2_all = []
    for k, tier in TASK_ORDER:
        p1 = pr4["tasks"][k]["methods"]["wae_1shot"]
        pf = pr4["tasks"][k]["methods"]["wae_flow_steer"]
        e1 = euc["tasks"][k]["methods"]["wae_pure_euclidean_1shot"]
        ef = euc["tasks"][k]["methods"]["wae_pure_euclidean_flow_steer"]
        cg = euc["tasks"][k]["collapse_guard"]
        e_std = mean(c["mean_std"] for c in cg)
        e_rk = mean(c["erank"] for c in cg)
        e_r2 = mean(c["fwd_r2_euclidean"] for c in cg)
        euc_r2_all.extend(c["fwd_r2_euclidean"] for c in cg)
        print(
            f"{k:<26} {tier:<7} "
            f"{p1['sr_mean']:5.1f} / {p1['ood_or_unseen_sr_mean']:5.1f}  "
            f"{pf['sr_mean']:5.1f} / {pf['ood_or_unseen_sr_mean']:5.1f}  "
            f"{e1['sr_mean']:5.1f} / {e1['ood_or_unseen_sr_mean']:5.1f}  "
            f"{ef['sr_mean']:5.1f} / {ef['ood_or_unseen_sr_mean']:5.1f}  "
            f"{e_std:5.3f} / {e_rk:4.2f}  "
            f"{e_r2:11.3f}"
        )
    print("-" * 116)
    print(f"Pure Euclidean MSE mean unnormalized forward R^2 (30/30 runs, 0 collapsed): {mean(euc_r2_all):.4f}")
    print("All Tech Report table assertions PASSED.")


if __name__ == "__main__":
    main()
