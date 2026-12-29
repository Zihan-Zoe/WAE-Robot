# Verified Experiment Results

Every number in the WAE Technical Report (*Action-Anchored JEPA World Models for Real-Time Embodied Control*) can be reproduced directly from these JSON files by running:

```bash
python scripts/reproduce_tables.py
```

| File | Paper Table / Figure | Description |
| :--- | :--- | :--- |
| `wae_pure_euclidean_mse_full3seed.json` | Table 1 (`†`), Appendix Table A1 | Full 10-task × 3-seed `LatentBench-Robo` Track 1 results for the open-source Pure Euclidean MSE release (`78.1%` Flow-Steer, `77.8%` 1-Shot, `0.820` unnormalized Euclidean forward $R^2$, `0/30` collapsed, `100%` safety). |
| `latentbench_robo_track1_pr4.json` | Table 1 (`#1`, `#2`), Fig. 1(c), Fig. 3, Appendix Table A1 | Official `LatentBench-Robo` Track 1 leaderboard submission (PR #4, 10 tasks × 3 seeds: `79.5%` Flow-Steer, `79.4%` 1-Shot, `67.1%` OOD, `0/30` collapsed, `100%` safety). |
| `tworoom_sigreg_vs_wae.json` | Table 2, Fig. 1(a), Fig. 4 | Controlled `TwoRoom` ablation with vs. without `SIGReg` (Mask and Flow readouts, single-stage `8.2M` models, 300 episodes, seed 42). |
| `expert_ratio_sweep.json` | Table 3, Fig. 1(b) | Controlled expert-to-random data sweep (`100% → 0%` expert share, 3 seeds) comparing WAE against a single-frame action anchor (`1-Frame BPTT`). |
