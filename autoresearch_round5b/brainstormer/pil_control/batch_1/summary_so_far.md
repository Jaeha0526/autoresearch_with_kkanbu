# Summary So Far — Brainstormer, Stream `pil_control`, Batch 1

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5b/websearches/pil_control/batch_1/report.md` (3 iterations, 8 WebSearch calls).
- The entire weighted-composite headroom is at **dense-density OOD** (δ≥0.08): anchor per-density 0.08:83 → 0.12:70 → 0.16:62, a ~30pp drop from δ=0.04. In-distribution (0.01–0.04) is saturated (92–99). This is textbook BC covariate shift / error compounding on states denser than the δ=0.04 demos.
- **Top recommended lever (cheap, no re-collection, §5-clean): training-time LIDAR augmentation** — random beam/ray dropout (p≈0.1–0.3) + small Gaussian range jitter on the 64-beam slice of v5_clean. Directly desensitizes the policy to obstacle density; best risk/reward single lever (websearch §2).
- Second candidate: Conv1D LIDAR encoder around the immutable core (aux module, allowed). Higher implementation cost; B0 already carries a LIDAR-attention aux head, so this is a bigger architectural swap.
- Action-history k is flagged a **HAZARD not a free win** (copycat / causal-confusion lit: k=0→1 can HURT velocity-BC under distribution shift; matches B0's k=0 H1 finding). Keep k=0 to avoid an obs-dim confound against the k=0 anchor.
- Validation caveat: anchor is single-seed (zero-width CI); a real beat needs multi-seed mean±bootstrap CI clearing the ~1.4pp determinism floor.

## 2. Project conventions for this stream
Verbatim from program.md §12.4 (pil_control — PIL velocity action):
- "Action space: 3D velocity directly (Behavior Cloning on `(75D_obs, 3D_vel)` pairs)"
- "Network: `StudentPolicyNetwork` (75D → core MLP → 3D output) in `src/navigation/networks/student_policy_network.py`."
- "Demo dataset: `data/imitation/forest/v5_clean.hdf5`"
- "Default training hyperparameters: 600k steps, batch 1024, learning rate 1e-3, cosine schedule, 1000 warmup steps"
- "Action-history length: `action_history_len` (k ∈ {0,1,2,3}) tunable per §5 — default k=1 ... Datasets for any k ≤ 3 are sliced from the canonical k=3 / 75D bundle (no re-collection); `StudentPolicyNetwork`'s input layer auto-adapts."
- §5: "Observation space — add/remove features; change encodings ... Also: change normalization." Data-side perturbation of the LIDAR input is within the permitted observation/normalization scope.

## 3. Within-stream prior cards (R5)
- `experiment_cards/pil_control/batch_0/B0.json` — `pil_control-B0`, category BC velocity (V3/66D obs slice), status **complete**, reopen_candidate=false.
  - Recipe (the thing to mutate): algorithm=bc, pil_mode=true, env=Go1NavigationForestEnvV5, action_history_len=0 → obs_dim=66, core MLP [512,256,128] + LIDAR attention, lr 1e-3 cosine, warmup 1000, min_lr_ratio 0.01, batch 1024, seed 42, dataset `v5_clean.hdf5[:, :66]` (k=0 slice, already local), ~143k steps (best 133k), early stopping on.
  - Card `5_actual_result` reports composite 87.0 on its own eval; the consolidated anchor (`state/anchors/pil_control.json`, re-anchor seed 2024) is **composite_weighted 78.72**, single_seed, obs_dim=66 — this 78.72 is the bar (per task brief + websearch).
  - Anchor per-density: 0.01:99 | 0.02:98 | 0.04:92 | 0.08:83 | 0.12:70 | 0.16:62. Dominant failure mode = dense-density collapse.

## 4. Cross-stream R5 cards relevant to this stream
None. This is batch 1 launched in parallel with all other streams (ADR 0012); no sibling card's part-7 references pil_control yet.

## 5. Reopen candidates in this stream
None. The only prior card (B0) has reopen_candidate=false; batch 0 is the human-seeded anchor seed.

## 6. What is UNKNOWN
1. **Can a data-side robustness lever close the dense-density gap without architecture change?** B0's collapse (92→62 across δ=0.04→0.16) is covariate shift on denser-than-trained LIDAR states. The open question: does on-the-fly LIDAR beam-dropout + range jitter (a sensor-noise robustness regularizer, NOT a density curriculum) desensitize the BC policy enough to lift δ≥0.08 success while holding in-distribution?
2. **What dropout/jitter magnitude?** Too aggressive (p→0.3) may corrupt the in-distribution signal and drop 0.01–0.04; too weak (p<0.1) won't move dense densities. Needs a principled starting point (p≈0.15, σ≈2–3% range) defensible from the LIDAR-aug literature.
3. **Is the 78.72 anchor beatable beyond noise?** Anchor is single-seed; a credible beat requires the 1+2 seed protocol and a margin over the ~1.4pp determinism floor.
4. **Does k=0 vs k=1 matter here?** Websearch flags k as a hazard under distribution shift; keeping k=0 isolates the augmentation effect and avoids an obs-dim confound against the k=0 anchor. (Left fixed deliberately this batch.)
