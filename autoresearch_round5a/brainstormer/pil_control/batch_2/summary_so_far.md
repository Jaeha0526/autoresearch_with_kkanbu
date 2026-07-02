# Summary So Far — Brainstormer, Stream `pil_control`, Batch 2

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/pil_control/batch_2/report.md` (+ `iteration_1.md`, `iteration_2.md`).
- **BC has no intrinsic recovery mechanism — it must be SUPPLIED.** Multiple covariate-shift sources agree recovery competence does NOT emerge from a recovery-free demo set (the vy≡0 expert). So input-noise (DART, B1) was structurally the wrong lever for the δ0.16 tail; this is a DATA-COVERAGE ceiling, fixable inside fixed-dataset BC only by SYNTHESIZING the missing labels. [Stable-BC arXiv 2408.06246; Emergent Mind BC survey]
- **kkanbu's top DATA-side pick: CCIL** (Ke 2023, arXiv 2310.12972) — learn a locally-Lipschitz dynamics model from `v5_clean`, synthesize CORRECTIVE recovery labels in the neighborhood of demo states, NO interactive expert, NO new data. Supplies the contact-regime recovery the expert never showed while staying inside pil_control/BC + immutable core MLP (pure data augmentation).
- **Design tension kkanbu wants confronted**: CCIL's local-Lipschitz/continuity assumption vs LIDAR contact discontinuities — clearance can jump discontinuously at the contact band, exactly where smoothness could break. A faithful proposal must argue why/where the dynamics model stays valid in the contact regime, or restrict label synthesis to continuous regions.
- **OBJECTIVE-side fallback (in reserve): a TTC-gated closing-speed penalty.** Field form: TTC ≈ LIDAR-clearance / forward-speed with a SMOOTH SIGMOID GATE on min-TTC, ν=(1+exp{−a(TTC−b)})⁻¹ scaling the penalty — NOT a blunt speed penalty (round thesis predicts blunt fails; cf. d10-B2). Auxiliary objective term around the immutable core. [arXiv 2409.11962; MDPI 2025]
- **Dead end**: no prior art for a literal clearance-regression head on single-ring 64-beam LIDAR (flagged underexplored, not validated).

## 2. Project conventions for this stream (program.md §12.4 — verbatim anchors)
- "Action space: 3D velocity directly (Behavior Cloning on `(75D_obs, 3D_vel)` pairs)"
- "Network: `StudentPolicyNetwork` (75D → core MLP → 3D output) in `src/navigation/networks/student_policy_network.py`."
- "Default training hyperparameters: 600k steps, batch 1024, learning rate 1e-3, cosine schedule, 1000 warmup steps"
- "Action-history length: `action_history_len` (k ∈ {0,1,2,3}) tunable per §5 — default **k=1** (H1 ablation: best success+smoothness for BC control). Datasets for any k ≤ 3 are **sliced from the canonical k=3 / 75D bundle (no re-collection)**; `StudentPolicyNetwork`'s input layer auto-adapts."
- "Demo dataset: `data/imitation/forest/v5_clean.hdf5`"

## 3. Within-stream prior cards (R5)
- **pil_control-B0** (anchor, `state/anchors/pil_control.json`): composite **78.72** (single_seed=true, provisional=false, obs 66D k=0). Per-density: 0.01:99 / 0.02:98 / 0.04:92 / 0.08:83 / 0.12:70 / 0.16:62. Recipe (frozen baseline to mutate off): algorithm=bc, MLP [512,256,128], action_history_len=0 (66D), lr 1e-3 cosine, batch 1024, warmup 1000, min_lr_ratio 0.01, patience 20, early-stop on, restore=null, dataset=v5_clean[:, :66].
- **pil_control-B1** (`experiment_cards/pil_control/batch_1/B1.json`, status=complete): DART-style per-feature Gaussian input-noise (σ_rel=0.10) on fixed 66D dataset. **Result: 79.96 ± 2.47 (3-seed; CI [76.89, 81.83] OVERLAPS anchor 78.72) → INCONCLUSIVE.** Δ=+1.24 but CI includes no-effect. Lift carried by **δ0.12 (+4.3, seed-consistent) + mid-band (δ0.04 +3.7, δ0.08 +1.7); δ0.16 FLAT-TO-DOWN (60.7 vs 62, -1.3, seeds 51/64/67, 16pp spread)** — the heaviest cell did NOT move.
  - Mechanism (3-turn): DART σ (0.026/beam) << contact-band width (0.127), so noise only reshaped the data-dense mid-range (60% of demo states) — steeper mid-range braking Jacobian + ~0.15-0.20 m/s higher closing speed — but FLATTENED the sparse contact-regime Jacobian. Failures COLLISION-DOMINATED at all densities (timeouts <=8%); δ0.16 reactivity deficit (charges contact floor at ~0.8 vx, no braking). vy≡0 expert artifact fully intact — DART induced NO lateral evasion.
  - B1 part-7 OPENED: **demonstrator ceiling** — expert never strafes (vy≡0), no evasion behavior in the data for any augmentation to amplify at the extreme tail. Open question: is δ0.16 an **imitation-DATA ceiling** (expert can't show what it doesn't do) or a **METHOD ceiling** (BC can't extrapolate evasion the demos lack)? Next axes named by kkanbu: (a) σ matched to contact-band ~0.127 (isolates "was it just the wrong σ"); (b) if that fails, leave fixed-BC-dataset entirely — DAgger-family correction signal OR objective term penalizing carried closing-speed at short range.

## 4. Cross-stream R5 cards relevant to this stream
- Round thesis context (from team-lead): the δ0.16 tail likely needs clearance-awareness teaching + forward/closing-speed control; a BLUNT speed penalty failed (per d10-B2) → needs TTC/clearance-GATING + decel-cap + fall-rate guard. Surfaced as design context, not a per-card directive. No other stream's part-7 directly attacks a pil_control-binding constraint at design-read time.

## 5. Reopen candidates in this stream
None. B1 `reopen_candidate: false`. No prior pil_control batch left a skipped/reopen-flagged card.

## 6. What is UNKNOWN (the questions B2's proposal should resolve)
B1 produced a clean negative with a precise diagnosis. The open fork the round thesis cares about:
1. **σ-band vs ceiling**: Is δ0.16 fixable from inside fixed-dataset BC at all? B1 said input-noise at σ=0.026 was the wrong band. The minimal next test is **contact-band-matched σ (~0.127)** or **proximity-weighted noise on near-field beams** — does the δ0.16 tail move while δ0.12 holds? If yes -> it was the wrong σ (DATA-coverage, not ceiling). If no -> strong evidence for the demonstrator/method ceiling.
2. **Synthesize-the-missing-label route (CCIL)**: Can a locally-Lipschitz dynamics model manufacture the contact-regime recovery labels the vy≡0 expert never produced — staying inside BC + immutable core? The tension: does the continuity assumption survive LIDAR contact discontinuities?
3. **Objective-side route (TTC-gated closing-speed penalty)**: Can an auxiliary smooth-sigmoid TTC gate on min-clearance/forward-speed teach short-range deceleration without a blunt penalty's failure mode?
4. **Single-axis attribution**: B1 spent the input-noise lever. B2 must change ONE thing so any δ0.16 lift stays attributable — EITHER the data-side label/noise OR the objective term, not both.

kkanbu is the sole decider of which axis + value(s) B2 takes. This summary packs all three live levers it named, plus the immutables it must design within.
