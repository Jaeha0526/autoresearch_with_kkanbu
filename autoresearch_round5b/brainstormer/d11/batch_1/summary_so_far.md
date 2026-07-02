# Summary So Far — Brainstormer, Stream `d11`, Batch 1

Stream class: tuning-within-constraint (§5 "Tuning defined by negation"). No batch-0 card
for d11 itself. Batch-1 must assign a fixed baseline paradigm upfront and grind one
tuning-legal hyperparameter on it.

## 1. This stream-batch's websearch findings
Source: `websearches/d11/batch_1/report.md` (+ iteration_1/2/3.md).
- **Distinct-angle split vs d10**: orchestrator default is d10 grinds an RL paradigm's
  optimization schedule; d11 grinds a **data-driven (BC) paradigm** via the
  **regularization / normalization / data-representation** knob family. The websearch
  committed d11 to `pil_control` (velocity BC) and the covariate-shift / OOD framing.
- **The failure to attack is the OOD generalization gap, not in-distribution fit**:
  `pil_control` hits ~92% at δ=0.04 but degrades to ~62% by δ=0.16 (~-30 pp); the
  composite up-weights OOD densities (δ>0.04), so the win is *flatter* high-density
  success, i.e. closing the BC covariate-shift gap (websearch "For the brainstormer").
- **Tuning-legal knob menu (all §5-clean)**: weight decay; observation normalization
  (RSNorm / running-stats — §5 explicitly permits normalization changes); EMA-of-weights
  or SWA (flat-minima / domain-generalization recipes); smaller / LR-scaled batch
  (1024 default risks sharp minima); **training-time Gaussian obs/LIDAR-noise injection
  on the EXISTING demos** (the DART-legal residue — no re-collection).
  [cites in report: openreview lHcvjsQFQq; arxiv 2411.18704 (EMA); arxiv 2410.09754 (RSNorm/SimBa);
  arxiv 1609.04836 (large-batch sharp minima); MLR v78 laskey17a (DART); arxiv 2102.08604 (SWAD)]
- **Scope guardrails (tempting-but-illegal)**: EXCLUDE Stable-BC / Lipschitz / Jacobian
  penalties (= new losses), SimBa residual+post-LN blocks (= architecture), and any
  training-density/position randomization (= curriculum). Only obs-noise / weight-decay /
  EMA / normalization survive the §5 filter.
- **Signal-floor caveat**: anchors are single-seed (degenerate CI) and the eval
  determinism floor is ±0.3 pp; sub-2 pp is not real signal (§2). Bias toward a
  *single well-separated knob* so the effect can clear seed/GPU noise rather than a
  many-knob joint sweep that confounds attribution.

## 2. Project conventions for this stream (verbatim)
From program.md §5 "Tuning (streams 10-11) defined by negation":
> "No new losses, no new paradigms, no architectural changes. Network core
> immutable. Any other hyperparameter is fair."
> "Batch-1 of each tuning stream grinds a fixed baseline paradigm assigned
> upfront; later batches re-target the current champion (§4.5, §12.7)."

From §12.7:
> "**Batch-1** tunes a **fixed baseline paradigm assigned upfront** by the
> brainstormer (a runnable default config in `src/navigation` ...) — so d10/d11 run in
> parallel from t=0 without waiting for any experiment (ADR 0012)."
> "Eval pipeline immutability applies here too (§5) — d10-d11 has no carveout to 'fix'
> eval bugs locally."

From §5 (what CAN change): "**Data** — regenerate for new observation or expert variants
when an experiment explicitly requires it. Do not regenerate gratuitously." and
"... change encodings; ... Also: change normalization." and "**Hyperparameters** —
learning rate, batch size, schedule, warmup."

From §12.4 pil_control: Network `StudentPolicyNetwork` (75D → core MLP [512,256,128] → 3D);
default 600k steps, batch 1024, lr 1e-3 cosine, 1000 warmup; demo dataset
`data/imitation/forest/v5_clean.hdf5`; `action_history_len` k tunable, default k=1.

## 3. Within-stream prior cards (R5)
None — d11 has no batch-0 and no prior batches. No `state/anchors/d11.json` (derived
stream, no own anchor JSON per §11/ADR 0009). Anchor_reference will point at the
assigned paradigm's batch-0 card.

## 4. Cross-stream R5 cards relevant to this stream
Assigned-baseline source — `experiment_cards/pil_control/batch_0/B0.json` (`pil_control-B0`):
BC velocity, `pil_mode=True`, core MLP [512,256,128] + LIDAR attention, **k=0 → 66D obs**,
lr 1e-3 cosine, batch 1024, seed 42, early-stopped ~143k (best 133k), dataset
`data/imitation/forest/v3_clean.hdf5` (== `v5_clean.hdf5[:, :66]`). Anchor (re-anchored
2026-06-27, weighted-only composite): **78.72** weighted (single-seed, non-provisional);
per-density 0.01:99 | 0.02:98 | 0.04:92 | 0.08:83 | 0.12:70 | 0.16:62. The card's stale
"87.0" is the pre-reweight number; the live `state/anchors/pil_control.json` 78.72 is the bar.
NOTE from the card: anchor is k=0, so **run batch-1 at k=0 too** to avoid an obs-dim
confound on every comparison.

Anchor inventory (all non-provisional): pure_rl 83.00 | privileged_rl 85.83 |
offline_rl 62.98 (3-seed) | pil_control 78.72 | pil_trajectory 63.39.

## 5. Reopen candidates in this stream
None (no prior d11 batches).

## 6. What is UNKNOWN
- Does the pil_control BC student overfit the δ=0.04 demo state-distribution such that a
  **single input-side smoothing knob** (training-time Gaussian LIDAR-noise injection)
  flattens the OOD curve (δ=0.08-0.16), or is the high-density collapse a *capacity /
  label* problem the demos themselves can't fix (noise then only hurts in-distribution
  fit)? This is the core attribution question.
- Which single knob in the legal menu has the largest expected, attributable OOD effect
  for THIS BC recipe — obs-noise (covariate-shift-targeted), weight decay (generic
  smoothing, often <2 pp), EMA (flat-minima, often 1-2 pp), or normalization change
  (large only if the current scheme is poor)? Websearch ranks obs-noise as the most
  directly covariate-shift-motivated residue.
- What noise magnitude smooths without destroying in-distribution fit (the websearch's
  anti-synergy / over-regularization warning)? Single-arm σ choice must be defensible.
- Confirmed feasibility: `bc_trainer.py` has `_get_batch`/`_train_step`/`_compute_loss`;
  an `obs_noise_std` config flag injecting per-minibatch Gaussian noise on the LIDAR
  dims is a contained ~10-line change, loss_fn and network untouched (no new loss/arch).
