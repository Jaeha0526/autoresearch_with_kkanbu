# Summary So Far — Brainstormer, Stream `d10`, Batch 1

Stream class: **tuning within constraint** (§5 "Tuning defined by negation"). Batch-1
tunes a **fixed baseline paradigm assigned upfront** (per §12.7 / §4.5). The websearcher
(profile `scientist`, learn=False) already assigned the target = **pure_rl (PPO)** and
identified the mechanism. `anchor_reference` for this slot = the pure_rl batch-0 card
(`pure_rl-B0`); the numeric bar = `state/anchors/pure_rl.json`, composite_weighted **83.0**
(single-seed, non-provisional, 6 densities present — a usable numeric anchor per §4.5).

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/d10/batch_1/report.md` (2 kkanbu turns, 3 WebSearch calls; WebFetch unavailable).
- **Target fixed = pure_rl (PPO)**, chosen over offline_rl/IQL because PPO holds the strongest OOD shoulder (0.08/0.12/0.16 = 87/69/73 vs IQL 67/45/35), so the generalization signal is cleaner; PPO's exploration/entropy/trust-region knobs are exactly the optimization-schedule levers the d10 constraint leaves open. Mechanism of interest: the **δ=0.12→0.16 high-density cliff** (anchor per-density 69→73, the OOD shoulder).
- **Primary single-knob lever = PPO entropy-coefficient magnitude / annealing schedule** (higher base entropy, or hold-high-then-anneal). Field evidence (Rogue-Gym arxiv 1904.08129) directly links *higher training-time entropy* to better OOD generalization; annealing trades late-training variance. Cleanest, cheapest, most-attributable single-axis A/B. [websearch iteration_1, Term 1]
- **Conditioning partner = trust-region clip schedule** (TRGPPO adaptive clip / PPO-BR entropy-gated clip). kkanbu flags it may be the *same lever* as entropy seen from the trust-region side — if both are touched, design to separate them, do not confound. [websearch iteration_1, Term 3]
- **Fallback only = pink/colored exploration noise (β≈0.5).** kkanbu explicitly wary it lifts OOD by "buying state-space coverage" rather than inducing an invariant; lower priority. [websearch iteration_1, Term 2]
- Optional un-run follow-up terms kkanbu offered: (1) entropy-anneal settings for legged/quadruped nav specifically; (2) entropy↔OOD on the obstacle-density axis specifically; (3) entropy×clip interaction ablation.

## 2. Project conventions for this stream (verbatim)
From program.md §5 "Tuning (streams 10-11) defined by negation":
> "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair."
> "Batch-1 of each tuning stream grinds a fixed baseline paradigm assigned upfront; later batches re-target the current champion (§4.5, §12.7)."

From program.md §12.7:
> "Batch-1 tunes a fixed baseline paradigm assigned upfront by the brainstormer (a runnable default config in `src/navigation`, e.g. `pure_rl/training_config.py` ...) — so d10/d11 run in parallel from t=0 without waiting for any experiment (ADR 0012)."
> "Eval pipeline immutability applies here too (§5) — d10-d11 has no carveout to 'fix' eval bugs locally."

From program.md §5 immutables (the curriculum line that governs schedules):
> "Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are permitted — these are not curriculum."

From §4.5 anchor-reference policy table (d10/d11 row):
> "card_id — batch-1: the assigned paradigm's batch-0 card where present, else its batch-1 card; later: the current champion card | batch-1: that paradigm's anchor; later: champion card's composite (mean ± CI)."

## 3. Within-stream prior cards (R5)
**None.** d10 has no batch-0 card (tuning streams are not human-seeded). This is the
stream's first slot. d10 has no anchor JSON of its own (derived stream, §4.5); its bar is
the referenced paradigm anchor `state/anchors/pure_rl.json` (composite **83.0**,
single_seed=True, provisional=False, obs_dim=75). Target recipe to mutate = `pure_rl-B0`'s
`recipe` block: `entropy_cost=0.000172, learning_rate=0.000846, discounting=0.9908,
gae_lambda=0.9359, batch_size=10240, unroll_length=20, num_timesteps=5e8`, restored from
`...014959/checkpoints/000402739200`, optuna `best_params.json` (file
`experiment_cards/pure_rl/batch_0/B0.json`). Per the anchor-provenance rule (§4.5 + memory
`r5_pure_rl_anchor_provenance`), the A/B must mutate this **actual** recipe, not the
pristine `training_config.py` defaults.

## 4. Cross-stream R5 cards relevant to this stream
Only the five batch-0 anchor cards exist; none has a populated part 7 (`7_gap_and_future`
is null on all). The only directly-relevant card is the **target**, `pure_rl-B0`
(`experiment_cards/pure_rl/batch_0/B0.json`), surfaced in §3. No other stream's part 7
references d10.

## 5. Reopen candidates in this stream
**None** (first batch of the stream).

## 6. What is UNKNOWN (the questions kkanbu's proposal should resolve)
- **Direction & magnitude of the entropy move.** B0's `entropy_cost=0.000172` is very low.
  Should the A/B (a) raise the constant entropy coefficient, (b) hold-high-then-anneal on a
  schedule, or (c) anneal from B0's value downward? Which single concrete value / schedule
  shape, and why that one for the δ=0.12→0.16 cliff specifically?
- **Single clean A/B vs confounded multi-knob.** The constraint wants one attributable
  change. Does kkanbu want entropy *alone* (cleanest), or does it want the trust-region
  clip schedule co-varied — and if so, how to keep them separable rather than confounded?
- **Restore-continuation vs fresh.** B0 was a restore-continuation from `...014959`. Does
  the entropy intervention apply to the continuation phase from the same restore checkpoint
  (most attributable), or from scratch? (Restoring changes attributability of the result.)
- **Falsification bar.** What Δ on which density band (the 0.12/0.16 shoulder vs the whole
  composite) would, if NOT achieved, falsify the "higher entropy → better OOD" hypothesis
  for this PPO recipe?
- **Whether the change stays inside §5.** An entropy *schedule* is a permitted optimization
  schedule, NOT curriculum — but kkanbu must confirm the proposal touches only
  optimization-side knobs and leaves the training distribution (δ=0.04, room, obstacles,
  reward weights, goal dist) fixed across steps.
