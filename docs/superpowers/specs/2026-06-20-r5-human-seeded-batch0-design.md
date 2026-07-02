# Round 5 Human-Seeded Batch 0 — Design

- **Date:** 2026-06-20
- **Status:** Draft for review
- **Author:** Eloise (with Claude)
- **Scope:** `autoresearch_round5/` (program.md, subagents, state, experiment_cards) + a seeding tool

## 1. Problem

Autoresearch Round 5 currently declares it has **no batch 0** and **no inherited
anchors** — each paradigm stream's *batch-1* is supposed to establish its own
anchor by running default config (`program.md §3, §4.5, §24, §772`). This is a
departure from R2/R3/R4, all of which had a batch 0:

- R2: `experiment_cards/batch0/` — 16 iteration-0 baseline cards.
- R3: `experiment_cards/batch0/` — 11 seed cards inherited from R2.
- R4: `experiment_cards/{stream}/batch0/` — **human-seeded**; the user hand-picks
  the batch-0 experiment per stream; the normal pipeline runs from batch 1.

We already have strong, manually-tuned policies per paradigm and want the R5 loop
to **start from them as the baseline-to-beat** rather than re-deriving a baseline
in batch-1. This is the R4 pattern applied to R5.

**Key enabling fact:** R5's subagents were *already built* to support a
human-seeded batch 0 — they just contradict `program.md`:
- `subagents/brainstormer.md:39` — "Exception — batch 0 (human-seeded): the
  websearcher is skipped … the user provides the slot proposal directly."
- `subagents/experiment-starter.md:39` — "the user may write
  `brainstormer/{stream}/batch_0/report.md` manually … proceed."
- `subagents/brainstormer.md:67` — globs prior cards as
  `experiment_cards/{stream}/batch{0..N-1}/B*.json`.

So most of this work is **making the spec consistent with the machinery**, plus
one real behavioral change to how anchors are written.

## 2. Goals / Non-goals

**Goals**
- Add an optional, human-seeded **batch 0** to the 5 paradigm streams
  (`pure_rl`, `privileged_rl`, `offline_rl`, `pil_control`, `pil_trajectory`).
- Each batch-0 policy becomes its stream's **anchor** (the metrics the loop tries
  to beat), recorded as `state/anchors/{stream}.json`.
- Do all **no-GPU** work now; make the **GPU/VPN** re-evals turnkey for later.
- Keep `program.md` internally consistent and consistent with the subagents.

**Non-goals**
- No change to batches 1–4 of the loop, the scoring system (§2), or the
  multi-seed protocol (§4.4).
- No batch 0 for derived streams `d06–d11` (they reference paradigm anchors).
- Not retraining policies now (offline_rl checkpoint materialization is optional
  and deferred).

## 3. Background — how the loop consumes an anchor

Per `subagents/experiment-initial-analyzer.md §3b` + `docs/adr/0009`:
- The loop reads `state/anchors/{stream}.json` (composite mean ± CI, per-density
  rates) as a **score to beat**; the brainstormer then **mutates the config**.
- The loop **never loads the prior checkpoint**. A checkpoint on disk is useful
  for reproducibility/video but is **not required** for the loop to function.
- The brainstormer auto-discovers anchors by globbing `state/anchors/*.json`
  (ADR 0012: anchors are a scoring input, not a scheduling gate).

Consequence: a batch-0 anchor is fully functional as **metrics + recipe config**,
even when the checkpoint is on the cluster or not yet retrained.

## 4. Design

### 4.1 Batch-0 semantics
- Batch 0 is a **pre-seed**, not a loop iteration. The loop still runs batches
  1–4. Total loop experiments unchanged (44); batch 0 adds 5 paradigm-stream
  baseline cards.
- Batch 0 is **optional per stream**. A stream with a human-seeded batch 0 uses
  it as the anchor; a stream without one falls back to batch-1 establishing the
  anchor (current behavior) — though here all 5 paradigm streams get one.

### 4.2 Anchor mechanism (decision: hand-authored JSON + no-overwrite guard)
- The 5 batch-0 anchors are written directly to `state/anchors/{stream}.json` by
  the seeding tool (§4.6), using the existing R5 anchor schema (extended in §5).
- `experiment-initial-analyzer.md §3b` is changed from "write anchor at
  `batch==1`" to **"write anchor at batch-1 only if `state/anchors/{stream}.json`
  does not already exist."** This prevents a default-config batch-1 from
  clobbering the human-seeded batch-0 anchor.
- Rejected alternative: R4-style implicit anchor (metrics live only in card part
  5, no JSON). R5's brainstormer reads the JSON, so this would need more
  rewiring.

### 4.3 Per-stream sources

| Stream | Source (on disk) | Obs | Seeds | Density coverage | Checkpoint |
|---|---|---|---|---|---|
| `offline_rl` | `offline_rl_mixed_quality/results/k0_f21_s{1,42,7}/d_*/evaluation_results.json` | V5 75D, k=0/192, A\*-path_following + attention, stability fix | 3 | **6/6** | not on disk (retrain optional/deferred) |
| `pure_rl` | `generalizability/pure_rl_20260409_164236/density/intensity_0_*/metrics.json` (96% @0.04) | V5 75D, k=3 | 1 | **5/6** (missing 0.12) | local ✅ `data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_075218/training/checkpoints/000298188800` |
| `privileged_rl` | `generalizability/privileged_rl_20260409_164235/density/intensity_0_*/metrics.json` (99% @0.04) | V5 75D, k=3 | 1 | **5/6** (missing 0.12) | local ✅ `data/navigation/privileged_rl/75D/Go1NavigationForestEnvV5_20260409_072959/training/checkpoints/000506880000` |

> **Note (provenance correction).** The `V5_vs_V3_Performance_Analysis.md`
> headline numbers (pure_rl 71–77%, privileged_rl 74%) were measured on the
> `room_size/room_30x30/` eval, which uses `circle_radius=1.0` (3.3× bigger
> obstacles) — a harder generalization variant, **not** the standard R5
> condition. The **only** differing eval field is `circle_radius`
> (verified by full config diff; checkpoint/room/intensity/episodes/seed all
> identical). The standard R5 condition is **`circle_radius=0.3`** (CLAUDE.md;
> offline_rl & v3_vs_v5 evals all use 0.3). At 0.3 the density-sweep `@0.04`
> metrics — matching the §2 composite — are **96%** (pure_rl) and **99%**
> (privileged_rl), distributed across the full 1–32 m goal range (96/100, 99/100).
>
> **Therefore: build the pure_rl / privileged_rl anchors strictly from the
> `density/` subdir (`circle_radius=0.3`); never the `room_size/` (1.0) variant.**
> Anchor checkpoints are sourced authoritatively from each run's
> `metrics.json:eval_config.navigation_checkpoint`. pure_rl best is the
> continuation `075218/000298188800` (96%), not its predecessor
> `014959/000402739200` (93%).
>
> **Caveat (carried into the VPN-queued work):** these are single 100-episode,
> single-seed (2024) evals at radius 0.3 — correct and condition-matched, but the
> confirmatory 3-seed / larger-N re-eval (which also fills the missing 0.12
> density) is what locks the anchor CI.
| `pil_control` | `autoresearch_round5/v3_vs_v5/eval_out/control_v3/density/intensity_0_04/metrics.json` | **V3 66D, no action history** | 1 | **1/6** (@0.04 only) | cluster only: `<cluster>/.../v3_vs_v5/control_v3/bc_training_20260605_124617/checkpoints/best` |
| `pil_trajectory` | `autoresearch_round5/v3_vs_v5/eval_out/trajectory_v3/density/intensity_0_04/metrics.json` | **V3 66D, no action history** | 1 | **1/6** (@0.04 only) | cluster only: `<cluster>/.../v3_vs_v5/trajectory_v3/bc_trajectory_training_20260606_154503/checkpoints/best` |

All paths are relative to repo root unless noted.

### 4.4 Composite / CI handling
- **offline_rl (3-seed, 6/6):** real composite via the §2 stratified percentile
  bootstrap over the 3 per-seed composites → `composite_mean` +
  `composite_ci_lower/upper`. Expected ≈ 72.4 ± 0.9, @0.04 ≈ 94.3%.
- **Single-seed anchors (pure_rl, privileged_rl, pil_*):** set
  `per_seed_composite=[x]`, `seeds_used=[<seed>]`,
  `composite_ci_lower=composite_ci_upper=composite_mean`, and add
  `"single_seed": true`. (Matches the R4 precedent — `offline_rl-B0-E1` was
  explicitly single-seed.)
- **Incomplete density coverage:** add `"provisional": true` and
  `"densities_present": [...]` whenever fewer than 6 densities are available.
  - pure_rl / privileged_rl: provisional **5-density** composite now (denominator
    = 5 present densities), flagged; upgraded to 6/6 after the 0.12 re-eval.
  - pil_control / pil_trajectory: provisional **@0.04-only** anchor now
    (`composite_mean` = the single @0.04 success, clearly flagged as not a real
    composite); upgraded to a true 6-density composite after the cluster re-eval.

### 4.5 Artifacts to create (no GPU)
Per paradigm stream:
1. `experiment_cards/{stream}/batch_0/B0.json` — id `{stream}-B0`, R5 7-part schema.
   Parts 1–4 from the human brainstormer report; **part 5 populated** from the
   source metrics (batch-0 cards are already-complete, unlike normal starter
   cards which leave 5–7 null). Parts 6–7 may be null. Records `source_path`,
   checkpoint path (cluster or local), `single_seed`/`provisional` notes, and the
   obs dim.
2. `brainstormer/{stream}/batch_0/report.md` — human-seeded, standard slot format
   (so `experiment-starter`'s batch-0 exception is satisfied if ever re-run).
3. `state/anchors/{stream}.json` — the anchor (schema §5).

Shared:
4. `autoresearch_round5/tools/seed_batch0.py` — reads the source `metrics.json` /
   `evaluation_results.json` files, computes composite (+ bootstrap CI for
   offline_rl), and emits the 5 anchor JSONs and the part-5 blocks for the cards.
   Re-runnable: when the 0.12 / 6-density re-evals land, re-running upgrades the
   provisional anchors in place.

### 4.6 `program.md` edits (make spec consistent + allow batch 0)
- **§3 (L58–76)** — add: batch 0 may be a human-seeded per-paradigm baseline;
  clarify what is/isn't inherited still holds.
- **L24** — qualify "establishes its own anchors in batch-1" → "via a
  human-seeded batch 0 where present, else batch-1".
- **§4.5 (L180–212)** — change "starts with **no inherited anchors**" to describe
  the optional human-seeded batch-0 anchor and the no-overwrite batch-1 fallback;
  update the d10/d11 tuning row so batch-1 references the paradigm's **batch-0**
  card/anchor where present.
- **§10 (L500–535)** — document `experiment_cards/{stream}/batch_0/` and that
  paradigm batch-0 anchors may be present from t=0. Switch the `experiment_cards`
  path text to the standardized `batch_{N}` form (see §8.2).
- **L772** — qualify "R5 establishes its own anchors".

### 4.7 `experiment-initial-analyzer.md §3b` edit
Add the no-overwrite guard (§4.2). Update the checklist items that assert
"batch-1 only".

## 5. Anchor JSON schema (extended)

Base schema from `experiment-initial-analyzer.md §3b`, with additive fields:

```json
{
  "stream": "offline_rl",
  "composite_mean": 72.4,
  "composite_ci_lower": 71.5,
  "composite_ci_upper": 73.3,
  "per_density_success_rates": {
    "0.01": {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0},
    "0.02": {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0},
    "0.04": {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0},
    "0.08": {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0},
    "0.12": {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0},
    "0.16": {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}
  },
  "per_seed_composite": [72.4, 71.5, 73.3],
  "seeds_used": [1, 42, 7],
  "created_at": "2026-06-20T00:00:00Z",
  "source": "batch_0",
  "source_card": "offline_rl-B0",
  "obs_dim": 75,
  "single_seed": false,
  "provisional": false,
  "densities_present": ["0.01","0.02","0.04","0.08","0.12","0.16"]
}
```

Additive fields (`source`, `source_card`, `obs_dim`, `single_seed`,
`provisional`, `densities_present`) are ignored by existing consumers and
document provenance/limitations. Existing batch-1-written anchors omit them
(treated as `source:"batch1"`, non-provisional, 6/6).

## 6. Batch-0 card schema

Follows R5's card (`experiment-starter.md` ~L118–126): `1_id_category`,
`2_motivation`, `3_description`, `4_expected_result`, `expected_falsification`,
`5_actual_result`, `6_analysis`, `7_gap_and_future`, plus `status`,
`reopen_candidate`, `source_path`, `build_commit`.

Batch-0 deviations from a normal starter card:
- `id` = `{stream}-B0`; `batch` = 0.
- Parts 1–4 transcribed from the human `brainstormer/{stream}/batch_0/report.md`.
- **Part 5 is populated** (composite, per-density table, training/eval summary,
  `single_seed`/`provisional` notes, obs dim, checkpoint path) — these baselines
  are already complete.
- `reopen_candidate: false`.

## 7. What runs now vs. queued for VPN/GPU

**Now (no GPU):**
- All `program.md` + `experiment-initial-analyzer` edits.
- `seed_batch0.py` + the 5 cards + 5 brainstormer reports + 5 anchor JSONs from
  existing metrics (offline_rl real 3-seed; pure/priv provisional 5-density;
  pil_* provisional @0.04).
- (DONE) Checkpoint dirs for pure_rl / privileged_rl resolved from each run's
  `metrics.json:eval_config.navigation_checkpoint` and verified present locally —
  see §4.3 table. Record these in the card `source_path`.

**Queued (turnkey after VPN returns):**
- pure_rl + privileged_rl: re-eval at density **0.12** → upgrade to 6/6; re-run
  `seed_batch0.py`.
- pil_control + pil_trajectory: run the cluster `control_v3` / `trajectory_v3`
  checkpoints through the **full 6-density sweep** → replace the @0.04 provisional
  anchors; re-run `seed_batch0.py`.
- Optional: retrain offline_rl f21 to materialize a checkpoint; optional 3-seed
  re-evals of the single-seed streams for paper-grade CIs.

## 8. Open items / risks (resolve at review)

1. **Obs-dim non-uniformity — RESOLVED (2026-06-20).** Batch-0 anchors differ in
   obs dim (pil_control / pil_trajectory = 66D V3; offline_rl / pure_rl /
   privileged_rl = 75D V5). Ruling: **action-history length is a free knob for
   ALL paradigm streams** (`pure_rl`, `privileged_rl`, `offline_rl`,
   `pil_control`, `pil_trajectory`) — every stream may run at any action-history
   dim (0/1/3/…) during the stream. Therefore each batch-0 anchor is purely a
   *composite number to beat*; batch-1+ chooses its own action-history dim and
   tries to exceed that number. No `program.md §5` conflict. Implementation: store
   `obs_dim` per anchor as provenance (informational only); add a note in
   `program.md` (§5 and the §12.x paradigm-conventions sections for all five
   paradigm streams) that action-history length is a permitted per-stream knob and
   that a stream's batch-0 anchor may differ in obs dim from its later
   experiments. Note also that the pil_control and pil_trajectory anchors are
   from V3-env-trained checkpoints (66D, `control_v3`/`trajectory_v3`), not
   merely a different action-history dim — they are retained as a provisional
   number-to-beat pending a V5 6-density re-eval (see state/batch0_vpn_queue.md).
2. **Directory naming — RESOLVED (2026-06-20): standardize on `batch_{N}`
   (underscore).** Today there are two families: report/websearch dirs already use
   `batch_{N}` (`brainstormer/{stream}/batch_{N}/`,
   `websearches/{stream}/batch_{N}/`), but `experiment_cards/` dirs use `batch{N}`
   (no underscore) across many files. Ruling: make `experiment_cards/` use
   `batch_{N}` too, so all dir families match. This requires updating every
   `experiment_cards/.../batch{N}` reference, not just the brainstormer glob:
   `brainstormer.md:67`, `experiment-starter.md` (lines ~3, 13, 41, 101, 103, 168,
   177, 215), `experiment-initial-analyzer.md:42`,
   `experiment-mechanism-analyzer.md:43`, `experiment-debugger.md`
   (~35, 54, 115, 183), `experiment-builder.md` (~55, 263), `code-reviewer.md:40`,
   and `program.md §10`. Safe: `experiment_cards/` is currently empty (no
   migration). After the change, batch-0 cards live at
   `experiment_cards/{stream}/batch_0/B0.json`.
3. **Checkpoint provenance for pure/priv — RESOLVED (2026-06-20).** Mapped from
   each run's `metrics.json:eval_config.navigation_checkpoint` (authoritative, not
   the `notes.txt` prose) and verified the exact step subdir exists locally:
   pure_rl → `data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_075218/training/checkpoints/000298188800`;
   privileged_rl → `data/navigation/privileged_rl/75D/Go1NavigationForestEnvV5_20260409_072959/training/checkpoints/000506880000`.
   Also corrected: density-sweep @0.04 is 96% / 99% (not the analysis MD's
   77% / 74%) — see §4.3 note. Recorded in §4.3; nothing left to confirm.
4. **Provisional composites are not comparable to 6-density composites.** The
   `provisional` + `densities_present` flags must be honored by anything that
   ranks anchors until the re-evals land; a brief note in §4.5 of program.md
   should warn against comparing a provisional anchor to a full composite.
5. **Curriculum eligibility — RESOLVED (2026-06-20): not curriculum-trained.**
   `program.md §5` bans curriculum learning. Traced the full restore lineage of
   both RL baselines from saved `training_progress.json`: pure_rl
   `075218 ← 014959 ← (root)` and privileged_rl `072959 ← 014955 ← (root)`, with
   **every stage at static density 0.04 and identical goal config** — a 2-stage
   restore-continuation (extend training), not a difficulty schedule. `rl_config`
   is plain brax PPO; curriculum drivers are quarantined in
   `src/navigation/training/unused/`. So both are eligible. (offline_rl IQL and
   the PIL/BC baselines train on fixed datasets — curriculum N/A.) *Caveat:*
   inferred from saved metadata, not the original launch command; if the user has
   direct knowledge of a curriculum pipeline, drop pure_rl/privileged_rl.
6. **Eval condition — RESOLVED (2026-06-20): use `circle_radius=0.3`.** The pure/
   priv anchors must be built from the `density/` subdir (`circle_radius=0.3`, the
   standard R5 condition), never the `room_size/` subdir (`circle_radius=1.0`),
   which is a harder generalization variant and is the source of the stale 71–77%
   figures. See §4.3 note.
7. **Seed policy — RESOLVED (2026-06-20): batch-0 anchors stay single-seed;
   batch-1 modifies the baseline.** `program.md §4.4` requires 3 *training* seeds
   and says no single-seed claim is reportable. Decision: the four
   single-checkpoint anchors (pure_rl, privileged_rl, pil_control, pil_trajectory)
   remain `single_seed`/provisional baselines — NOT reportable claims — and are
   **not** retrained to 3 seeds. Instead, **batch-1's brainstormer modifies the
   batch-0 recipe** (reads the batch-0 card's `3_description`, mutates it) and runs
   the full 1+2 protocol, restoring 3-seed rigor by improving on the human
   baseline. Wired in: `program.md §4.4` (reportability exception), `§4.5`
   (batch-1-modifies-recipe behavior), `subagents/brainstormer.md` (the directive).
   Note: eval-RNG reruns of a single checkpoint do NOT count as the 3-seed
   protocol (those are eval seeds, not training seeds); the runbook §6 is corrected
   to forbid that shortcut. offline_rl is the only genuinely 3-training-seed anchor.
8. **Provisional-anchor enforcement — RESOLVED (2026-06-21, Codex adversarial
   review finding).** §4.5 said "don't rank a provisional anchor against a full
   composite" but defined no enforcement path, so the analyzers/brainstormer would
   read `composite_mean` as the threshold regardless of the `provisional` flag —
   risking false improvement/regression calls on an incomplete-denominator anchor.
   Fix: made it an enforced rule — a `provisional: true` anchor is NOT a valid
   numeric threshold; the consumer falls back to the card's `expected_falsification`
   clause (own paradigm stream), or treats a provisional reference as unavailable
   like an abandoned stream (`d06`/`d07` drop it from `max(...)`; `d10`/`d11`
   provisional batch-0 card → falsification clause). Wired in: `program.md §4.5`
   (rule + the `d06`/`d07` table cell), `experiment-initial-analyzer §2e`,
   `experiment-mechanism-analyzer §1f`, `brainstormer` (available-anchors block +
   `d06`/`d07` prompt), and amended `ADR 0009`. Consequence: the 4 provisional
   paradigm streams are judged by falsification clause only until their 6-density
   re-evals land (`state/batch0_handoff_runbook.md`); `offline_rl` (full 6-density,
   non-provisional) is compared numerically.

## 9. Acceptance criteria

- `program.md` no longer asserts "no batch 0 / no inherited anchors" and
  documents the human-seeded batch-0 path; no remaining contradiction with the
  subagents.
- `experiment-initial-analyzer §3b` has the no-overwrite guard.
- For each of the 5 paradigm streams: a `batch_0/B0.json` card (parts 1–5), a
  `brainstormer/{stream}/batch_0/report.md`, and a `state/anchors/{stream}.json`
  exist and validate against the schema.
- offline_rl anchor is a real 3-seed 6/6 composite; the other four are flagged
  `single_seed` and (where applicable) `provisional` with `densities_present`.
- `seed_batch0.py` reproduces all 5 anchors from on-disk metrics and is
  re-runnable for the VPN-queued upgrades.
- Open item #1 (obs-dim ruling) is resolved and reflected in program.md.
