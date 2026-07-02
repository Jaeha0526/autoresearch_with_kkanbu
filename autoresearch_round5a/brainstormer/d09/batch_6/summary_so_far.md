# Summary So Far — Brainstormer, Stream `d09`, Batch 6

Stream d09 is a **totally-new-idea / paradigm-discovery** stream (project.yaml `class: new`),
**anchorless** by policy (`card.anchor_reference = null`; program.md §12.6). Verdicts run on
pre-registered ABSOLUTE bars + the `expected_falsification` clause, NOT a paradigm anchor
(ADR 0009). No `state/anchors/d09.json` exists (confirmed); `state/streams/` is empty (no abandoned streams).

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/d09/batch_6/report.md` (3 kkanbu-directed turns, closed at ENOUGH).
- **The B6 direction is now literature-grounded.** The k=3 action-history self-echo that d09-B5 isolated is
  the classic COPYCAT / causal-confusion shortcut: a BC policy predicts the expert's PREVIOUS action, which
  distribution shift amplifies at deployment — de Haan/Jayaraman/Levine 2019 "Causal Confusion in Imitation
  Learning" (`1905.11979`); "Fighting Copycat Agents in BC from Observation Histories" (`2010.14876`).
  This is exactly why B5's OFF arm got the lowest val-loss yet worst closed-loop (a closed-loop failure
  invisible to BC-val metrics — `2504.14709` built a closed-loop causal benchmark on precisely this).
- **kkanbu's committed slot shape (websearch turn 3):** multiple DECOUPLING arms severing the SAME
  action-history channel by different routes — (1) STOP-GRADIENT on the action-history input (d09's own,
  no direct precedent), (2) INFORMATION BOTTLENECK on the channel (grounded by VDB `1810.00821`, though VDB
  is discriminator-level), (3) ADVERSARIAL REMOVAL of the previous-action nuisance while keeping next-action
  info (`2010.14876`, near-exact precedent); plus a HISTORY-DROPOUT cheap baseline (`2404.02524`, 50% dropout
  beats full-history), DART (shed-via-perturbation contrast), and a PRESERVE-COUPLING control.
- **Selection criterion (load-bearing):** jacobian DISTANCE-INVARIANCE across OOD densities, NOT composite —
  via promoted `tools/manifold_distance_invariance_summary.py`, with `matched_state_gain_vs_manifold_distance.py`
  for the g_recent/k_e readings (same instruments as B5 → apples-to-apples). Both tools confirmed present in `tools/`.
- **§5 CONSTRAINT FLAG (load-bearing):** keep causal-structural-LOSS methods (`2507.22380`, learned causal
  structural function in ACT) OUT of the core ablation — a NEW structural loss likely violates program.md §5
  ("no new loss term / immutable core"). stop-gradient and info-bottleneck must be implemented as
  architecture / gradient-flow changes on the SAME BC objective, NOT new loss terms. The open question the
  brainstormer must resolve with kkanbu: an info-bottleneck's KL-to-a-latent — is that a "new loss term"
  (§5-illegal) or a gradient-flow change? Get kkanbu to rule per arm.
- Two flagged genuine novelties (no direct precedent): channel-wise stop-gradient on an action-history input,
  and policy-selection on jacobian distance-invariance.

## 2. Project conventions for this stream (verbatim, program.md §12.6 + §5)
- §12.6 d08–d09: "totally new ideas outside the 5 paradigm streams. … d08-d09 slots are **anchorless**
  (`card.anchor_reference = null`); the bar is the card's `expected_falsification` clause, not a paradigm
  anchor. The mechanical cratered gate of §4.4 governs seed-2+3 launch — including the 'hypothesis falsified
  at single-seed level' clause that lets a paradigm-discovery slot stop at seed 1 without ad-hoc orchestrator
  discretion."
- §5 immutable: "Perception modality: LIDAR only. No depth, no camera." / "Locomotion layer: frozen." /
  "Network hidden sizes for the core policy MLP: (512, 256, 128). Non-negotiable. Auxiliary modules around
  the core MLP may have their own dimensionalities — those are free."
- §5 immutable: "Training distribution is fixed throughout training (no curriculum learning). The training-time
  obstacle density (δ=0.04), room size (30×30 m), obstacle generation parameters, reward weights, and goal
  distribution must not vary across training steps within a single run. Optimization-side schedules (LR,
  warmup, batch size, exploration noise / entropy coefficient) are permitted — these are not curriculum."
- §5 immutable: "Evaluation pipeline: the six-density sweep with the fixed composite weighting. Only the
  target density varies." / "Training data scale: keep roughly the same order of magnitude of demonstrations
  (10k-scale, not 10× more)." / "Env: Go1NavigationForestEnvV5 is the round-5 standard."
- §5 permitted: "change action-history length (`action_history_len ∈ {0,1,2,3}`)"; "Network architecture
  around the core MLP — attention branches, action-history encoders, density-conditioning heads … auxiliary
  modules around it are free." (The k=3 history channel and encoders around it are legal to modify; the core
  MLP and the BC objective are not.)

## 3. Within-stream prior cards (R5)
- **d09-B5** (`experiment_cards/d09/batch_5/B5.json`, status=complete, single-seed): synthesis-operator swap.
  3 arms OFF(v5_clean no-aug)=34.99 | ON(history-preserving commit-to-manifold, THE NOVEL ARM)=62.28 |
  DART(B4 re-run)=80.67 (best). Verdict: **novel operator FALSIFIED** (ON d0.16=41% vs pre-registered 65% bar;
  ON < DART at every density; mechanism gate rejected ON on k_e-inflation).
  - **Mechanism (part 6, kkanbu-adjudicated):** OFF is a k=3 action-history COPYCAT — yaw command couples to
    its own recent history (high g_recent near-manifold, k_e≈0 ignores goal); that coupling is
    manifold-parasitic and collapses/inverts under drift → rudderless on real traverses (success_by_distance
    80%@0-5m → 0%@15-20m). Clean-BC val loss never plateaus, so val-loss selection walks OFF into the DEEPEST
    copycat checkpoint (554k) → cratered control. DART wins because it STRUCTURALLY perturbs the action-history
    channel, shedding the self-echo crutch → its jacobian is **distance-INVARIANT** (flat near AND far). ON was
    built to PRESERVE g_recent = preserve the copycat, so it never sheds the attractor. **The real
    discriminator of the winner is DISTANCE-INVARIANCE of the jacobian, not the magnitude/sign of any gain.**
    (kkanbu explicitly WITHHELD promoting jacobian-invariance to "THE criterion" pending seed/OOD-axis replication.)
  - **Gate readings (matched-state regression, 756-state pool):** g_recent — OFF 0.665 [1.22 near → -0.32 far,
    sign-flip]; ON 0.787 [FLAT ~0.80, CV 0.12]; DART 0.149 [FLAT ~0.13]. k_e — OFF 0.062; ON 0.464
    [1.26 near → 0.11 far, mis-calibrated]; DART 0.041.
  - **Part 7 (kkanbu re-open verdict, verbatim intent):** (a) ACCEPT-AS-FALSIFIED, do NOT re-open (OFF-crater
    confound is a DIFFERENT claim). (b) "Pivot the framing, keep the vehicle … d09-B6 should test the coupling
    directly … a direct action-history decoupling ablation — instead of DART's stochastic perturbation, sever
    or bottleneck the g_recent channel at training time (e.g., stop-gradient / information-bottleneck on the
    action-history input) so the policy structurally cannot lean on the self-echo, and pair it against DART and
    a preserve-coupling control. METRIC/GATE: select on the distance-invariance of the jacobian across OOD
    densities — not the composite score. FALSIFIABLE PREDICTION: any intervention that drives jacobian
    distance-invariance will recover DART-level or better OOD generalization, and any intervention that
    preserves the g_recent coupling will show the jacobian collapse/invert OOD regardless of in-distribution
    score. If I get a distance-invariant jacobian *without* OOD generalization, or DART-level generalization
    *with* a collapsing jacobian, my mechanism story is wrong and I revise — that's the crux."
  - **B5 recipe inherited (d09 has NO batch-0):** LIDAR-Attention + k=3 velocity BC student, core MLP
    (512,256,128), env V5, δ=0.04 training, six-density eval, NO value head, NO shaping, train_forest_student.py
    (--attention --action-history-k 3 --hidden-sizes 512,256,128, LR 1e-3 cosine, batch 512, 600k, warmup 1000,
    patience 50). This is the recipe B6's decoupling arms mutate.
- Earlier d09 batches (1–4) built to the coverage/DART line; B4 proved harm intrinsic to the augmentation
  (not coverage); B5 pivoted to the operator axis and surfaced the copycat mechanism. `reopen_candidate: false` on B5.

## 4. Cross-stream R5 cards relevant to this stream
None with a part-7 attack on d09's binding constraint. d09 is mentioned in d08-B3 / d10-B2 / d11-B2/B3 /
pil_trajectory-B4, but the mentions are casual (naming convention, seed-gate rules, tuning-target lists) —
not mechanism input to the copycat-decoupling line. Champion frontier for context only: d07-B3 composite ≈ 92.43
(DART's B5 80.67 sits well below it; d09 is anchorless so this is not a bar).

## 5. Reopen candidates in this stream
None. d09-B5 has `reopen_candidate: false`; kkanbu part-7 verdict was ACCEPT-AS-FALSIFIED with an explicit
"do NOT re-open" (the OFF-crater confound is a separate magnitude claim, not a reason to re-run).

## 6. What is UNKNOWN (the questions B6's proposal must address)
1. **Is jacobian DISTANCE-INVARIANCE the correct, replicable selection criterion** (vs gain magnitude/sign)?
   kkanbu withheld promotion pending replication across seeds and a second OOD axis. B6 is the test.
2. **Does STRUCTURALLY decoupling the k=3 action-history channel beat stochastic DART perturbation** at
   producing a distance-invariant jacobian AND OOD generalization? Which decoupling route (stop-gradient /
   info-bottleneck / adversarial removal / history-dropout) does it best?
3. **§5-LEGALITY PER ARM (must be resolved with kkanbu, load-bearing):** which arms are legal no-new-loss
   gradient-flow / architecture changes on the SAME BC objective, and which cross into new-objective territory?
   Specifically: (a) stop-gradient on the action-history input — pure gradient-flow, no loss change → legal?
   (b) information-bottleneck — if it requires a KL-divergence term added to the objective, is that a "new loss
   term" (§5-illegal) or a permitted architectural change? (c) adversarial removal (`2010.14876`) — it uses an
   adversarial head/objective; is that a new loss/paradigm (§5-illegal) or an auxiliary-module change?
   (d) history-dropout — inference/architectural, presumably legal. kkanbu must rule per arm; any arm ruled a
   new-loss term is dropped from the core ablation (at most an outer comparison, like `2507.22380`).
4. **Concrete arm set + preserve-coupling control + DART contrast:** exactly which arms, and how each severs
   the SAME channel, so surviving OOD generalization is a learned invariant not smuggled coverage.
5. **Pre-registered ABSOLUTE bars** (d09 anchorless): what jacobian-distance-invariance threshold + what OOD
   success bar defines PASS, and what pattern falsifies the mechanism (the part-7 crux: invariant jacobian
   WITHOUT OOD generalization, or DART-level generalization WITH a collapsing jacobian).
