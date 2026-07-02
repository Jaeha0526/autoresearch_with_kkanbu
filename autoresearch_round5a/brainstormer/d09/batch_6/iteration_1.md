# Iteration 1 — Stream `d09`, Batch 6

## Prompt to kkanbu
You are designing the SINGLE experiment slot for stream `d09`, batch 6 (a totally-new-idea / paradigm-discovery stream — anchorless; verdict runs on pre-registered ABSOLUTE bars + the expected_falsification clause, NOT a paradigm anchor). You committed the batch-6 focus during the websearch phase; this is the design phase. Below is the full packaged context, then the immutables block you must design within, then the question.

=== CONTEXT (summary_so_far.md) ===
Stream d09 is anchorless (card.anchor_reference = null). No abandoned streams. No d09 batch-0 exists; the recipe lineage comes from B4/B5.

THIS BATCH'S WEBSEARCH (you closed it at ENOUGH on turn 3):
- The k=3 action-history self-echo that d09-B5 isolated is the classic COPYCAT / causal-confusion shortcut: a BC policy predicts the expert's PREVIOUS action, which distribution shift amplifies at deployment (de Haan/Jayaraman/Levine 2019 "Causal Confusion in Imitation Learning" 1905.11979; "Fighting Copycat Agents in BC from Observation Histories" 2010.14876). This is why B5's OFF got lowest val-loss yet worst closed-loop (a closed-loop failure invisible to BC-val metrics; 2504.14709 built a closed-loop causal benchmark on exactly this).
- Your committed slot shape: multiple DECOUPLING arms severing the SAME k=3 action-history channel by different routes — (1) STOP-GRADIENT on the action-history input (your own, no direct precedent); (2) INFORMATION BOTTLENECK on the channel (grounded by VDB 1810.00821, though VDB is discriminator-level); (3) ADVERSARIAL REMOVAL of the previous-action nuisance while keeping next-action info (2010.14876, near-exact precedent); plus a HISTORY-DROPOUT cheap baseline (2404.02524, 50% dropout beats full-history), DART (shed-via-perturbation contrast), and a PRESERVE-COUPLING control.
- Selection criterion (you called it load-bearing): jacobian DISTANCE-INVARIANCE across OOD densities, NOT composite — via tools/manifold_distance_invariance_summary.py, with matched_state_gain_vs_manifold_distance.py for g_recent/k_e (same instruments as B5). Both tools confirmed present.

WITHIN-STREAM PRIOR — d09-B5 (complete, single-seed): synthesis-operator swap. OFF(v5_clean no-aug)=34.99 | ON(history-preserving commit-to-manifold, the novel arm)=62.28 | DART(B4 re-run)=80.67 (best). Novel operator FALSIFIED (ON d0.16=41% vs 65% bar; ON<DART every density; gate rejected ON on k_e-inflation).
B5 mechanism (your adjudication, part 6): OFF is a k=3 action-history COPYCAT — yaw couples to its own recent history (high g_recent near-manifold, k_e≈0 ignores goal); manifold-parasitic, collapses/inverts under drift → rudderless on real traverses (success_by_distance 80%@0-5m → 0%@15-20m). Clean-BC val loss never plateaus, so val-loss selection walks OFF into the DEEPEST copycat checkpoint (554k) → cratered control. DART wins by STRUCTURALLY perturbing the action-history channel, shedding the self-echo crutch → its jacobian is distance-INVARIANT (flat near AND far). ON preserved g_recent = preserved the copycat, never shed the attractor. THE REAL DISCRIMINATOR OF THE WINNER IS DISTANCE-INVARIANCE OF THE JACOBIAN, not the magnitude/sign of any gain. (You explicitly WITHHELD promoting jacobian-invariance to "THE criterion" pending seed/OOD-axis replication.)
Gate readings (matched-state regression, 756-state pool): g_recent — OFF 0.665 [1.22 near → -0.32 far, sign-flip]; ON 0.787 [FLAT ~0.80]; DART 0.149 [FLAT ~0.13]. k_e — OFF 0.062; ON 0.464 [1.26 near → 0.11 far, mis-calibrated]; DART 0.041.
B5 part 7 (your verbatim forward direction): "d09-B6 should test the coupling directly … a direct action-history decoupling ablation — instead of DART's stochastic perturbation, sever or bottleneck the g_recent channel at training time (e.g., stop-gradient / information-bottleneck on the action-history input) so the policy structurally cannot lean on the self-echo, and pair it against DART and a preserve-coupling control. METRIC/GATE: select on the distance-invariance of the jacobian across OOD densities — not the composite score. FALSIFIABLE PREDICTION: any intervention that drives jacobian distance-invariance will recover DART-level or better OOD generalization, and any intervention that preserves the g_recent coupling will show the jacobian collapse/invert OOD regardless of in-distribution score. If I get a distance-invariant jacobian without OOD generalization, or DART-level generalization with a collapsing jacobian, my mechanism story is wrong and I revise — that's the crux."
B5 recipe the arms mutate (d09 has NO batch-0): LIDAR-Attention + k=3 velocity BC student, core MLP (512,256,128), env V5, δ=0.04 training, six-density eval, NO value head, NO shaping (train_forest_student.py --attention --action-history-k 3 --hidden-sizes 512,256,128, LR 1e-3 cosine, batch 512, 600k, warmup 1000, patience 50).

OPEN QUESTIONS: (1) Is jacobian distance-invariance the correct, replicable selection criterion? (2) Does structural decoupling beat stochastic DART? Which route best? (3) §5-LEGALITY PER ARM (load-bearing) — which arms are legal no-new-loss gradient-flow/architecture changes on the SAME BC objective vs which cross into new-objective territory? (4) The exact arm set + preserve-coupling control + DART contrast. (5) Pre-registered ABSOLUTE bars (anchorless).

=== IMMUTABLES BLOCK (program.md §5 — design within these; do NOT vary any) ===
Your proposal MUST respect these program.md §5 immutables. Do not design an experiment that varies any of them:
1. Perception: LIDAR only — no depth, camera, or RGB features.
2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic.
4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up (do NOT modify canonical v5_clean).
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.
PLUS the round's HARD LINE: no NEW loss term. An aux/structural loss is the R4-halt-adjacent risk. Causal-structural-LOSS methods (2507.22380) must stay OUT of the core ablation. stop-gradient and info-bottleneck must be implemented as architecture/gradient-flow changes on the SAME BC objective, NOT new loss terms.

=== QUESTION ===
Propose ONE experiment attacking the k=3 action-history copycat coupling directly. Return, explicitly:
- category
- motivation
- concrete config: the exact DECOUPLING ARMS (which routes: stop-gradient / info-bottleneck / adversarial removal / history-dropout, plus DART contrast + preserve-coupling control), how each severs the SAME action-history channel, and the SELECTION PROTOCOL (jacobian distance-invariance via manifold_distance_invariance_summary.py + the g_recent/k_e gate). Hold the B5 recipe fixed except the decoupling intervention.
- expected outcome: which metric moves, and by how much (jacobian distance-invariance + OOD success at the high-density tail).
- expected_falsification: one sentence, with the jacobian-distance-invariance crux (an invariant jacobian WITHOUT OOD generalization, or DART-level generalization WITH a collapsing jacobian, falsifies the mechanism).
- anchor_reference: confirm null (d09 policy).
- PER-ARM §5-LEGALITY RULING (LOAD-BEARING — I need this explicit): for EACH arm you include, state whether it is a legal no-new-loss gradient-flow/architecture change on the SAME BC objective, or whether it crosses into new-loss/new-objective territory (§5-illegal). In particular: (a) stop-gradient on the action-history input — pure gradient-flow, no loss change → legal? (b) information-bottleneck — if it requires a KL-divergence term added to the objective, is THAT a "new loss term" and therefore §5-illegal, or is there a legal architecture-only way to bottleneck the channel (e.g. a narrow deterministic linear/dropout bottleneck with no KL)? Rule on it. (c) adversarial removal (2010.14876) — its adversarial head/objective: new loss/paradigm (§5-illegal), or a legal auxiliary module? (d) history-dropout — legal? Any arm you rule a new-loss term must be DROPPED from the core ablation (at most an outer comparison). Give me the final legal arm set after your rulings.

If you need more context, say exactly what you need. If no compelling proposal exists, say so and propose skipped with reason.

## kkanbu response (verbatim; JSON de-escaped for readability — TRUNCATED at max_tokens=1024, completed in iteration 2)
CATEGORY: direct causal ablation of the k=3 action-history copycat coupling — a training-scheme intervention on the same BC objective, exactly the lever I always concentrate on (method, not data, not architecture).

MOTIVATION: B5 handed me the mechanism — OFF is a copycat whose yaw couples to its own recent action history (g_recent 1.22 near → -0.32 far, sign-flip; k_e≈0), and DART wins by structurally perturbing that channel so its jacobian is distance-invariant (flat 0.13 near AND far). But DART sheds the crutch stochastically. The whole point of B6 is to test the coupling DIRECTLY: if I sever the g_recent channel at training time so the policy structurally CANNOT lean on the self-echo, and it recovers DART-level OOD generalization, then distance-invariance of the jacobian is the real discriminator — not any gain magnitude. I withheld promoting that to THE criterion pending exactly this replication, so this is the experiment that either earns the promotion or breaks my story.

CONCRETE CONFIG — all arms mutate ONLY the action-history intervention, B5 recipe otherwise frozen (LIDAR-Attention, k=3 velocity BC, MLP 512/256/128, V5, δ=0.04, six-density eval, no value head, no shaping, LR 1e-3 cosine, batch 512, 600k, warmup 1000, patience 50):
  ARM 1 — STOP-GRADIENT: forward-pass the k=3 action-history embedding as normal, but stop_gradient on that input branch so no gradient flows back through the history channel. The policy can read history at inference but cannot shape its representation to exploit the self-echo during training.
  ARM 2 — DETERMINISTIC LINEAR/DROPOUT BOTTLENECK: route the action-history channel through a narrow deterministic linear bottleneck (e.g. 3→1 dim) plus fixed-rate dropout — architecture-only, NO KL, NO stochastic-latent term. Strangles channel capacity so the copycat shortcut can't fit through.
  ARM 3 — HISTORY-DROPOUT baseline: 50% history dropout per 2404.02524, cheap contrast.
  ARM 4 — DART: B4/B5 re-run, the stochastic-perturbation shed-route contrast.
  ARM 5 — PRESERVE-COUPLING control: full k=3 history, no intervention (= OFF), the copycat-preserving negative.
  SELECTION PROTOCOL: jacobian distance-invariance via tools/manifold_distance_invariance_summary.py across the six OOD densities — flat-near-AND-far, NOT the composite. Corroborate with matched_state_gain_vs_manifold_distance.py on the 756-state pool for g_recent (want it FLAT and low like DART's 0.13, not sign-flipping like OFF's 1.22→-0.32) and k_e [TRUNCATED HERE at max_tokens=1024]

## Status
- Slot covered: partial (truncated at max_tokens — selection protocol tail, expected outcome, expected_falsification, anchor_reference, and the load-bearing per-arm §5-legality ruling not yet delivered)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none (answer was cut by token limit, not a context request) — continued in iteration 2 with raised max_tokens
