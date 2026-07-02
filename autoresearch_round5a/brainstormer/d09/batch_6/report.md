# Brainstormer Report — Stream `d09`, Batch 6

**Stream**: d09 (totally-new-idea / paradigm-discovery — anchorless, ADR 0009)
**Batch**: 6
**Total iterations**: 2 (iteration 2 completed a max_tokens truncation of iteration 1's answer; same kkanbu session)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none — B5 `reopen_candidate: false`, part-7 verdict was ACCEPT-AS-FALSIFIED / do-not-reopen)

## Slot
- **Category**: Direct causal ablation of the k=3 action-history copycat coupling — a training-scheme intervention on the SAME BC objective (kkanbu: "method, not data, not architecture"). A 5-arm decoupling ablation with a jacobian-distance-invariance selection gate.

- **Motivation** (kkanbu, verbatim): "B5 handed me the mechanism — OFF is a copycat whose yaw couples to its own recent action history (g_recent 1.22 near → -0.32 far, sign-flip; k_e≈0), and DART wins by structurally perturbing that channel so its jacobian is distance-invariant (flat 0.13 near AND far). But DART sheds the crutch stochastically. The whole point of B6 is to test the coupling DIRECTLY: if I sever the g_recent channel at training time so the policy structurally CANNOT lean on the self-echo, and it recovers DART-level OOD generalization, then distance-invariance of the jacobian is the real discriminator — not any gain magnitude. I withheld promoting that to THE criterion pending exactly this replication, so this is the experiment that either earns the promotion or breaks my story."

- **Concrete config** (kkanbu, verbatim): "all arms mutate ONLY the action-history intervention, B5 recipe otherwise frozen (LIDAR-Attention, k=3 velocity BC, MLP 512/256/128, V5, δ=0.04, six-density eval, no value head, no shaping, LR 1e-3 cosine, batch 512, 600k, warmup 1000, patience 50):
  - **ARM 1 — STOP-GRADIENT**: forward-pass the k=3 action-history embedding as normal, but stop_gradient on that input branch so no gradient flows back through the history channel. The policy can read history at inference but cannot shape its representation to exploit the self-echo during training. (kkanbu's own novelty — no direct precedent.)
  - **ARM 2 — DETERMINISTIC LINEAR/DROPOUT BOTTLENECK**: route the action-history channel through a narrow deterministic linear bottleneck (e.g. 3→1 dim) plus fixed-rate dropout — architecture-only, NO KL, NO stochastic-latent term. Strangles channel capacity so the copycat shortcut can't fit through.
  - **ARM 3 — HISTORY-DROPOUT baseline**: 50% history dropout per 2404.02524, cheap contrast.
  - **ARM 4 — DART**: B4/B5 re-run, the stochastic-perturbation shed-route contrast.
  - **ARM 5 — PRESERVE-COUPLING control**: full k=3 history, no intervention (= OFF), the copycat-preserving negative.
  - **SELECTION PROTOCOL**: jacobian distance-invariance via `tools/manifold_distance_invariance_summary.py` across the six OOD densities — flat-near-AND-far, NOT the composite. Corroborate with `tools/matched_state_gain_vs_manifold_distance.py` on the 756-state pool for g_recent (want it FLAT and low like DART's 0.13, not sign-flipping like OFF's 1.22→-0.32) and k_e staying stable — the sensitivity structure has to hold up under BOTH readouts. **PASS RULE**: across the six densities a decoupling arm 'won' if g_recent is flat near≈far with low CV IN THE SAME RUN where OOD success recovers at the tail — the jacobian invariance and the generalization have to CO-MOVE. One without the other is not a win."

- **Expected outcome** (kkanbu, verbatim): "the jacobian metric moves toward flat g_recent, near≈far, with low CV (the distance-invariance target), and the load-bearing move is at the high-density tail — d0.16 climbing off OFF's 17% floor back toward DART's 70%, with the composite lifting off 34.99 toward the 80.67 neighborhood. I'd call anything landing d0.16 roughly in the 60–70% band with a composite in the high-70s to ~80 a genuine recovery of DART-level generalization; below that it's partial and I won't oversell it."

- **Expected falsification** (kkanbu, verbatim): "The mechanism is falsified if a decoupling arm produces a distance-invariant jacobian (flat g_recent, low CV) yet d0.16/composite stays near the OFF floor, OR if DART-level generalization reappears while the jacobian collapses or sign-flips across distance — either dissociation breaks the claimed link."

- **Immutables self-check**: **PASS — all 8 §5 immutables + the no-new-loss hard line respected.** Positive evidence per item (config = the 5-arm ablation above):
  1. *LIDAR only*: student is LIDAR-Attention on the 64-beam LIDAR; no depth/camera/RGB feature added by any arm — OK.
  2. *Locomotion frozen*: arms train the navigation BC student only; the joint-controller checkpoint is untouched, no gradients into it — OK.
  3. *Environment fundamentals fixed*: env V5, 30×30 m, obstacle-gen logic unchanged; arms mutate only the policy's action-history channel / a data-synthesis contrast — OK.
  4. *Evaluation pipeline fixed*: the six-density sweep with fixed composite weighting; selection reads the same tools as B5; only target density varies — OK.
  5. *Training-data scale fixed*: all arms use canonical v5_clean (10k-scale); DART and history-dropout are transformations/regularizations of that same data — no 10× scale-up, v5_clean NOT modified — OK.
  6. *Core MLP (512,256,128) immutable*: stop-gradient is a gradient-flow change on the input branch; the deterministic bottleneck is an auxiliary module on the history-input branch AROUND the core; dropout/DART touch data/regularization — none alter the core MLP hidden sizes — OK.
  7. *Env = V5*: explicitly V5 — OK.
  8. *No curriculum*: all arms train at fixed δ=0.04 across every step; no density/room/obstacle/reward/goal schedule. LR 1e-3 cosine + warmup 1000 are optimization-side schedules (permitted, not curriculum) — OK.
  - **No-new-loss hard line (the load-bearing §5 risk — resolved by kkanbu's explicit per-arm ruling in iteration 2)**: ARM 1 stop-gradient = LEGAL (gradient-flow change, no new loss); ARM 2 deterministic no-KL bottleneck = LEGAL (architecture-only, objective untouched — kkanbu CONFIRMED a KL-divergence stochastic-latent info-bottleneck WOULD be a new loss term and §5-illegal, which is precisely why the deterministic no-KL bottleneck was chosen); ARM 3 history-dropout = LEGAL (regularization, same objective); ARM 4 DART = LEGAL (data-synthesis contrast on the identical BC objective); ARM 5 preserve-coupling/OFF = LEGAL (reference control). **ADVERSARIAL REMOVAL (2010.14876) ruled §5-ILLEGAL** for the core ablation (new adversarial objective = new loss / new paradigm) and EXCLUDED (at most an outer comparison). No arm in the core ablation adds a loss term — the R4-halt-adjacent risk is designed out.

- **Anchor reference**: `null` (confirmed by kkanbu; d09 is anchorless by policy — program.md §12.6 / ADR 0009. Verdict runs on the pre-registered absolute bars [jacobian distance-invariance + d0.16 ≈ 60–70% / composite high-70s–80] and the expected_falsification crux, not a paradigm anchor).

- **Source iteration**: [iteration_1.md](iteration_1.md) (category, motivation, arms, selection-protocol head) + [iteration_2.md](iteration_2.md) (selection-protocol tail, expected outcome, expected_falsification, anchor_reference, full per-arm §5-legality ruling).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a — d09-B5 `reopen_candidate: false`; kkanbu part-7 verdict ACCEPT-AS-FALSIFIED with explicit "do NOT re-open" (OFF-crater confound is a separate magnitude claim, not a reason to re-run) | n/a | n/a |

## Skipped slot (if applicable)
Not applicable — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | Direct causal ablation of the k=3 action-history copycat coupling | 5-arm decoupling ablation (stop-gradient / deterministic no-KL bottleneck / history-dropout / DART contrast / preserve-coupling OFF control) on the frozen B5 BC recipe, SELECTED on jacobian distance-invariance (g_recent flat near≈far, low CV) co-moving with OOD d0.16 recovery — NOT composite; adversarial removal excluded as §5-illegal | filled |
