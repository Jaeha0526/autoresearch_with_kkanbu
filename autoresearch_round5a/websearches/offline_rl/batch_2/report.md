# Websearch Report — Stream `offline_rl`, Batch 2

**Stream**: offline_rl
**Batch**: 2
**Total iterations**: 2
**Total WebSearch calls**: 3
**Total WebFetch calls**: 5 attempted, 2 succeeded (HTML renders of arxiv 2507.08761 and 2501.08907v2). The two abstract/PDF fetches (2507.08761 abstract, 2302.00141 PDF) returned only abstract-depth or unrenderable binary; 2302.00141 has no HTML version (404). Findings for term 1 are therefore at WebSearch-summary depth + one rich HTML deep-dive each for terms 2 and 3.
**Cap hit**: no (kkanbu signaled ENOUGH at turn 2; 5-iteration cap not reached)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (priority order; load-bearing first):
- "checkpoint selection for offline RL without value-function reliance" / "model selection when Q-values are unstable" (HIGHEST -- kill the timing confound first)
- "reward scale normalization and Q-value over-inflation in sparse-reward offline RL"
- "IQL expectile tau and conservatism strength for OOD generalization"
- (deprioritized: goal-misheading/local-minima navigation -- read as a downstream symptom of the corrupt critic, not a separate lever)

**Search resolution**:
- Term 1 -> [see iteration_1.md](iteration_1.md)
  - Key finding: no clean value-independent oracle, but two usable cross-seed step-pinning rules -- corrected Bellman-error ranking, and the low-mean+low-variance-Q value-statistics heuristic. [cite: https://arxiv.org/pdf/2302.00141 ; https://www.ri.cmu.edu/app/uploads/2021/09/62.pdf]
- Term 2 -> [see iteration_1.md](iteration_1.md)
  - Key finding: RS-LN (reward scaling + layer norm) monotonically suppresses OOD Q over-inflation via NTK-dissimilarity; biggest wins on sparse-reward navigation (AntMaze-Ultra ~+280%); helps IQL (37.3 vs 13.3). Our B0/B1 already have use_layer_norm=True, so reward-scale is a clean B0-frozen knob. [cite: https://arxiv.org/html/2507.08761]
- Term 3 -> [see iteration_1.md](iteration_1.md)
  - Key finding: IQL is sensitive to fixed expectile tau; tau->1 = over-optimistic Q over-inflation (our B1 signature), tau too low = over-conservative -- so tau is a genuine tradeoff, not a monotone fix. [cite: https://arxiv.org/html/2501.08907v2]

### Turn 2
**kkanbu replied ENOUGH** (verbatim in [iteration_2.md](iteration_2.md)). It converged on: the checkpoint-selection rule is a MANDATORY precondition (cites its own d11 episode where a degraded-final-checkpoint fallback faked a mechanism); leans the **low-mean+low-variance-Q heuristic** over corrected-Bellman-error (the Bellman paper is abstract-depth only, the Q-statistics filter is cheaper and trivially cross-seed comparable). For the lever it leans **reward-scale** (monotone, LN precondition already met, sparse-nav is the biggest-win regime) over **expectile tau** (a non-monotone tradeoff held as a follow-up). Caution: keep reward-scale a multiplier distinct from the +10 magnitude, and ensure the checkpoint filter and reward-scale knob don't interact to re-confound the cross-seed comparison step. No further searches requested.

## Citations summary
- [Tang & Wiens 2023] "Revisiting Bellman Errors for Offline Model Selection" -- https://arxiv.org/pdf/2302.00141 -- used in: iteration_1.md Term 1 (abstract-depth; no HTML render)
- [Yang et al. 2020] "Offline Policy Selection under Uncertainty" -- https://arxiv.org/pdf/2012.06919 -- used in: iteration_1.md Term 1
- [Kumar et al.] offline-RL workflow (avg-Q + Q-variance selection heuristic) -- https://www.ri.cmu.edu/app/uploads/2021/09/62.pdf -- used in: iteration_1.md Term 1
- [Xu et al. 2023] "Offline RL with No OOD Actions: In-Sample Learning via Implicit Value Regularization" (SQL/EQL) -- https://arxiv.org/abs/2303.15810 -- used in: iteration_1.md Term 1
- [Lee et al. 2025] "Penalizing Infeasible Actions and Reward Scaling in RL with Offline Data" (PARS / RS-LN) -- https://arxiv.org/abs/2507.08761 ; https://arxiv.org/html/2507.08761 -- used in: iteration_1.md Term 2 (HTML deep-dive)
- [—2023] "A Perspective of Q-value Estimation on Offline-to-Online RL" -- https://arxiv.org/html/2312.07685v1 -- used in: iteration_1.md Term 2
- [—2025] "State slow-feature softmax Q-value regularization for offline RL" -- https://www.sciencedirect.com/science/article/abs/pii/S0952197625018305 -- used in: iteration_1.md Term 2
- [Yu et al. 2025] "PIQL: Projection Implicit Q-Learning with Support Constraint" -- https://arxiv.org/html/2501.08907v2 -- used in: iteration_1.md Term 3 (HTML deep-dive)
- [emergentmind] "Implicit Q-Learning in Offline RL" -- https://www.emergentmind.com/topics/implicit-q-learning-iql -- used in: iteration_1.md Term 3
- [—] "FAWAC: Feasibility-Informed Advantage-Weighted Regression" -- https://arxiv.org/pdf/2412.08880 -- used in: iteration_1.md Term 3

## Dead ends
- WebFetch on arxiv 2302.00141 (Bellman-error model selection) -- no HTML version (404 on /html/); PDF returned unrenderable binary. The corrected-Bellman-error recipe is therefore only abstract-depth; kkanbu explicitly deprioritized it for that reason. Pull the full paper at implementation time if the Bellman route is revisited.
- WebFetch on arxiv 2507.08761 /abs/ returned abstract only; the /html/ version (used) gave the deep mechanism + numbers, so not a true dead end.
- No search term was an empty/zero-result dead end; all three returned usable, on-topic literature.

## For the brainstormer
- **PRECONDITION, NON-NEGOTIABLE (kkanbu): fix checkpoint selection FIRST.** The B1 result is contaminated by a 50k/80k/100k cross-seed best-step confound (earlier-step seed scored highest on the tail; q_mean sign-flips). Replace value-magnitude best-step selection with a **value-STATISTICS filter -- pin the step minimizing avg-Q + Q-variance over final iterations** (Kumar workflow), applied identically across seeds. kkanbu prefers this over corrected-Bellman-error ranking (the latter is only abstract-depth). Without this, any critic-knob sweep is uninterpretable -- this is the load-bearing item.
- **PRIMARY lever (kkanbu's lean): reward-SCALE (RS-LN).** A single multiplier on the reward signal (DISTINCT from the +10 sparse magnitude), exploiting the already-on `use_layer_norm=True`. Mechanism is monotone (larger scale + LN -> NTK-dissimilarity -> downward extrapolation of inflated OOD Q), and sparse-reward navigation (AntMaze) is the literature's biggest-win regime -- a tight analogy to this project's sparse +10 goal. Tested range c_reward 1->100 (up to 1000 on AntMaze); helps IQL specifically (the PA infeasible-action penalty does NOT help IQL, so reward-scale is the IQL lever). This is the cleanest B0-frozen single axis.
- **SECONDARY / follow-up lever: expectile tau.** The natural critic-conservatism knob, but kkanbu holds it back because it is NON-monotone: the B1 inflation signature pulls tau DOWN (tame over-optimistic Q) while batch-1's "milder conservatism helps OOD" pulls it UP. Save for a later batch once the checkpoint confound is dead; risk of overreading a single sweep. (PIQL's adaptive-tau would need a trainer mod -- out of single-axis scope.)
- **DESIGN CAUTION (kkanbu):** ensure the value-stability checkpoint filter and the reward-scale knob do not interact to re-confound the comparison step across seeds (reward-scale changes Q magnitudes, which the avg-Q filter reads -- normalize or hold the filter's criterion scale-invariant). Keep reward-scale strictly a multiplier, not a change to the +10 goal magnitude.
- **FALSIFIER to preserve (from B1 part 7):** a composite/tail lift is NOT enough -- the d=0.16 tail must RISE AND the mechanism must move: sub-1 path-stretch (local trapping) and ~86deg heading-misalignment must shrink in the rollouts. A number that moves without the trapping signature changing is another confound, not a result.
- **BEAT-BAR:** composite must clear the anchor CI upper 65.94 (not the 62.98 point estimate); weight is on 0.12/0.16, so report per-density tail, not just composite.
