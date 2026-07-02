# Websearch Report — Stream `offline_rl`, Batch 2

**Stream**: offline_rl
**Batch**: 2
**Total iterations**: 2
**Total WebSearch calls**: 6
**Total WebFetch calls**: 5
**Cap hit**: no (stopped early at ENOUGH)

## Search trace

### Turn 1
**Terms chosen** (and why): the two NEW B1-falsification mechanisms drove the terms
(IQL-vs-CQL / expectile / offline->online were settled in batch_1 and deliberately not
re-searched).
- "IQL AWR policy extraction overfitting validation loss diverges actor regularization offline RL" — directly probe the B1 actor val-loss divergence.
- "offline RL demonstration state observation augmentation noise injection improve generalization out of distribution" — slice-only data lever vs the freeze.
- "behavior cloning offline policy freezing oscillation action history commitment temporal smoothing" — the freeze/oscillation failure itself.

**Search resolution** → [see iteration_1.md](iteration_1.md)
- Term 1 key finding: AWR with a unimodal Gaussian overfits because a few high-advantage
  samples dominate; "validation MSE stays flat while only eval MSE improves" is a named
  OOD-rollout generalization gap (EXACTLY the B1 symptom). DDPG+BC > AWR in 15/16 settings;
  high-coverage data > high-optimality; OPEX/TTT test-time correction. [Park 2024]
  https://arxiv.org/html/2406.09329v2 ; [Frans blog] https://kvfrans.com/small-research-policy-extraction-in-on-iql/
- Term 2 key finding: GuDA augments expert demos via Translate/Rotate/Reflect/RelabelGoal
  to expand coverage and lift OOD generalization WITHOUT new expert data; constrained
  translation is the foundational win for navigation. [Corrado 2023] https://arxiv.org/html/2310.18247v3
- Term 3 key finding: residual-on-frozen-BC and CRR value-filtered BC are more stable
  extraction patterns than raw AWR. https://arxiv.org/pdf/2006.15134

### Turn 2
**Terms chosen** (and why): convert mechanisms into concrete IQL-compatible knobs +
the action-history/anti-oscillation lever.
- "advantage weighted regression temperature beta clipping overfitting small expert dataset offline RL actor dropout weight decay"
- "action history observation conditioning prevents oscillation indecision navigation policy memoryless symmetric obstacle"
- "offline reinforcement learning policy regularization wider network capacity overfitting LayerNorm dropout generalization"

**Search resolution** → [see iteration_2.md](iteration_2.md)
- Term 1 key finding: AWR β/temperature controls KL-to-behavior — high β suits expert
  data but over-weights few samples (overfits), so β must be paired with regularization,
  not pushed alone. https://www.emergentmind.com/topics/advantage-weighted-regression-awr
- Term 2 key finding: Policy-Inertia Controller (plug-in) kills same-input action-flip
  oscillation; navigation memory literature confirms memory-based > reactive (lower
  failure, faster). Corroborates the §13.6 action-history fix (k>0). https://arxiv.org/pdf/2103.02287 ; https://arxiv.org/pdf/2103.04351
- Term 3 key finding (the actionable centerpiece): for IQL the best ACTOR regularization
  is Dropout 0.1-0.2 + LayerNorm + L1/Elastic-Net weight decay (~+6%); dropout>0.3 hurts.
  Directly stabilizes B1's wide-core actor divergence, IQL-trainer-compatible, no
  value-side change. [Beeson 2024] https://arxiv.org/html/2409.07606v3

## Citations summary
- [Park et al. 2024] "Is Value Learning Really the Main Bottleneck in Offline RL?" — https://arxiv.org/html/2406.09329v2 — iter 1 (DDPG+BC>AWR; val-MSE-flat/eval-fails = OOD-rollout gap; OPEX/TTT; coverage>optimality)
- [Frans 2024] "Policy Extraction in IQL" (blog) — https://kvfrans.com/small-research-policy-extraction-in-on-iql/ — iter 1 (AWR Gaussian mean-matching overfits; DDPG-style alt)
- [Hansen-Estruch 2023] "IDQL" — https://arxiv.org/pdf/2304.10573 — iter 1 (expressive actor for multimodal implicit policy)
- [He 2024] "AlignIQL" — https://arxiv.org/pdf/2405.18187 — iter 1 (when AWR is a valid IQL extractor)
- [Corrado 2023] "Guided Data Augmentation (GuDA)" — https://arxiv.org/html/2310.18247v3 — iter 1 (translate/rotate/reflect demo augmentation, no new data)
- [Sinha 2021] "S4RL" (via K-mixup survey) — https://www.sciencedirect.com/science/article/abs/pii/S0957417423006383 — iter 1 (state augmentation regularizes offline RL)
- [PANI 2025] "Penalized Action Noise Injection" — https://arxiv.org/html/2507.02356v1 — iter 1 (action-noise broadens Q support, cuts OOD overestimation)
- [EDAS 2023] "Equivariant Data Augmentation" — https://arxiv.org/pdf/2309.07578 — iter 1
- [Residual Off-Policy RL 2025] — https://arxiv.org/pdf/2509.19301 — iter 1 (bounded residual on frozen BC)
- [Wang 2020] "Critic Regularized Regression (CRR)" — https://arxiv.org/pdf/2006.15134 — iter 1 (value-filtered BC, stabler than AWR)
- ["Necessity of Explicit BC in Offline RL" 2022] — https://arxiv.org/pdf/2206.00695 — iter 1
- [Beeson 2024] "The Role of DL Regularizations on Actors in Offline RL" — https://arxiv.org/html/2409.07606v3 — iter 2 (Dropout 0.1-0.2 + LayerNorm + L1/EN wd, +6% for IQL)
- [AWR survey, emergentmind] — https://www.emergentmind.com/topics/advantage-weighted-regression-awr — iter 2 (β/temperature KL strength; high-β for expert data)
- [Yue 2023] "Resolving Q-Value Divergence in Offline RL" — https://arxiv.org/pdf/2310.04411 — iter 2
- [Mitchell 2021] "MACAW (offline meta-RL w/ advantage weighting)" — https://proceedings.mlr.press/v139/mitchell21a/mitchell21a.pdf — iter 2
- [Liu 2021] "Policy Inertia Controller (PIC)" — https://arxiv.org/pdf/2103.02287 — iter 2 (anti-oscillation plug-in)
- [navigation state-rep/memory] — https://arxiv.org/pdf/2103.04351 — iter 2 (memory-based > reactive)
- [POMDP memoryless geometry] — https://arxiv.org/pdf/2110.07409 — iter 2 (memoryless sub-optimal under partial obs)
- [Sparse-Reg 2025] — https://arxiv.org/pdf/2506.17155 — iter 2 (sparsity vs overfitting in low-data offline RL)

## Dead ends
- "oscillation/commitment/temporal-smoothing" (iter 1 term 3) surfaced no direct
  navigation-freeze paper — resolved in iter 2 via the policy-inertia + memory-policy
  queries instead.
- Test-time policy improvement (OPEX/TTT) is promising but likely OUT of the §5 eval
  contract (modifies actions at eval using the value gradient) — flagged for the
  brainstormer as a watch-out, not a recommendation.

## For the brainstormer
- **The B1 actor divergence is a NAMED, fixable failure.** AWR + unimodal Gaussian
  over-weights a few high-advantage samples and overfits; (Park 2024) shows the
  "validation flat / eval fails" pattern IS an OOD-rollout generalization gap — the exact
  B1 signature — not a value-fit problem. So the stabilizer is on the ACTOR/extraction
  side.
- **Concrete, IQL-trainer-compatible actor stabilizer (primary lever):** add Dropout
  0.1-0.2 to the (512,256,128) actor, keep LayerNorm, add L1/elastic-net weight decay
  (~1e-4..1e-2), and/or lower the actor LR. (Beeson 2024: ~+6% for IQL actors; dropout
  >0.3 hurts.) This directly targets the wide-core val-loss divergence with NO value-side
  change — and pairs naturally with reverting expectile τ=0.8→0.7 to DISENTANGLE B1's two
  confounded changes, as B1 part-7 demands.
- **Within-constraint anti-FREEZE formulation lever (the §13.6-aligned move):** B1 ran
  k=0 (memoryless), yet the freeze is exactly the memoryless yaw-flip oscillation the
  project already solved with action history. Turning on action history (k∈{1,2,3} is a
  permitted §12.3 knob, sliced from the canonical bundle — no re-collection) and/or an
  inertia/commitment bias is externally corroborated (memory-based > reactive; policy
  inertia kills same-input flips). This is a data/formulation lever, not another
  value-side knob.
- **Slice-only DATA augmentation option (alternative anti-freeze lever):** GuDA-style
  translate/rotate/reflect of the existing expert demos (or S4RL/PANI state/action-noise)
  expands coverage to off-expert/recovery states the A*+Pure-Pursuit expert never
  demonstrates — compatible with "transform, don't re-collect." Higher-coverage data
  beats higher-optimality for OOD (Park 2024). Heavier to wire than action-history.
- **Confound discipline:** change the actor-stability lever AND at most one anti-freeze
  lever; do not stack expectile changes on top. Revert τ=0.7 to close the B1 width×τ
  confound. The bar remains the 62.98 anchor (CI upper 65.94); the OOD tail
  (0.08/0.12/0.16) is where any real gain must show.
- **Watch-out:** test-time action correction (OPEX/TTT) and DDPG+BC are the strongest
  field fixes but (a) DDPG+BC has no wired trainer (only IQL/CQL — §12.3) and (b)
  test-time correction likely violates the §5 eval contract — note, don't bank on them.
