# Websearch Report — Stream `d11`, Batch 1

**Stream**: d11
**Batch**: 1
**Total iterations**: 2
**Total WebSearch calls**: 3
**Total WebFetch calls**: 4 attempted / 0 returned content (WebFetch unavailable this run — context-mode redirect; WebSearch summaries only)
**Cap hit**: no
**kkanbu unreachable events**: 0

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (and chose tuning target = pure_rl / PPO):
- "PPO entropy coefficient regularization out-of-distribution generalization RL"
- "weight decay vs dropout generalization gap deep RL policy"
- "learning rate schedule warmup flat minima generalization robustness RL"

**Search resolution** -> see [iteration_1.md](iteration_1.md)
- Entropy -> Key finding: EPO holds OOD success >0.6 vs baseline PPO <0.4 via variance/oscillation reduction. [cite: https://arxiv.org/html/2509.22576v2]
- Weight decay/dropout -> Key finding: best L2 w=1e-4 > dropout p=0.1; dropout can prematurely end PPO episodes (use SNI). [cite: https://arxiv.org/pdf/1812.02341 ; https://arxiv.org/pdf/1910.12911]
- LR/warmup -> Key finding: large post-warmup LR -> flatter, perturbation-robust minima; warmup robustifies LR choice. [cite: https://arxiv.org/abs/2406.09405]

### Turn 2
**kkanbu replied ENOUGH** -> see [iteration_2.md](iteration_2.md). Decision: vary the
PPO entropy coefficient first (fixed ~1e-3 control point, direction = more
regularization); hold schedule/adaptive for next slot; dropout excluded (PPO
confound); L2 and LR-schedule are later batches (less clean attribution).

## Citations summary
- [Xu et al. 2025] "EPO: Entropy-regularized Policy Optimization for LLM Agents RL" — https://arxiv.org/html/2509.22576v2 — used in: iteration_1 Term 1
- [Cobbe et al. 2019] "Quantifying Generalization in Reinforcement Learning" — https://arxiv.org/pdf/1812.02341 — used in: iteration_1 Term 2
- [Igl et al. 2019] "Generalization in RL with Selective Noise Injection and Information Bottleneck" (NeurIPS) — https://arxiv.org/pdf/1910.12911 — used in: iteration_1 Term 2
- [arXiv 2406.09405] "Why Warmup the Learning Rate? Underlying Mechanisms and Improvements" — https://arxiv.org/abs/2406.09405 — used in: iteration_1 Term 3
- [arXiv 2510.03164] "Why Do We Need Warm-up? A Theoretical Perspective" — https://arxiv.org/html/2510.03164v1 — used in: iteration_1 Term 3
- [Milvus] entropy-regularization quick reference — https://milvus.io/ai-quick-reference/how-does-entropy-regularization-improve-exploration — used in: iteration_1 Term 1

## Dead ends
- WebFetch deepening (4 attempts) -> unavailable: harness redirects WebFetch to a
  context-mode plugin not reachable from this subagent. Mitigated by relying on
  WebSearch result summaries with verified URLs (no deep quotes claimed, no fabrication).

## For the brainstormer
- **Target paradigm**: `pure_rl` (PPO), anchor composite 83.00 (single-seed,
  `state/anchors/pure_rl.json`). Diverges from d10's expected `privileged_rl` target —
  satisfies the broaden-coverage preference.
- **Batch-1 slot (kkanbu's pick)**: single-knob isolation — RAISE the PPO **entropy
  coefficient** from a clean ~1e-3 control point, direction = more entropy
  regularization vs the naive baseline. Standard PPO optimizer knob, NOT a new loss
  term -> legal under "tuning by negation" (§5, §12.7).
- **Mechanistic rationale**: EPO evidence ties the entropy term's benefit to variance
  reduction / oscillation elimination — exactly where PPO collapses OOD. Aligns with
  pure_rl's anomalous non-monotonic curve (d0.16=73 > d0.12=69) that motivated the pick.
- **Hold for later slots; do NOT confound batch-1**: entropy schedule/adaptive coeff
  (don't co-vary magnitude and schedule in one batch); L2 weight decay ~1e-4; LR
  warmup / flat-minima schedule (global optimization-trajectory change -> weaker
  single-cause attribution).
- **Excluded**: dropout — Igl et al. show stochastic-regularizer noise can prematurely
  end PPO episodes, confounding the signal; use SNI only if dropout is ever revisited.
- **Methodology caution from kkanbu**: frame batch-1 as an isolation experiment with
  many comparable trials to denoise run-to-run luck — not a verdict that entropy is
  "the" answer. Reinforces §2 determinism floor + §4.4 multi-seed before any sub-2pp claim.
