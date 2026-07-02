# Websearch Report — Stream `offline_rl`, Batch 3

**Stream**: offline_rl
**Batch**: 3
**Total iterations**: 2 (both SELF-DIRECTED — kkanbu unreachable, see below)
**Total WebSearch calls**: 5
**Total WebFetch calls**: 2 (1 success — ADAC PDF; 1 failed render — AWR PDF binary, recovered from WebSearch summary)
**Cap hit**: no (2 iterations; 5-iteration cap not reached)

## kkanbu reachability gap (TOP MATTER — read first)
kkanbu's session-writing path (`mcp__kkanbu__kkanbu_answer`) FAILED on all 3 attempts
this invocation with `Error executing tool kkanbu_answer: locking protocol` — a stale
NFS write-lock on the shared `scientist` profile DB. The read path
(`kkanbu_of_who list`) succeeded and confirmed `active_user = scientist`. I did NOT
remove the shm/wal (documented recovery) because this is a SHARED DB in an active
multi-agent session — surgery risked breaking kkanbu for other agents holding the lock.
Per the team-lead override of ADR 0007, I proceeded with self-directed searches drawn
from the B2 card's part-7 B3 direction and did NOT write `state/blocked.md` or
hard-fail. **No kkanbu term-selection or ENOUGH signal was obtained; all search terms
were derived by the websearcher from the B2 mechanism-analyzer's recommendation.**

## Conversation trace with kkanbu

### Turn 1 — (kkanbu unreachable; terms self-directed)
**kkanbu asked for**: N/A — `locking protocol` error ×3. Terms below taken from B2 part-7.
**Search resolution**:
- "IQL expectile / AWR temperature — policy-extraction sharpness" → [iteration_1.md](iteration_1.md)
  - Key finding: IQL exposes TWO selectivity knobs — value-side expectile τ and policy-extraction inverse-temperature β; β (small=BC, large=Q-greedy) is the more direct "commitment selectivity" dial. [cite: https://arxiv.org/pdf/1910.00177 ; https://offline-rl-neurips.github.io/2021/pdf/24.pdf]
- "matched-step model selection / value-magnitude" → [iteration_1.md](iteration_1.md)
  - Key finding: value at few steps has small magnitude → small Bellman error → known OMS bias in step selection; restrict candidates to final stage (IBES). Grounds B2's step-confound. [cite: https://pmc.ncbi.nlm.nih.gov/articles/PMC9190764/]
- "state-conditioned adaptive conservatism" → [iteration_1.md](iteration_1.md)
  - Key finding: ADAC applies per-STATE advantage-based conservatism — strict where in-dist actions clearly advantageous, relaxed under low/uncertain advantage to escape local optima; navigation-tested. The exact "open-corridor vs clutter" separation B3 wants. [cite: https://arxiv.org/pdf/2505.05126]

### Turn 2 — (kkanbu still unreachable; terms self-directed to deepen)
**kkanbu asked for**: N/A. Terms deepen the falls/over-commitment axis and the Bellman-error model-selection axis.
**Search resolution**:
- "AWR β too high — overcommit / aggressive actions" → [iteration_2.md](iteration_2.md)
  - Key finding: β too high → value-greedy over-commitment to inaccurately-valued OOD actions (the rising-falls/extreme-sample signature); both extremes hurt → interior optimum, NOT monotone. [cite: https://www.emergentmind.com/topics/advantage-weighted-regression-awr]
- "Bellman-error model selection at final training stage" → [iteration_2.md](iteration_2.md)
  - Key finding: Revisiting-Bellman-Errors (ICML 2023) explains/corrects MSBE-based step selection; formal grounding for B3's fixed-step protocol. [cite: https://arxiv.org/abs/2302.00141]

## Citations summary
- [Peng et al. 2019] "Advantage-Weighted Regression: Simple and Scalable Off-Policy RL" — https://arxiv.org/pdf/1910.00177 — iter 1 (term 1), iter 2 (term 1)
- [Kostrikov et al. 2021] "Offline RL with Implicit Q-Learning" (NeurIPS workshop ver.) — https://offline-rl-neurips.github.io/2021/pdf/24.pdf — iter 1 (term 1)
- [Prudencio et al. 2022] "A Survey on Offline RL: Taxonomy, Review, Open Problems" — https://arxiv.org/pdf/2203.01387 — iter 1 (term 1)
- [FAWAC] "Feasibility-Informed Advantage Weighted Regression" — https://dr.lib.iastate.edu/server/api/core/bitstreams/1a5791a4-3d9b-463a-a13d-83e140c1966d/content — iter 1 (term 1)
- [Tang & Wiens 2021] "Model Selection for Offline RL: Practical Considerations for Healthcare" — https://proceedings.mlr.press/v149/tang21a/tang21a.pdf ; https://pmc.ncbi.nlm.nih.gov/articles/PMC9190764/ — iter 1 (term 2)
- [Nie et al. 2023] "When is Offline Policy Selection Sample Efficient?" — https://arxiv.org/html/2312.02355 — iter 1 (term 2)
- [Zhao et al. 2025] "Taming OOD Actions for Offline RL: An Advantage-Based Approach (ADAC)" — https://arxiv.org/pdf/2505.05126 — iter 1 (term 3) [WebFetch deep-dive]
- [OSCAR] "OOD State-Conservative Offline RL" — https://www.sciopen.com/article/10.26599/AIR.2023.9150020 — iter 1 (term 3)
- [Lyu et al. 2022] "Mildly Conservative Q-Learning (MCQ)" — https://openreview.net/pdf?id=VYYf6S67pQc — iter 1 (term 3)
- [emergentmind] "Advantage-Weighted Regression (AWR)" topic page — https://www.emergentmind.com/topics/advantage-weighted-regression-awr — iter 2 (term 1)
- [emergentmind] "Implicit Q-Learning in Offline RL" topic page — https://www.emergentmind.com/topics/implicit-q-learning-iql — iter 2 (term 1)
- [Mitchell et al. 2021] "Offline Meta-RL with Advantage Weighting (MACAW)" — https://proceedings.mlr.press/v139/mitchell21a/mitchell21a.pdf — iter 2 (term 1)
- [Zitovsky, Tang & Wiens 2023, ICML] "Revisiting Bellman Errors for Offline Model Selection" — https://arxiv.org/abs/2302.00141 ; https://openreview.net/pdf?id=_E_jBSurND — iter 2 (term 2)
- [Lee et al. 2022] "Oracle Inequalities for Model Selection in Offline RL (ModBE)" — https://arxiv.org/pdf/2211.02016 — iter 2 (term 2)

## Dead ends
- WebFetch on https://arxiv.org/pdf/1910.00177 (AWR) → returned corrupted/binary PDF stream, unrenderable; recovered the β-mechanism from the WebSearch summary instead (not a true dead end).
- kkanbu `kkanbu_answer` → `locking protocol` ×3 (shared-DB NFS write-lock); no term-direction obtained — handled per team-lead override (proceed + note gap).

## For the brainstormer
- **The B3 lever splits into TWO distinct IQL knobs, and the literature says it matters which.** "Commitment selectivity" maps most directly to the **AWR policy-extraction inverse-temperature β** (small=BC/hesitant, large=Q-greedy/committed), NOT to the value-side **expectile τ** (which shapes value optimism + OOD-amplification suppression). B2 part-7 said "expectile (or AWR temperature)" — recommend the brainstormer pick ONE deliberately: β is the cleaner single-axis "selectivity vs B2's reward-scale magnitude" contrast; τ is the value-side conservatism dial. Sweeping both = two axes (violates single-axis discipline).
- **Expect an INTERIOR optimum, not "sharper is better."** AWR theory: too-low β → BC-like hesitation/trapping (B2's c1 indecision); too-high β → value-greedy over-commitment to inaccurately-valued OOD actions → the rising-falls / extreme-sample signature B2 already saw at c100. So the two-sided falsifier in B2 part-7 (success up WITHOUT collisions/falls climbing) is well-motivated — and the brainstormer should bracket the sweep around the default (τ=0.7, β/temp=3.0) with at least one value each side.
- **A per-STATE advantage-conditioned route exists if a global knob can't separate rescue from ruin.** ADAC (arXiv 2505.05126) does exactly the geometry-conditioned thing B2's open question asks: tighten conservatism where in-distribution actions are clearly advantageous, relax it where advantage is low/uncertain — navigation-tested, escapes local optima under limited coverage. If a plain τ/β sweep shows the commitment-vs-collision tradeoff is geometry-locked (global gain can't tell open corridor from clutter), ADAC-style state-adaptive weighting is the next-batch escalation. (NOTE: ADAC is a trainer modification → out of single-axis scope for B3 itself, but the right pointer for B4 if B3 confirms the tradeoff is global.)
- **The fixed-step (200k) protocol is standard-aligned, not a hack.** Offline model-selection literature (Tang & Wiens 2021; Zitovsky/Tang & Wiens ICML 2023) confirms value-magnitude-sensitive step selectors are biased (small-step value → small magnitude → small Bellman error), exactly B2's confound. B3 should hold the step fixed across arms; this is the recognized correction.
- **Cheap companion (no new training), per B2 part-6 decisive open item:** re-eval the EXISTING c1/c10/c100 checkpoints at a fixed 200k step to settle whether c100's gain was reward-scale or just-more-training. Worth pairing with the τ/β sweep so B3 retires the B2 step-confound in the same batch.
- **Caveat to carry forward:** kkanbu did NOT vet this direction this batch (DB locked). The above is the websearcher's synthesis of the B2 mechanism-analyzer's own part-7 recommendation + field literature; the brainstormer should treat the τ-vs-β choice as the open design decision kkanbu would normally arbitrate.
