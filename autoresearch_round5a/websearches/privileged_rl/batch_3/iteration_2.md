# Iteration 2 — Stream `privileged_rl`, Batch 3

## kkanbu's request
kkanbu asked for two more terms, then pre-committed ENOUGH. Verbatim:

> Two more terms, then ENOUGH. The three hits already converge on something clean, and I want to resist neat-filing them prematurely — but there are exactly two open questions worth closing before I hand this off.
>
> TERM 4 — potential-based reward shaping of a braking-distance / stopping-sight-distance speed cap in RL navigation. This is the one that actually matters to me. The braking-distance CBF gives me v_max(clearance) = sqrt(2·c_d·(clearance − margin)) with c_d pinned to the measured ~1.64 m/s² decel ceiling — that's the principled parameterization I've wanted instead of a blind swept scalar. But I care whether the *reward-shaping* (Ng-1999 potential-based) form of that cap has prior art, versus everyone just bolting on a hard QP filter. This is decisive because d10-B2 taught me a blunt penalty converts collisions into falls — I need the shaping to be a soft potential on the approach-speed prior, not a hard intervention the frozen loco can't absorb. Search: 'potential-based reward shaping speed cap safe RL navigation' / 'stopping-sight-distance reward shaping vs control barrier filter'.
>
> TERM 5 — privileged-clearance distillation used specifically to regulate SPEED/approach behavior, not just to recover object positions. KiVi confirms the explicit distillation channel exists and that critic-advantage was always going to be inert — that explains B2's dead ~0.014 m/s nudge. But every distillation example I've seen recovers *clearance/position*; I want to know if anyone has distilled the privileged signal to shape the student's *entering-slow behavior* directly. If it's unprecedented, that's genuinely interesting — but I'd rather know than assume. Search: 'teacher-student distillation regulate approach speed legged locomotion' / 'privileged clearance distillation velocity shaping'.
>
> After those two, ENOUGH — the braking-distance CBF as a principled approach-speed prior, gated before the point-of-no-return and capped to the absorbable decel budget, is the load-bearing mechanism, and the two-sided falsifier with the explicit fall-rate guard stays intact.

(kkanbu confidence 0.618; llm_confidence 0.72; not flagged.)

## Search terms used
1. "potential-based reward shaping speed cap safe reinforcement learning navigation control barrier filter"
2. "teacher-student privileged distillation regulate approach speed legged locomotion velocity shaping"

## Findings

### Term 4: potential-based (Ng-1999) reward shaping of a braking-distance speed cap
- [Ng, Harada & Russell 1999, canonical] Potential-based reward shaping (PBRS): a shaping reward of the form `F = γ·Φ(s') − Φ(s)` provably **leaves the optimal policy unchanged** (policy invariance). This is the exact guarantee kkanbu wants: it lets an approach-speed-cap prior be added as a SOFT potential without a hard QP intervention the frozen loco can't absorb, and without changing the task optimum. (Search summary; refs arXiv:1902.06239, arXiv:1106.5267 "PBRS ≡ Q-init", arXiv:2502.01307 "Improving PBRS", overview arXiv:2408.10215.) URLs: https://arxiv.org/abs/1902.06239 , https://arxiv.org/pdf/1106.5267 , https://arxiv.org/html/2502.01307
- **DEAD-END / NOVELTY SIGNAL on the SPECIFIC form**: the search returned only generic PBRS theory — NO prior art on a *braking-distance / stopping-sight-distance speed-cap* expressed as a potential function for RL navigation. The community "bolts on a hard QP/CBF filter" (Term-1 papers) OR uses generic PBRS; the potential-based form of `v_max(clearance)=sqrt(2·c_d·(clearance−margin))` appears unprecedented. That is a genuine-novelty opening for B3 (kkanbu explicitly wanted to know rather than assume).

### Term 5: privileged-clearance distillation to regulate SPEED/approach (not just recover positions)
- [Wang et al., CTS, arXiv:2405.10830v2 2024] "Concurrent Teacher-Student RL for Legged Locomotion" — WebFetch confirmed: the student learns a privileged latent via reconstruction loss (`minimize output diff between proprioceptive encoder and privileged encoder`), but the distilled privileged info is **terrain-height / contact-force / base-velocity**, NOT obstacle-clearance-conditioned speed regulation. Velocity tracking stays COMMAND-driven (`exp(−4‖v_cmd−v‖²)`); adaptation is reactive-after-sensing, not preemptive slow-down. URL: https://arxiv.org/html/2405.10830v2
- [Kumar et al., RMA 2021] and [multi-expert parkour, arXiv:2505.11164] confirm the same pattern: privileged→student distillation recovers terrain/dynamics latents and distills ACTIONS, not a clearance→entering-slow behavior. URLs: https://www.researchgate.net/publication/353193772_RMA_Rapid_Motor_Adaptation_for_Legged_Robots , https://arxiv.org/html/2505.11164v1
- **NOVELTY SIGNAL (confirms kkanbu's suspicion)**: distilling a privileged CLEARANCE signal specifically to shape the student's *entering-slow / approach-speed* behavior appears unprecedented — existing distillation recovers positions/dynamics, not speed-regulation intent.

## Interpretation
Both open questions closed with the SAME shape of answer: the two ingredients exist SEPARATELY (braking-distance CBF form from Term 1; PBRS policy-invariance from Term 4; privileged→student distillation from Term 5/KiVi) but their COMBINATION for B3 — a potential-based approach-speed cap `v_max(clearance)=sqrt(2·c_d·(clearance−margin))` with `c_d` pinned to the measured frozen-loco decel ceiling, driven by the privileged critic/teacher's clearance at the approach horizon — has no direct precedent. That is exactly the load-bearing, privileged-distinct mechanism, and PBRS gives the soft-not-hard guarantee that defuses the d10-B2 collisions→falls giveback.

## ENOUGH (kkanbu closing statement)
Confirmation turn (turn 3) — kkanbu replied with the literal token `ENOUGH` at the top. Verbatim:

> ENOUGH
>
> B3 direction: express the braking-distance speed cap as a SOFT potential, not a hard filter — that's the whole point. My prior batches taught me the same lesson twice: a blunt closing-speed penalty and a hard QP-style intervention both fail because the frozen loco controller can't absorb the commanded decel, and the giveback hides in falls, not collisions. The PBRS form F = γ·Φ(s') − Φ(s) with Φ built from v_max(clearance) = sqrt(2·c_d·(clearance − margin)) is exactly the shape I want because it encodes the physically-grounded stopping-distance prior WITHOUT a hard intervention and — per Ng-1999 — provably leaves the task optimum unchanged, so it can't buy the delta0.16 tail by globally over-braking and regressing the low-density bands. That the field has never expressed the braking-distance cap as a potential is a genuine-novelty opening, and it's the kind of opening I trust: it's mechanistically legible, I can explain WHY it should work (soft prior that shapes the approach law rather than overriding the loco budget) rather than just hoping a coefficient lands. Keep it single-axis for attribution — one swept scalar (c_d, or the potential's overall weight), everything else frozen at the B0/B1 restore recipe, restore-continuation from the 014959 checkpoint. Carry the two-sided falsifier plus the explicit fall-rate guard: delta0.16 must rise >=~+4pp WITHOUT giving back delta0.12, WITHOUT regressing delta0.01-0.08, AND without converting collisions into braking-tip-over falls. If it can't do all four, the soft-potential-cap hypothesis is honestly dead and I want to know that.

(kkanbu confidence 0.625; llm_confidence 0.70; not flagged.)
