# Iteration 1 — Stream `d08`, Batch 1

> NOTE: A prior dispatch of this brainstormer could not reach the kkanbu MCP
> (tools absent from that subagent's tool context). This is the RE-FIRE with
> kkanbu access; the consult below SUCCEEDED on turn 1. The blocked record from
> the prior dispatch is superseded by this file.

## Prompt to kkanbu (verbatim)

> ## Context: summary_so_far.md (verbatim)
>
> [full contents of autoresearch_round5a/brainstormer/d08/batch_1/summary_so_far.md, sent verbatim — sections 1-6]
>
> ## program.md §5 immutables block (your proposal MUST respect these)
>
> Your proposal MUST respect these program.md §5 immutables. Do not design an experiment that varies any of them:
> 1. Perception: LIDAR only — no depth, camera, or RGB features. (§5 "Perception modality")
> 2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it. (§5 "Locomotion layer")
> 3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic. (§5 "Environment fundamentals")
> 4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies. (§5 "Evaluation pipeline")
> 5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up. (§5 "Training data scale")
> 6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free. (§5 "Network hidden sizes")
> 7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant. (§5 "Env")
> 8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted. (§5 "Training distribution is fixed throughout training")
>
> ## Question (d08 / d09 tailored — totally-new-idea, anchorless)
>
> Propose one experiment for a totally new idea outside the 5 paradigm streams. Your websearch consult already committed the territory: a contrastive density-invariance auxiliary loss ("mechanism A") wrapping the frozen (512,256,128) core, with mechanism B (KDE-reweighting) deferred. For the d08 batch-1 slot, return: category, motivation, concrete config (what auxiliary head/loss, exactly what gets decimated/duplicated to form the positive view given forest density = obstacle COUNT not raw points, where the loss attaches so the core MLP stays immutable, which training paradigm it rides on, and what the LIDAR-Attention comparison arm is), expected outcome (which metric should move, by how much, why), expected_falsification (one sentence: "Hypothesis H about stream d08 is FALSIFIED if metric M does not move by Δ" — for d08 this clause IS the bar since the slot is anchorless). Single-seed feasibility is acceptable (program.md §12.6 / §4.4). anchor_reference is null (anchorless by construction, ADR 0009). If no compelling proposal exists, say so explicitly and propose skipped with reason.

## kkanbu response (verbatim)

Category: contrastive density-invariance auxiliary (mechanism A), anchorless d08.

Motivation: This is exactly the lever I care about — inducing the invariant by training objective rather than by data coverage. I train at δ=0.04 and the real test is the OOD tail, so the whole point is to bake density-invariance into the representation so it holds when the world gets denser, NOT to let the network memorize a union of densities it happened to see. The contrastive loss is the cheapest route I can think of to that invariant: it needs no curriculum, no distribution shift, just augmentation of the single fixed scene. And it keeps the core MLP bit-for-bit immutable, which is precisely the discipline I want.

Concrete config: Positives = the SAME δ=0.04 scene paired with a count-perturbed view of itself. Since forest density is obstacle COUNT, the perturbation must operate at the obstacle level, not on a raw point cloud — decimate/duplicate obstacles by a random drop/add fraction (say uniform in [0, 0.5]) and then RE-RAYCAST the LIDAR through the physics, so the positive is a physically-consistent observation of a count-perturbed but semantically-identical scene. I'd avoid hacking the beam returns directly, because that risks teaching invariance to an artifact the raycaster would never actually produce. Negatives = views from other scenes in the batch (InfoNCE). The contrastive head is a small projection MLP that lives in an auxiliary module ABOVE the frozen (512,256,128) core — it reads the 128-d core embedding (or a tap of it) and projects to the contrastive space; gradients flow into the projection head and into whatever encoder feeds the core, but the core widths and the locomotion checkpoint are untouched. It rides on the LIDAR-Attention BC/PIL-control student. The comparison arm is the IDENTICAL LIDAR-Attention student, same training paradigm, same query coverage, MINUS the auxiliary loss — single-axis toggle.

Expected outcome: The OOD-weighted six-density composite should move. LIDAR-Attention is the strongest baseline at narrow gaps precisely because it leans on a learned bias rather than structural invariance, so my prediction is the contrastive auxiliary buys its margin on the heavy-weighted dense tail (δ→0.16), where the learned bias decays. I'd expect a meaningful composite gain over the no-aux arm, concentrated in the OOD bins, not in the in-distribution δ=0.04 bin. If the gain shows up only in-distribution, that's not invariance — that's the failure I'm controlling against.

Expected_falsification: Hypothesis H — that a contrastive count-perturbation invariance auxiliary induces genuine density-invariance — is FALSIFIED if the OOD-weighted six-density composite does not improve over the matched LIDAR-Attention no-auxiliary baseline by at least Δ (CI excluding zero) on seed-1, with the gain located in the OOD-weighted bins rather than the δ=0.04 bin.

One caution I'll flag against myself: I have an Occam instinct to over-read a single clean result, so seed-1 sufficing to FALSIFY is fine — a flat result kills it cleanly — but I'd want seeds 2+3 before I'd let myself believe a positive. Single-seed is acceptable to drop the hypothesis, not to crown it.

## Immutables self-check (run on returned config; positive evidence per item)
1. LIDAR only: positive view is re-raycast LIDAR through physics, head reads the LIDAR-fed 128-d core embedding; no depth/camera/RGB — OK
2. Locomotion frozen: config states the locomotion checkpoint is untouched, no gradients into it — OK
3. Env fundamentals fixed: count-perturbation builds a paired contrastive view of a COPIED scene; the env's Poisson obstacle-generation + physics are unchanged; training rollouts stay δ=0.04 — OK
4. Eval pipeline fixed: scored on the standard six-density sweep + fixed composite; unchanged — OK
5. Training-data scale fixed: rides existing ~10k demos; augmentation makes paired views, not a 10× scale-up — OK
6. Core MLP (512,256,128) immutable: contrastive head lives ABOVE the frozen core, reads the 128-d embedding, "core widths untouched" — OK
7. Env = V5: rides a LIDAR-Attention V5 student; no env variant — OK
8. No curriculum: trains at fixed δ=0.04; the drop/add fraction uniform[0,0.5] forms contrastive PAIRS, not a density schedule across training steps ("augmentation of the single fixed scene, not a training-distribution shift") — OK
ALL 8 CLEAR → break the §4.4 loop.

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none existed)
- Extra context kkanbu requested: none
- kkanbu unreachable: no (this re-fire reached kkanbu; consult succeeded turn 1)
