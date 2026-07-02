# Brainstormer Report — Stream `d08`, Batch 1

**Stream**: d08 (new / totally-new-idea — ANCHORLESS)
**Batch**: 1
**Total iterations**: 1 (kkanbu returned a complete structured slot on turn 1; immutables self-check passed → loop broken)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none existed)
**kkanbu unreachable events**: 0 in this re-fire (a prior dispatch was tool-grant-blocked; resolved by this re-launch with kkanbu MCP access)

## Slot
- **Category**: contrastive density-invariance auxiliary (mechanism A), anchorless d08.
- **Motivation** (kkanbu, verbatim): "inducing the invariant by training objective rather than by data coverage. I train at δ=0.04 and the real test is the OOD tail, so the whole point is to bake density-invariance into the representation so it holds when the world gets denser, NOT to let the network memorize a union of densities it happened to see. The contrastive loss is the cheapest route I can think of to that invariant: it needs no curriculum, no distribution shift, just augmentation of the single fixed scene. And it keeps the core MLP bit-for-bit immutable."
- **Concrete config** (kkanbu, verbatim): "Positives = the SAME δ=0.04 scene paired with a count-perturbed view of itself. Since forest density is obstacle COUNT, the perturbation must operate at the obstacle level, not on a raw point cloud — decimate/duplicate obstacles by a random drop/add fraction (say uniform in [0, 0.5]) and then RE-RAYCAST the LIDAR through the physics, so the positive is a physically-consistent observation of a count-perturbed but semantically-identical scene. I'd avoid hacking the beam returns directly... Negatives = views from other scenes in the batch (InfoNCE). The contrastive head is a small projection MLP that lives in an auxiliary module ABOVE the frozen (512,256,128) core — it reads the 128-d core embedding (or a tap of it) and projects to the contrastive space; gradients flow into the projection head and into whatever encoder feeds the core, but the core widths and the locomotion checkpoint are untouched. It rides on the LIDAR-Attention BC/PIL-control student. The comparison arm is the IDENTICAL LIDAR-Attention student, same training paradigm, same query coverage, MINUS the auxiliary loss — single-axis toggle."
- **Expected outcome** (kkanbu, verbatim): "The OOD-weighted six-density composite should move. LIDAR-Attention is the strongest baseline at narrow gaps precisely because it leans on a learned bias rather than structural invariance, so my prediction is the contrastive auxiliary buys its margin on the heavy-weighted dense tail (δ→0.16), where the learned bias decays. I'd expect a meaningful composite gain over the no-aux arm, concentrated in the OOD bins, not in the in-distribution δ=0.04 bin. If the gain shows up only in-distribution, that's not invariance — that's the failure I'm controlling against."
- **Expected falsification** (kkanbu, verbatim): "Hypothesis H — that a contrastive count-perturbation invariance auxiliary induces genuine density-invariance — is FALSIFIED if the OOD-weighted six-density composite does not improve over the matched LIDAR-Attention no-auxiliary baseline by at least Δ (CI excluding zero) on seed-1, with the gain located in the OOD-weighted bins rather than the δ=0.04 bin." (Δ left symbolic by kkanbu; the operative condition is CI-excluding-zero with the gain located in the OOD bins. Single-seed is acceptable to FALSIFY but not to crown — kkanbu wants seeds 2+3 before believing a positive.)
- **Immutables self-check**: pass — all 8 §5 immutables respected with positive evidence (see iteration_1.md §"Immutables self-check"): (1) LIDAR-only re-raycast view; (2) locomotion checkpoint untouched; (3) env Poisson obstacle-generation + physics unchanged, training rollouts stay δ=0.04 — the count-perturbation only builds a paired contrastive view of a COPIED scene; (4) standard six-density sweep + fixed composite; (5) rides existing ~10k demos, augmentation makes paired views not a 10× scale-up; (6) contrastive head lives ABOVE the frozen (512,256,128) core, core widths untouched; (7) LIDAR-Attention V5 student, no env variant; (8) fixed δ=0.04 training — the uniform[0,0.5] drop/add forms contrastive PAIRS, not a density schedule across training steps.
- **Anchor reference**: `null` (anchorless by construction — d08 stream-class policy, ADR 0009 / program.md §12.6).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d08 has no prior batch) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | contrastive density-invariance auxiliary (mechanism A) | InfoNCE contrastive aux above the frozen (512,256,128) core on a LIDAR-Attention BC student; positives = re-raycast LIDAR of a count-perturbed (uniform[0,0.5] obstacle drop/add) copy of the SAME δ=0.04 scene; falsifier = vs matched no-aux LIDAR-Attention arm on the OOD-weighted six-density composite | filled |
