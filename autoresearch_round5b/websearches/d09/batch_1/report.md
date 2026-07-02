# Websearch Report — Stream `d09` (totally-new, anchorless), Batch 1
(Persisted by orchestrator from websearcher inline return; native Write blocked.)

**Iterations**: 3 | **WebSearch calls**: 9 | **Cap hit**: no
d09 anchorless (anchor_reference=null); bar = expected_falsification. No batch-0. Deliberately distinct from d08's likely WM/transformer framings.

## Framing
Central question (§13.1): why do LIDAR-only policies generalize across obstacle density? Train δ=0.04, score 6-density OOD-weighted. Immutables: LIDAR-only (64 beam), frozen loco, V5, core MLP (512,256,128) fixed but aux modules free, training distribution fixed at δ=0.04 (no curriculum, no density domain-randomization of the ENV), ~10k demos, immutable eval pipeline. §12.8 treats PointNet/CNN/Attention as routine — a bare encoder swap is NOT by itself "totally new."

## For the brainstormer
- **Recommended d09 direction (distinct from d08): a "density-invariance regularization" paradigm.** Train at δ=0.04 but apply on-the-fly **LIDAR-observation augmentation simulating other densities** (beam dropout/resampling à la Random-Beams/Learnable-Point-Drop + range jitter) + an **explicit invariance/consistency loss** (DrAC/SVEA-style) so policy features/outputs stay stable across density-shifted views. Hypothesis: density-invariant features → better OOD survival δ≥0.08. Best-supported, on-target novel mechanism for the central question.
- **Load-bearing design point**: frame augmentation as an OBSERVATION-space regularizer (input noise + consistency), NOT environment density domain-randomization. Obstacle generation/room/reward/goal all stay fixed at δ=0.04 → §5 "fixed distribution / no curriculum" honored. DrAC/SVEA/Density-Resampling are precedent that this is regularization, not a distribution change. Word the card to make this explicit (most contestable point).
- Lives entirely around the immutable core (invariance loss = aux term; density encoder = aux head).
- Paradigm-agnostic = high transfer value: DrAC/RAD PPO-native, consistency loss ports to BC/IQL → positive/null result transfers (the §1 goal).
- Alternatives as comparison arms (not headline): (a) PointNet/Deep-Sets count-invariant set encoder = invariance by construction but a §12.8 routine knob; (b) test-time adaptation (ILA/Density-Resampling-TTA/TARL) — strongly OOD-targeted, outside WM/transformer, but borderline vs immutable eval pipeline; better batch-2 stretch.
- Falsification handle: "density-invariance regularization yields no composite gain over un-augmented baseline at OOD (δ≥0.08) beyond ±0.3pp floor." Clean single-seed kill per §4.4 paradigm-discovery clause.

## Citations
- DDFE single-source-multi-density — https://arxiv.org/abs/2312.12098 (code: github.com/dgist-cvlab/MultiDensityDG)
- Density-Resampling DG 3D detection — https://arxiv.org/abs/2311.10845
- InvariantOODG — https://arxiv.org/abs/2401.03765
- Invariance Through Latent Alignment (ILA) — https://arxiv.org/abs/2112.08526
- DrAC (auto data aug for RL generalization) — https://arxiv.org/pdf/2006.12862
- Learning Obstacle Representations (PointNet) — https://arxiv.org/pdf/2008.11174
- Permutation Invariant NNs multi-entity — https://arxiv.org/pdf/2402.18345
- Rethinking Data Aug Robust LiDAR (Random-Beams/Learnable Point Drop) — https://arxiv.org/html/2407.02286v2
- TARL test-time adapted RL — https://icml.cc/virtual/2025/poster/44941
