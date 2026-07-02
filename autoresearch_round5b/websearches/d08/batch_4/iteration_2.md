# Iteration 2 — Stream `d08`, Batch 4 (FINAL)

## Search rationale
Iteration 1 secured three global-content-independent mixer families (FNet, gMLP,
GFNet) and a sharp two-sided prior (gMLP needs tiny attention on RELATIONAL
tasks). Iteration 2 closes the remaining two candidate designs named in the task
framing — (a) FiLM-style global-pool-and-broadcast / squeeze-excitation, and (b)
dilated full-ring CNN — and seeks DIRECT evidence on the load-bearing axis: does
STATIC global mixing generalize OOD as well as content-based attention, or is
input-dependent weighting specifically what survives distribution shift (here:
unseen clutter density)? This is exactly the d08 decision variable.

## Search terms used
1. "FiLM feature-wise linear modulation global context squeeze-and-excitation re-inject global summary per element"
2. "dilated 1D convolution stacked exponential receptive field WaveNet global context sequence design"
3. "does self-attention generalize out-of-distribution better than MLP-Mixer static token mixing distribution shift robustness"

## Findings

### Term 1: "FiLM / squeeze-and-excitation global-broadcast"
- [Perez 2018] "FiLM: Visual Reasoning with a General Conditioning Layer" —
  global context (mean-pool) -> two linear layers -> per-feature affine (gamma,
  beta) -> element-wise modulation of token reps. Re-injects a GLOBAL summary while
  KEEPING per-token representations. URL: https://arxiv.org/pdf/1709.07871
- [Hu 2018] Squeeze-and-Excitation — per-CHANNEL global summary (avg over all
  spatial positions) -> multiplicative recalibration broadcast to every position.
  DESIGN CAVEAT for d08: vanilla SE/FiLM produces a global gate SHARED across
  positions (per-channel, angle-AGNOSTIC in the gate itself). To be "global AND
  angle-resolved" the design must CONCAT/MODULATE the retained per-beam profile
  with the global summary (FiLM-condition each beam on global context), NOT replace
  it — else the GLOBAL pathway re-introduces B1's angle-blindness. So FiLM/SE is a
  valid candidate ONLY if the per-beam profile is preserved and merely modulated.
  URL: https://www.emergentmind.com/topics/feature-wise-linear-modulation-film

### Term 2: "dilated 1D conv / WaveNet full receptive field"
- [van den Oord 2016] WaveNet — stacked dilated 1D conv with dilation doubling
  (1,2,4,8,16,32,...) grows receptive field EXPONENTIALLY with depth while
  PRESERVING input resolution and using few layers. For a 64-beam ring, dilations
  {1,2,4,8,16,32} (6 layers) reach a full-ring (>=64) RF. With CIRCULAR padding
  (B3's beam-63<->0 seam fix carries over unchanged), this is the MINIMAL upgrade
  of B3: SAME conv operator, only local RF -> GLOBAL RF. URL:
  https://arxiv.org/pdf/1609.03499 ; dilation recipe
  https://www.abhik.ai/concepts/deep-learning/dilated-convolutions

### Term 3: "OOD generalization: attention vs static token-mixing"
- ["Rethinking Token-Mixing MLP" 2106.14882 + visual-MLP survey 2111.04060] —
  token-mixing MLP weights are FIXED / input-independent vs self-attention's
  input-DEPENDENT weights; the static mixer has STRONGER raw fitting but GREATER
  OVERFITTING RISK and weaker generalization inductive bias; input-dependent
  attention "could theoretically provide better adaptation to distribution shifts."
  No direct empirical OOD benchmark found, but the field's lean is that content-
  based weighting helps generalization under shift. URLs:
  https://arxiv.org/pdf/2106.14882 ; https://arxiv.org/pdf/2111.04060
- [2201.10801 "When Shift Operation Meets Vision Transformer"] surfaced — even a
  parameter-free SHIFT can substitute for attention in-distribution; reinforces
  that in-dist parity is easy, so the d08 verdict must rest on the OOD R, not
  in-dist success.

## Interpretation (1-3 sentences)
Two clean, resolution-preserving GLOBAL non-attention designs are now grounded:
the DILATED FULL-RING CIRCULAR CNN (minimal single-variable change from B3 — same
conv operator, RF local->global, circular padding reused) and the TOKEN-MIXING MLP
over beams (cleanest content-independent contrast vs B2); FiLM/SE is viable only if
it modulates rather than replaces the per-beam profile. The OOD-generalization
literature leans the SAME direction as iteration-1's gMLP->aMLP relational result:
static global mixing reliably recovers IN-DIST performance but has a real risk of
NOT recovering attention's distribution-shift (OOD-density) retention — so d08's
two-sided test is genuinely live, and a partial-recovery intermediate R must be
pre-registered as interpretable. **ENOUGH**: five candidate global-non-attention
mixers are now literature-grounded with a concrete ring design and a sharp,
pre-registerable two-sided prior; the brainstormer can design the slot.
