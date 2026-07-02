# Websearch Report — Stream `privileged_rl`, Batch 1
(Persisted by orchestrator from websearcher inline return; native Write blocked.)

**Iterations**: 3 | **WebSearch calls**: 9 | **Cap hit**: no

## Anchor framing
Anchor `state/anchors/privileged_rl.json`: composite_weighted **85.83**, single-seed (2024), obs_dim=75.
Per-density: 0.01:99 | 0.02:100 | 0.04:99 | 0.08:91 | 0.12:89 | 0.16:64. Steep OOD cliff: 25pp collapse to 64% at δ=0.16 (highest-weighted, 2.5x). Composite dominated by this high-density gap.
B0 recipe: brax PPO, asymmetric privileged critic, V5 75D (k=3), δ=0.04 no-curriculum, num_timesteps=5e8, entropy_cost=0.0112, lr=5e-4, discounting=0.9951, gae_lambda=0.9542, batch=6400, unroll=25.
Two sub-paradigms (§12.2): (1) asymmetric actor-critic (critic sees privileged_state); (2) privileged-obs distillation (teacher→LIDAR student via BC/DAgger).

## For the brainstormer
1. B0 already exploits the asymmetric-critic mechanism (aliasing-error removal). A win won't come from "adding" asymmetry — it must come from WHAT the critic conditions on, or switching to a distillation variant.
2. **Enrich the privileged critic input** (cheap, theory-backed, immutable-safe): "Informed Asymmetric AC" proves any state-conditioned privileged signal keeps gradient unbiased. Actor stays LIDAR-only, core untouched; add true nearest-obstacle geometry / local occupancy / clearance margins to privileged_state. Critic head is aux (free width). Targets δ=0.16 cliff.
3. δ=0.16 collapse is a state-coverage problem, curriculum/density-DR banned. Legal levers: (a) richer critic signal, (b) entropy/exploration schedules (permitted, not curriculum) to broaden on-policy visitation within δ=0.04, (c) DAgger student whose on-policy rollouts drift into harder configs with teacher-corrected recovery.
4. Distillation is a genuine alternative but risky here: "To Distill or Decide?" shows distillation underperforms end-to-end when optimal policy needs info-gathering actions — and this forest has perceptual-symmetry/commitment dynamics (§13.6). A teacher→student slot should use DAgger (on-policy correction), not plain BC.
5. Guardrail: anchor single-seed, degenerate CI; eval drift ±1.4pp unless det flags set. No sub-2pp improvement is real signal; run full multi-seed; target 0.12/0.16.
6. Dead ends: domain randomization/curriculum over density (immutable violation); widening core MLP; plain BC cloning without DAgger.

## Citations
- Pinto 2017 Asymmetric Actor Critic — https://arxiv.org/abs/1710.06542
- Lambrechts 2025 Theoretical Justification Asymmetric AC — https://arxiv.org/abs/2501.19116
- Informed Asymmetric Actor-Critic 2025 — https://arxiv.org/abs/2509.26000
- Distillation-PPO 2025 — https://arxiv.org/html/2503.08299
- To Distill or Decide? 2025 (NeurIPS) — https://arxiv.org/abs/2510.03207
- DiPCAN (RSS 2022) — https://www.roboticsproceedings.org/rss18/p045.pdf
- Revisiting DAgger 2025 — https://arxiv.org/html/2605.12913
- Viability of Future Actions (entropy reg robustness) — https://arxiv.org/pdf/2506.10871
