# Summary So Far — Brainstormer, Stream `d10`, Batch 1

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5b/websearches/d10/batch_1/report.md`.
- **Target = pure_rl PPO** is the highest non-privileged *runnable default* (anchor weighted composite **83.0**). Privileged_rl (85.83) is higher but is "a privileged critic — not a plain runnable default", so it's not a clean tuning baseline. (report L8, L13)
- **The composite is dominated by the high-density OOD tail.** pure_rl per-density = 100/100/96/87/**69/73** at δ=0.01..0.16; δ=0.12/0.16 carry composite weights 2.0/2.5, so "nearly all composite headroom is in this tail." Training is fixed at δ=0.04, so this is a **pure generalization problem** (report L9).
- **Top theory-backed single lever = entropy / exploration breadth.** ExpGen (arXiv 2306.03072): max-entropy exploration generalizes zero-shot (reward-invariant, hard to memorize). "A higher/held-high entropy coefficient is the most theory-backed single change … §5-legal (entropy schedules permitted, not curriculum). Caveat: fixed-high beats naive entropy-decay." AdamW `weight_decay` is also in-scope; LEEP-style regularizers are OUT (no new losses) (report L14-15).
- **Noise floor:** pure_rl anchor is **single-seed**; gains within ~±2-3 pp are seed/GPU noise. Re-derive with det flags + ≥3 seeds (report L10, L18).

## 2. Project conventions for this stream
Verbatim from program.md §5 ("Tuning defined by negation") and §12.7:
- §5: "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair."
- §5: "Batch-1 of each tuning stream grinds a fixed baseline paradigm assigned upfront; later batches re-target the current champion (§4.5, §12.7). Streams 10 and 11 may share or diverge on their target."
- §12.7: "**Batch-1** tunes a **fixed baseline paradigm assigned upfront** by the brainstormer (a runnable default config in `src/navigation`, e.g. `pure_rl/training_config.py` or the IQL CLI defaults) — so d10/d11 run in parallel from t=0 without waiting for any experiment (ADR 0012)."
- §12.7: "Eval pipeline immutability applies here too (§5) — d10-d11 has no carveout to 'fix' eval bugs locally."
- §5 (curriculum carveout): "Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are permitted — these are not curriculum."

## 3. Within-stream prior cards (R5)
None. d10 has no batch-0 card and no prior batches (`find experiment_cards -path "*d10*"` → empty). No `state/anchors/d10.json`. Batch-1 starts fresh by assigning a baseline paradigm.

Assigned baseline = **pure_rl** (anchor `state/anchors/pure_rl.json`, weighted composite 83.0, single_seed, provisional=false). The exact recipe that produced this anchor is recorded in `experiment_cards/pure_rl/batch_0/B0.json` `recipe`:
- `rl_config`: entropy_cost=**0.000172**, learning_rate=0.000846, discounting=0.9908, gae_lambda=0.9359, batch_size=10240, unroll_length=20, num_timesteps=5e8.
- restore-continuation: `restore_checkpoint_path = data/navigation/pure_rl/75D/Go1NavigationForestEnvV5_20260409_014959/training/checkpoints/000402739200`; optuna params at `data/navigation/pure_rl/75D/hparam_tuning/.../best_params.json`.
- output checkpoint (the anchor): `.../Go1NavigationForestEnvV5_20260409_075218/training/checkpoints/000298188800`.
- The runnable default `src/navigation/configs/Go1NavigationForestEnvV5/pure_rl/training_config.py` ships entropy_cost=**0.003**, lr=3e-4, discounting=0.997, gae_lambda=0.97, clipping_epsilon=0.15, batch_size=12800, num_envs=512, unroll=25, action_history_len=3 (75D), core MLP (512,256,128). Note the optuna B0 recipe drove entropy *far below* the repo default to maximize in-distribution (δ=0.04) sharpness.

## 4. Cross-stream R5 cards relevant to this stream
None. Only batch-0 anchor cards exist across streams; all have empty `7_gap_and_future`. No abandoned streams (`state/streams/` is absent → none marked abandoned).

## 5. Reopen candidates in this stream
None (no prior batch).

## 6. What is UNKNOWN
- **Q1 (central):** Is the pure_rl OOD-tail collapse (δ=0.12/0.16 = 69/73) driven by *under-exploration / memorization of the fixed δ=0.04 training distribution*? The optuna B0 recipe pushed entropy_cost to 1.7e-4 — near-deterministic late training — which is exactly the regime ExpGen predicts will memorize and fail to generalize zero-shot to denser layouts.
- **Q2:** If we hold entropy high, how much in-distribution sharpness (δ=0.01-0.04, currently 100/100/96) do we sacrifice, and is the weighted-composite trade net-positive given the 2.0/2.5 weights on the tail?
- **Q3:** What entropy magnitude is "high enough to broaden, not so high it destabilizes the restore-continuation"? B0=1.7e-4, repo default=3e-3 (17x), continuous-control common range 1e-3..1e-2.
- **Q4 (measurement):** Since the anchor is single-seed and the noise floor is ±2-3 pp, any claimed win must clear the anchor by > noise across ≥3 det-flag seeds. This is what the 1+2 seed protocol (§4.4) must verify.
