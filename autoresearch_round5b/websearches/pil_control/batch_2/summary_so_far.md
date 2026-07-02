# Summary So Far — Stream `pil_control`, Batch 2

PIL-Control = behavior-cloning (BC) **velocity** student, LIDAR-only, core MLP
`(512,256,128)` immutable, trained on canonical `v5_clean` demos at training
density delta=0.04, evaluated across the immutable 6-density sweep (0.01-0.16,
OOD-up-weighted weighted composite, divisor 9.0).

## Current state relevant to this stream

**Anchor** (`state/anchors/pil_control.json`): human-seeded B0,
`composite_weighted = 78.72` (single-seed 2024, zero-width CI, obs_dim=66, k=0,
non-provisional). Per-density success: 0.01:99 | 0.02:98 | 0.04:92 | 0.08:83 |
0.12:70 | 0.16:62. Dominant failure = **dense-density OOD collapse** (collision-
driven; ~30pp drop delta=0.04->0.16). Note the ~1.4pp determinism floor -- any
claim within the anchor band is seed noise.

**Batch-1 result** (`experiment_cards/pil_control/batch_1/B1.json`, parts 5-7):
B1's single mutation = **training-time LIDAR augmentation** (beam-dropout p=0.15 +
Gaussian jitter sigma=0.025 on obs[2:66]) on the BC student. 3-seed mean composite
= **81.11 +/- 2.75** (bootstrap 95% CI [78.17, 83.67]); +2.39pp over anchor ->
falsification clause survives on the mean, **but CI lower bound (78.17) sits AT the
anchor -> FAVORABLE-but-INCONCLUSIVE at n=3.** Gain is concentrated in the targeted
dense band (d0.08 +4.7, d0.12 +6.7), in-distribution dips slightly (d0.01/0.02
-1.3pp each), d0.16 ~flat (+1.0).

**Mechanism (B1 part 6, 3-turn analysis -- well-established, not noise):** the
augmentation is a **real input-noise regularizer** on the LIDAR->velocity map --
damps LIDAR-Jacobian gain ~37%, gives ~2x smoother steering, wider obstacle berth,
while PRESERVING proximity-scaled attention (near/far ~3.4x). This suppresses jerky
per-beam over-reactions that cause collisions in the moderately-cluttered
d0.08/0.12 band (where corridors still exist).

**The robustness gap has a diagnosed CAUSE = a fixable training-protocol confound.**
Early-stopping (patience-20, eval_freq 500, val_split 0.001) was calibrated for
**clean** BC. Augmentation raises the clean-val floor ~18% and adds noise, so new
val minima dry up early -> seeds truncate at best_step 72k/68.5k/116.5k vs the
no-aug anchor's ~133k (seeds 1,2 stop ~62k steps short -> **under-trained**).
Critically: **composite tracks training length / recovered LIDAR authority, NOT
clean-val quality** (corr(best_step,composite)=+0.758; corr(best_val,composite)=
-0.433). The longest-trained seed (s3, 116.5k) recovered the most LIDAR authority
and scored best (83.67). So clean-val early-stop gates on a signal **dissociated
from the closed-loop OOD objective**.

## Batch-2 direction (set by B1 part 7)

PRIMARY (this is mainly a **training-protocol fix**, not a new idea): re-run B1's
EXACT augmentation recipe with **matched/longer training** so all seeds reach
>=143k -- `--no-early-stopping` to a fixed ~150-200k budget, OR much larger patience
(50-80) + larger val_split (0.01-0.02) for a less-noisy augmentation-calibrated
early-stop signal; SAVE intermediate eval checkpoints (~every 25k) to measure the
OOD-vs-step curve directly. SECONDARY: the d0.16 ceiling (a separate geometric/
speed-caution mechanism) -- possibly an augmentation-strength schedule.

## Known open questions (to inform with literature)

1. How much LONGER does data-augmented / noisy-input BC (or imitation) take to
   converge vs clean BC? Is "clean-calibrated patience under-trains the augmented
   run" a known phenomenon?
2. Early-stopping **patience calibration under data augmentation** -- does
   augmentation flatten/raise/noise-up the val-loss landscape such that standard
   patience stops too early?
3. Is **val-loss a reliable early-stop signal under input augmentation** for
   imitation -- does offline val-loss track closed-loop success at all? (B1 found it
   does NOT track composite.)
4. SECONDARY lever for the d0.16 BC ceiling: augmentation-strength **scheduling**
   / annealing (smoothing-vs-authority tradeoff).
