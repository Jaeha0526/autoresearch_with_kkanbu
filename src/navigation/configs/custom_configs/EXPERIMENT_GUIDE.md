# Experiment Guide: Aligned Heading + Optimized Hyperparameters

## Overview

You now have 4 optimized configurations that combine:
- **Aligned heading feature** (easier task)
- **Bayesian-optimized hyperparameters** (better training)
- **Navigation-grade locomotion** (90% vx tracking)

## Configuration Files

| Config File | Heading | Hyperparams | Purpose |
|-------------|---------|-------------|---------|
| `aligned_heading_optimized.py` | Aligned | Optimized | **Best case** performance |
| `random_heading_optimized.py` | Random | Optimized | **Baseline improvement** |
| `curriculum_heading_optimized.py` | Curriculum | Optimized | **Best random heading** |
| `best_trial_bayesian.py` (original) | Random | Optimized | Your original optimized config |

---

## Quick Start: Test Aligned Heading Hypothesis

**Goal:** Confirm that angular tracking is the bottleneck

### Recommended: Quick Test (5M steps, 30 minutes)

```bash
python src/navigation/main.py train \
  --config configs/custom_configs/aligned_heading_optimized.py \
  --num-timesteps 5000000
```

**Expected results:**
- Success rate: **90-95%** (vs 70% baseline)
- Avg steps to goal: **<150** (vs 258)
- Trajectory shape: Straight lines
- vyaw commands: ~0.0

**If this succeeds:** ✅ Confirms angular tracking is the bottleneck!

---

## Full Experimental Plan

### Experiment 1: Aligned Heading (Best Case)

**Config:** `aligned_heading_optimized.py`

```bash
python src/navigation/main.py train \
  --config configs/custom_configs/aligned_heading_optimized.py \
  --num-timesteps 15000000
```

**Time:** 2-4 hours
**Expected:** 92-95% success
**Purpose:** Establish performance upper bound

**Key metrics to track:**
- Success rate (should be 92-95%)
- Steps to goal (should be <150)
- Trajectory visualization (should show straight lines)
- vyaw distribution (should be centered near 0)

---

### Experiment 2: Random Heading with Optimized Params

**Config:** `random_heading_optimized.py`

```bash
python src/navigation/main.py train \
  --config configs/custom_configs/random_heading_optimized.py \
  --num-timesteps 15000000
```

**Time:** 2-4 hours
**Expected:** 74-78% success
**Purpose:** Isolate effect of hyperparameter optimization

**Comparison:**
- vs Default params + random heading: 70% → 74-78% (+4-8%)
- vs Optimized params + aligned heading: 92-95% → 74-78% (-15-20%)

This shows:
- **Optimized hyperparameters alone:** +4-8% improvement
- **Aligned heading alone:** +15-20% improvement
- **Cost of poor rotation:** ~20% success rate

---

### Experiment 3: Curriculum Learning (Best Random Heading)

**Config:** `curriculum_heading_optimized.py`

#### Stage 1: Perfect Alignment

```bash
python src/navigation/main.py train \
  --config configs/custom_configs/curriculum_heading_optimized.py \
  --num-timesteps 50000000
```

**Time:** 3-4 hours
**Expected:** 92-95% success
**Checkpoint:** Save best checkpoint path

#### Stage 2: ±30° Noise

First, modify `curriculum_heading_optimized.py`:
```python
# Change line 56:
ENV_CONFIG = STAGE_2_CONFIG  # Was STAGE_1_CONFIG
```

Then train:
```bash
python src/navigation/main.py train \
  --config configs/custom_configs/curriculum_heading_optimized.py \
  --num-timesteps 50000000 \
  --restore-from <stage1_checkpoint_path>
```

**Time:** 3-4 hours
**Expected:** 85-90% success
**Checkpoint:** Save best checkpoint path

#### Stage 3: Random Heading

Modify config again:
```python
# Change line 56:
ENV_CONFIG = STAGE_3_CONFIG  # Was STAGE_2_CONFIG
```

Then train:
```bash
python src/navigation/main.py train \
  --config configs/custom_configs/curriculum_heading_optimized.py \
  --num-timesteps 50000000 \
  --restore-from <stage2_checkpoint_path>
```

**Time:** 3-4 hours
**Expected:** 78-85% success (vs 70% baseline)

**Total curriculum time:** 9-12 hours (150M steps)

---

## Expected Results Summary

| Configuration | Success Rate | Training Time | Improvement over Baseline |
|---------------|--------------|---------------|---------------------------|
| **Baseline** (random heading, default params) | 70% | 2-4h | - |
| **Optimized params only** (random heading) | 74-78% | 2-4h | +4-8% |
| **Aligned heading only** (default params) | 85-90% | 2-4h | +15-20% |
| **Aligned + optimized** | 92-95% | 2-4h | +22-25% |
| **Curriculum + optimized** (final stage) | 78-85% | 9-12h | +8-15% |

---

## Key Hyperparameter Differences

### Optimized vs Default

| Parameter | Default | Optimized | Change |
|-----------|---------|-----------|--------|
| `learning_rate` | 5e-4 | 9.97e-4 | **2x higher** |
| `entropy_cost` | 1e-3 | 7.4e-5 | **13x lower** |
| `discounting` | 0.97 | 0.9972 | Longer horizon |
| `gae_lambda` | 0.95 | 0.9811 | Better estimates |
| `num_updates_per_batch` | 8 | 10 | More learning |
| `num_evals` | 10 | 25 | More frequent saves |
| `policy_network` | (128,128) | **(32,32)** | **4x smaller!** |

**Key insight:** Smaller policy network (32,32) works better!
- Faster training
- Less overfitting
- Better generalization

---

## Analysis: What Each Experiment Tells You

### If Aligned Heading → 92-95%:

✅ **Confirms:**
- Angular tracking IS the bottleneck
- Robot CAN navigate well without rotation
- Forward tracking (90% vx) is sufficient

✅ **Implications:**
- Omnidirectional navigation is viable (if vy works)
- Learned compensation expert worth trying
- Rotation curriculum may not reach 95%

### If Random Heading + Optimized → 74-78%:

✅ **Shows:**
- Hyperparameter optimization helps (+4-8%)
- But cannot overcome rotation limitation
- Gap to aligned heading (92%) = rotation cost (~15-20%)

### If Curriculum → 78-85%:

✅ **Demonstrates:**
- Curriculum learning helps (+8-15% vs baseline)
- Still cannot match aligned heading (92-95%)
- Rotation remains a fundamental limitation

---

## Recommended Execution Order

### Phase 1: Hypothesis Validation (Day 1)

**Quick test** (30 min):
```bash
python src/navigation/main.py train \
  --config configs/custom_configs/aligned_heading_optimized.py \
  --num-timesteps 5000000
```

**Expected:** If success jumps to 90%+, hypothesis confirmed!

---

### Phase 2: Full Comparison (Day 2-3)

Run both experiments in parallel if you have 2 GPUs:

**GPU 1** - Aligned heading (2-4h):
```bash
python src/navigation/main.py train \
  --config configs/custom_configs/aligned_heading_optimized.py \
  --num-timesteps 15000000
```

**GPU 2** - Random heading (2-4h):
```bash
python src/navigation/main.py train \
  --config configs/custom_configs/random_heading_optimized.py \
  --num-timesteps 15000000
```

**Analysis:**
- Compare success rates
- Compare trajectory visualizations
- Compare velocity command distributions
- Calculate rotation cost: (aligned_success - random_success)

---

### Phase 3: Curriculum (Optional, Day 4-5)

If you want best possible random heading performance:

**3 stages** (9-12h total):
```bash
# See "Experiment 3" section above for commands
```

---

## What to Do Based on Results

### Scenario A: Aligned → 90%+, Random → 75%

**Confirms:** Angular tracking is the bottleneck
**Cost of rotation:** ~15-20% success rate

**Recommended next steps:**
1. ✅ Document finding (novel contribution!)
2. ✅ Test omnidirectional navigation (Plan 3)
3. ✅ Try learned compensation expert (Plan 1B)
4. ⚠️ Rotation curriculum may not close the gap fully

### Scenario B: Both ~70%

**Suggests:** Problem is NOT rotation
**Need to investigate:**
- Forward velocity tracking
- Reward function design
- Environment termination conditions
- Other potential issues

---

## Files Created

```
src/navigation/configs/custom_configs/
├── aligned_heading_optimized.py      # Aligned + optimized (best case)
├── random_heading_optimized.py       # Random + optimized (baseline+)
├── curriculum_heading_optimized.py   # 3-stage curriculum
├── best_trial_bayesian.py           # Your original optimized config
└── EXPERIMENT_GUIDE.md              # This file
```

---

## Quick Reference Commands

```bash
# Quick test (30 min)
python src/navigation/main.py train \
  --config configs/custom_configs/aligned_heading_optimized.py \
  --num-timesteps 5000000

# Full aligned heading (2-4h)
python src/navigation/main.py train \
  --config configs/custom_configs/aligned_heading_optimized.py \
  --num-timesteps 15000000

# Full random heading + optimized (2-4h)
python src/navigation/main.py train \
  --config configs/custom_configs/random_heading_optimized.py \
  --num-timesteps 15000000

# Curriculum Stage 1 (3-4h)
python src/navigation/main.py train \
  --config configs/custom_configs/curriculum_heading_optimized.py \
  --num-timesteps 50000000
```

---

## Success! 🎉

You now have everything you need to:
1. ✅ Test your aligned heading hypothesis
2. ✅ Use optimized hyperparameters
3. ✅ Compare different approaches systematically
4. ✅ Achieve best possible performance

**Start with the quick test (30 min) and see if success jumps to 90%!**

Good luck! 🚀
