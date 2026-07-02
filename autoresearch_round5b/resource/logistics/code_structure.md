# Code structure — what to edit, where, and how to commit

Operational rules for making code changes inside an experiment's worktree (`${ROUND_ROOT}/worktrees/{stream}/B{N}-E1/`).

---

## 1. The `src/` tree

```
src/
├── locomotion/           # FROZEN. Do not modify.
│   └── ...
└── navigation/           # All research changes happen here.
    ├── main.py           # Unified CLI entry (train / evaluate).
    ├── envs/             # Environment classes (MuJoCo physics + obs + reward).
    │   ├── __init__.py   # ENVIRONMENT_REGISTRY — must register any new env here.
    │   ├── go1_navigation_env_v3.py
    │   ├── go1_navigation_forest_env_v3.py
    │   ├── go1_navigation_env_v5.py
    │   └── go1_navigation_forest_env_v5.py
    ├── networks/         # Policy / value network definitions.
    │   ├── student_policy_network.py  # MLP, LIDAR-Attention, PointNet, etc.
    │   └── ...
    ├── training/         # Training loops (PPO, IQL, CQL, TD3+BC, asymmetric AC).
    │   ├── offline_rl/
    │   └── ...
    ├── imitation/        # PIL trainers + expert demonstration pipelines.
    │   ├── bc_trainer/
    │   └── forest/
    ├── configs/          # ml_collections config_dict configs.
    │   └── Go1NavigationForestEnvV{3,5}/{pure_rl,privileged_rl,...}/training_config.py
    └── xmls/             # MuJoCo scene XMLs.
```

---

## 2. Common change patterns

### Add a new environment variant
1. Create `src/navigation/envs/go1_navigation_forest_env_<name>.py`.
2. Register it in `src/navigation/envs/__init__.py` → `ENVIRONMENT_REGISTRY`.
3. Add matching training config(s) under `src/navigation/configs/Go1NavigationForestEnv<Name>/`.

### Add a new network architecture
1. Create or extend `src/navigation/networks/<your_file>.py`.
2. Wire it into the relevant trainer (PIL: `src/navigation/imitation/bc_trainer/`; offline-RL: `src/navigation/training/offline_rl/`; PPO: wherever the `make_networks` fn lives for the PPO config).

### Add a new observation feature
1. Edit the env's `_get_obs()` method to emit the feature.
2. Update the observation-dim constant used downstream (search for `66` or the current obs dim).
3. Ensure all networks / configs that hard-code an obs dim are updated.

### Add a reward term
1. Edit the env's `reward()` (or `_compute_reward()`) method.
2. Add any new weight parameter to the relevant training config.

### Add a training paradigm or algorithm not yet in `src/`
1. Create a new module under `src/navigation/training/<your_paradigm>/`.
2. Plumb through a new subcommand in `src/navigation/main.py` (or call the module directly from the experiment's SLURM script).
3. Register any new required env / network / config in the usual places.

---

## 3. Bold code changes are encouraged

The existing four paradigms (online RL, offline RL, PIL-Control, PIL-Trajectory) are **starting points, not a cap**. An experiment's card may propose:

- A brand-new training algorithm (diffusion policy, energy-based models, learned model-predictive-control, etc.)
- A brand-new architecture not in `src/networks/`
- A restructuring of how observations flow into the network
- Combining two paradigms (e.g., BC-warmstart + PPO fine-tune) in a new trainer module

All of these are welcome. When the card calls for substantial new code, the builder:
1. Creates the new modules cleanly (don't shoehorn into existing files)
2. Keeps main-tree code unchanged (all edits live in the worktree)
3. Writes scripts that invoke the new code
4. Commits the changes atomically on `exp-B{N}-C{S}` so the diff is the audit trail

Do not reject a card because it requires a big code change. Reject only if the card is so vague that no principled implementation can be derived.

---

## 4. Do-not-touch

| Path | Why |
|---|---|
| `src/locomotion/` | Frozen; locomotion is out of scope. |
| `${PROJECT_ROOT}/example_data/locomotion/` | Frozen checkpoint referenced at train time (main-tree path — NOT in worktree). |
| Main-tree files outside the worktree | Would pollute other experiments and branches. |
| `.gitignore`, `requirements.txt`, `setup.sh`, `activate.sh` | Shared infrastructure; changes there should be discussed with a human, not autonomously committed. |

---

## 5. Commit discipline

Each build on an experiment worktree produces **exactly one commit** on the `exp-B{N}-C{S}` branch, covering all code changes the builder made:

```bash
cd ${ROUND_ROOT}/worktrees/{stream}/B{N}-E1
git add -A
git commit -m "exp-B{N}-C{S}: <one-line summary from card part 1>

<optional: 2-3 bullets listing the substantive changes>
"
```

Rules:
- No `--amend` of prior commits.
- No merge commits.
- No modifying files outside `src/`, `${ROUND_ROOT}/worktrees/.../scripts/`, or the worktree in general.
- Scripts under `<worktree>/scripts/` are part of the same commit.
- If the card requires NO code changes (e.g., pure config tweak), still commit the generated scripts.

---

## 6. Script file layout in the worktree

```
<worktree>/
├── src/ ...              # code changes here
└── scripts/              # NEW: scripts for this experiment (committed to branch)
    ├── 00_data_gen.sh    # only when card needs new data; see example_scripts/data_gen_demos.sh
    ├── 01_train.sh
    ├── 02_eval.sh
    └── submit.sh         # orchestrator runs this to launch the dependency chain
```

Keep scripts simple and readable. Reuse the example_scripts/ templates as starting points.

---

## 7. File structure for analysis tools

If an experiment introduces a reusable analysis script (e.g., a custom plot, a new failure-mode detector), put it under:

```
${ROUND_ROOT}/tools/<tool_name>.py
```

NOT inside the worktree. Tools are shared across experiments. The builder does not produce tools — the mechanism-analyzer does when kkanbu requests a new probe.
