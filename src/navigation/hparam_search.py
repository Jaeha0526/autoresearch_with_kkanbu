"""Hyperparameter search utility for navigation training.

This script programmatically runs the navigation trainer with different
hyperparameter combinations and logs the resulting evaluation reward. It is
intended to replace the manual process of cloning config files for each trial.
"""

from __future__ import annotations

import argparse
import importlib
import itertools
import json
import random
import sys
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

from ml_collections import config_dict

import envs

from training.trainer import NavigationTrainer


@dataclass
class TrialResult:
    trial_id: str
    overrides: Dict[str, Any]
    reward_mean: float | None
    reward_std: float | None
    checkpoint_path: str | None
    run_dir: str
    error: str | None = None


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grid or random search for navigation hyperparameters")

    parser.add_argument("env_name", help="Registered navigation environment (see src/navigation/envs/__init__.py)")
    parser.add_argument(
        "--config-path",
        default="configs.training_config",
        help="Module path to base navigation training config (default: configs.training_config)",
    )
    parser.add_argument(
        "--locomotion-checkpoint",
        default=None,
        help="Override locomotion checkpoint (relative or absolute). Defaults to base config value.",
    )
    parser.add_argument(
        "--search-space",
        required=True,
        help="Path to JSON file describing hyperparameter ranges.",
    )
    parser.add_argument(
        "--strategy",
        choices=["grid", "random", "bayesian"],
        default="grid",
        help="Search strategy: grid (exhaustive), random (sampling), or bayesian (TPE optimization).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="Number of samples (required for random/bayesian strategies). Ignored for grid search.",
    )
    parser.add_argument(
        "--num-timesteps",
        type=int,
        default=None,
        help="Override num_timesteps for every trial (useful for quick sweeps).",
    )
    parser.add_argument(
        "--output-dir",
        default="data/navigation/hparam_search",
        help="Directory to store search runs and summary JSON (default: data/navigation/hparam_search)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for sampling order (only used with random strategy).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing summary file to skip completed trials.",
    )
    parser.add_argument(
        "--risk-tolerance",
        type=float,
        default=0.5,
        help="Risk tolerance factor for best configuration selection. Higher values penalize variance more (default: 0.5).",
    )
    parser.add_argument(
        "--export-best-config",
        type=str,
        default=None,
        help="Export best configuration to specified Python config file path (e.g., 'src/navigation/configs/custom_configs/best_trial.py').",
    )
    parser.add_argument(
        "--enable-multifidelity",
        action="store_true",
        help="Enable multi-fidelity optimization with progressive timestep increases and early stopping.",
    )
    parser.add_argument(
        "--fidelity-schedule",
        type=str,
        default="0.2,0.5,1.0",
        help="Comma-separated fidelity fractions for multi-fidelity training (default: 0.2,0.5,1.0).",
    )
    parser.add_argument(
        "--pruning-patience",
        type=int,
        default=1,
        help="Number of fidelity levels to wait before enabling pruning (default: 1).",
    )

    return parser.parse_args(argv)


def load_config_module(module_path: str):
    module_path = module_path.replace("/", ".").replace(".py", "")
    if module_path.startswith("src.navigation."):
        module_path = module_path[len("src.navigation."):]
    return importlib.import_module(module_path)


def ensure_config_dict(value: Any) -> config_dict.ConfigDict:
    if isinstance(value, config_dict.ConfigDict):
        return value
    return config_dict.ConfigDict(value)


def copy_config(cfg: config_dict.ConfigDict) -> config_dict.ConfigDict:
    return cfg.copy_and_resolve_references()


def get_nested(cfg: config_dict.ConfigDict, path: str) -> Any:
    keys = path.split(".")
    current = cfg
    for key in keys:
        current = current[key]
    return current


def set_nested(cfg: config_dict.ConfigDict, path: str, value: Any) -> None:
    keys = path.split(".")
    target = cfg
    for key in keys[:-1]:
        target = target[key]

    existing = target.get(keys[-1], None)
    if isinstance(existing, tuple) and isinstance(value, list):
        value = tuple(value)
    target[keys[-1]] = value


def load_search_space(path: Path) -> Dict[str, List[Any]]:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Search space JSON must be an object mapping config paths to value lists")
    processed = {}
    for key, values in data.items():
        if not isinstance(values, list):
            raise ValueError(f"Search space for '{key}' must be a list of values")
        processed[str(key)] = values
    return processed


def iter_grid(search_space: Dict[str, List[Any]]) -> Iterable[Tuple[Dict[str, Any], int]]:
    keys = list(search_space.keys())
    value_lists = [search_space[k] for k in keys]
    for idx, combination in enumerate(itertools.product(*value_lists)):
        overrides = {k: v for k, v in zip(keys, combination)}
        yield overrides, idx


def iter_random(search_space: Dict[str, List[Any]], num_samples: int, rng: random.Random) -> Iterable[Tuple[Dict[str, Any], int]]:
    if num_samples <= 0:
        raise ValueError("num_samples must be > 0 for random strategy")
    keys = list(search_space.keys())
    catalog = {k: list(v) for k, v in search_space.items()}
    for idx in range(num_samples):
        overrides = {k: rng.choice(catalog[k]) for k in keys}
        yield overrides, idx


def create_optuna_study(search_space: Dict[str, List[Any]], study_name: str, enable_pruning: bool = False) -> "optuna.Study":
    """Create an Optuna study for Bayesian optimization."""
    if not OPTUNA_AVAILABLE:
        raise ImportError("Optuna is required for Bayesian optimization. Install with: pip install optuna")

    def objective(trial):
        # This is a placeholder - the actual objective will be set during training
        return 0.0

    # Setup pruner for multi-fidelity optimization
    pruner = None
    if enable_pruning:
        pruner = optuna.pruners.PercentilePruner(
            percentile=25.0,     # Prune bottom 25% of trials
            n_startup_trials=5,  # Don't prune first 5 trials
            n_warmup_steps=1,    # Start pruning after 1 fidelity step
            interval_steps=1     # Check every fidelity step
        )

    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=pruner
    )
    return study


def suggest_params_from_optuna(trial: "optuna.Trial", search_space: Dict[str, List[Any]]) -> Dict[str, Any]:
    """Suggest hyperparameters using Optuna trial."""
    overrides = {}

    for param_path, values in search_space.items():
        if not values:
            continue

        # Determine parameter type and suggest accordingly
        if all(isinstance(v, (int, float)) for v in values):
            # Numerical parameters
            if all(isinstance(v, int) for v in values):
                # Integer parameters
                overrides[param_path] = trial.suggest_int(
                    param_path, min(values), max(values)
                )
            else:
                # Float parameters
                overrides[param_path] = trial.suggest_float(
                    param_path, min(values), max(values)
                )
        else:
            # Categorical parameters (including lists for network architectures)
            overrides[param_path] = trial.suggest_categorical(param_path, values)

    return overrides


def iter_bayesian(search_space: Dict[str, List[Any]], num_samples: int, study_name: str, enable_pruning: bool = False) -> Iterable[Tuple[Dict[str, Any], int, "optuna.Trial"]]:
    """Iterator for Bayesian optimization using Optuna."""
    if not OPTUNA_AVAILABLE:
        raise ImportError("Optuna is required for Bayesian optimization. Install with: pip install optuna")

    if num_samples <= 0:
        raise ValueError("num_samples must be > 0 for Bayesian strategy")

    study = create_optuna_study(search_space, study_name, enable_pruning)

    for idx in range(num_samples):
        trial = study.ask()
        overrides = suggest_params_from_optuna(trial, search_space)
        yield overrides, idx, trial


def make_trial_directory(run_root: Path, trial_idx: int) -> Path:
    trial_dir = run_root / f"trial_{trial_idx:03d}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    return trial_dir


def serialize_for_json(value: Any) -> Any:
    if isinstance(value, (str, int, float, type(None))):
        return value
    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except Exception:  # pylint: disable=broad-except
            pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: serialize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [serialize_for_json(v) for v in value]
    return str(value)


def calculate_risk_adjusted_score(reward_mean: float, reward_std: float, risk_tolerance: float) -> float:
    """Calculate risk-adjusted score as reward_mean - risk_tolerance * reward_std."""
    return reward_mean - risk_tolerance * reward_std


def train_with_multifidelity(
    trainer: "NavigationTrainer",
    trial: "optuna.Trial",
    base_timesteps: int,
    fidelity_schedule: List[float],
    pruning_patience: int,
    risk_tolerance: float
) -> Tuple[float, float]:
    """Train with multi-fidelity approach and early stopping."""
    print(f"Multi-fidelity training with schedule: {fidelity_schedule}")

    # Store historical performance for pruning decisions
    performances = []

    for fidelity_idx, fidelity_fraction in enumerate(fidelity_schedule):
        current_timesteps = int(base_timesteps * fidelity_fraction)
        print(f"  Fidelity {fidelity_idx + 1}/{len(fidelity_schedule)}: {current_timesteps:,} timesteps ({fidelity_fraction:.1%})")

        # Update trainer config for current fidelity
        original_timesteps = trainer.rl_config.num_timesteps
        trainer.rl_config.num_timesteps = current_timesteps

        try:
            # Train to current fidelity level
            _, _, metrics = trainer.train()

            # Extract performance metrics
            reward_mean = float(metrics.get("eval/episode_reward", 0))
            reward_std = float(metrics.get("eval/episode_reward_std", 0))
            risk_adjusted_score = calculate_risk_adjusted_score(reward_mean, reward_std, risk_tolerance)

            performances.append({
                'fidelity': fidelity_fraction,
                'timesteps': current_timesteps,
                'reward_mean': reward_mean,
                'reward_std': reward_std,
                'risk_adjusted_score': risk_adjusted_score
            })

            print(f"    Result: {reward_mean:.3f} ± {reward_std:.3f} (risk-adjusted: {risk_adjusted_score:.3f})")

            # Report to Optuna for pruning decisions
            if trial:
                trial.report(risk_adjusted_score, step=fidelity_idx)

                # Enable pruning after patience period
                if fidelity_idx >= pruning_patience and trial.should_prune():
                    print(f"    Trial pruned at fidelity {fidelity_idx + 1}")
                    raise optuna.TrialPruned()

            # If this is the final fidelity, return the results
            if fidelity_idx == len(fidelity_schedule) - 1:
                return reward_mean, reward_std

        except Exception as e:
            # Restore original config on error
            trainer.rl_config.num_timesteps = original_timesteps
            if "pruned" in str(e).lower():
                raise  # Re-raise pruning exceptions
            else:
                print(f"    Error at fidelity {fidelity_idx + 1}: {e}")
                raise e
        finally:
            # Always restore original timesteps for next fidelity
            trainer.rl_config.num_timesteps = original_timesteps

    # Should not reach here
    return performances[-1]['reward_mean'], performances[-1]['reward_std']


def export_best_config(
    best_trial: TrialResult,
    base_config: config_dict.ConfigDict,
    locomotion_checkpoint: str,
    output_path: str
) -> None:
    """Export best trial configuration to a Python config file."""
    # Create a copy of base config and apply overrides
    config_copy = copy_config(base_config)

    for path, value in best_trial.overrides.items():
        set_nested(config_copy, path, value)

    # Generate Python config file content
    config_content = f'''from ml_collections import config_dict

LOG_CONFIG = config_dict.create(
    training_path="data/navigation/training",
)

LOCOMOTION_CHECKPOINT = "{locomotion_checkpoint}"

# Best hyperparameters from trial {best_trial.trial_id}
# Risk-adjusted score: {calculate_risk_adjusted_score(best_trial.reward_mean, best_trial.reward_std, 0.5):.3f}
# Reward mean: {best_trial.reward_mean:.3f} ± {best_trial.reward_std:.3f}
RL_CONFIG = config_dict.create(
    # General RL parameters
    num_timesteps={config_copy.num_timesteps},
    num_evals={config_copy.num_evals},
    episode_length={config_copy.episode_length},
    normalize_observations={config_copy.normalize_observations},
    reward_scaling={config_copy.reward_scaling},
    seed={config_copy.seed},

    # PPO specific parameters
    num_envs={config_copy.num_envs},
    batch_size={config_copy.batch_size},
    num_minibatches={config_copy.num_minibatches},
    num_updates_per_batch={config_copy.num_updates_per_batch},
    unroll_length={config_copy.unroll_length},

    learning_rate={config_copy.learning_rate},
    entropy_cost={config_copy.entropy_cost},
    discounting={config_copy.discounting},
    gae_lambda={config_copy.gae_lambda},
    clipping_epsilon={config_copy.clipping_epsilon},
    action_repeat={config_copy.action_repeat},
    max_grad_norm={config_copy.max_grad_norm},

    network_factory = config_dict.create(
        policy_hidden_layer_sizes={tuple(config_copy.network_factory.policy_hidden_layer_sizes)},
        value_hidden_layer_sizes={tuple(config_copy.network_factory.value_hidden_layer_sizes)},
    ),
)
'''

    # Ensure directory exists
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Write config file
    output_file.write_text(config_content)
    print(f"✓ Best configuration exported to: {output_path}")


def save_summary(path: Path, results: List[TrialResult]) -> None:
    data = [
        {
            "trial_id": r.trial_id,
            "overrides": serialize_for_json(r.overrides),
            "reward_mean": r.reward_mean,
            "reward_std": r.reward_std,
            "checkpoint_path": r.checkpoint_path,
            "run_dir": r.run_dir,
            "error": r.error,
        }
        for r in results
    ]
    path.write_text(json.dumps(data, indent=2))


def copy_summary_to_example_data(summary_path: Path, env_name: str, run_name: str) -> None:
    """Copy the summary.json to example_data with a descriptive filename."""
    if not summary_path.exists():
        return

    # Create example_data directory if it doesn't exist
    example_data_dir = Path("example_data/hparam_results")
    example_data_dir.mkdir(parents=True, exist_ok=True)

    # Create descriptive filename
    output_filename = f"{env_name}_{run_name}_results.json"
    output_path = example_data_dir / output_filename

    # Copy the file
    import shutil
    shutil.copy2(summary_path, output_path)

    print(f"✓ Results copied to: {output_path}")

    # Also create a quick summary for easy viewing
    try:
        with open(summary_path, 'r') as f:
            data = json.load(f)

        successful = [r for r in data if r.get('error') is None and r.get('reward_mean') is not None]
        if successful:
            # Find best trial using risk-adjusted score
            best = max(successful, key=lambda r: r['reward_mean'] - 0.5 * (r.get('reward_std', 0)))

            summary_info = {
                "experiment_summary": {
                    "environment": env_name,
                    "run_name": run_name,
                    "total_trials": len(data),
                    "successful_trials": len(successful),
                    "failed_trials": len(data) - len(successful)
                },
                "best_trial": {
                    "trial_id": best['trial_id'],
                    "reward_mean": best['reward_mean'],
                    "reward_std": best.get('reward_std', 0),
                    "risk_adjusted_score": best['reward_mean'] - 0.5 * best.get('reward_std', 0),
                    "hyperparameters": best.get('overrides', {}),
                    "checkpoint_path": best.get('checkpoint_path')
                }
            }

            summary_file = example_data_dir / f"{env_name}_{run_name}_summary.json"
            with open(summary_file, 'w') as f:
                json.dump(summary_info, f, indent=2)

            print(f"✓ Quick summary saved to: {summary_file}")
            print(f"  Best trial: {best['trial_id']} with reward {best['reward_mean']:.3f} ± {best.get('reward_std', 0):.3f}")

    except Exception as e:
        print(f"Warning: Could not create summary file: {e}")


def main(argv: Sequence[str]) -> int:
    args = parse_args(argv)

    if args.strategy in ["random", "bayesian"] and args.num_samples is None:
        raise ValueError(f"--num-samples is required for {args.strategy} strategy")

    if args.strategy == "bayesian" and not OPTUNA_AVAILABLE:
        raise ImportError("Optuna is required for Bayesian optimization. Install with: pip install optuna")

    if args.enable_multifidelity:
        # Validate fidelity schedule
        try:
            fidelity_schedule = [float(x.strip()) for x in args.fidelity_schedule.split(',')]
            if not all(0 < f <= 1.0 for f in fidelity_schedule):
                raise ValueError("All fidelity values must be between 0 and 1")
            if fidelity_schedule != sorted(fidelity_schedule):
                raise ValueError("Fidelity schedule must be in ascending order")
            # Allow final fidelity to be less than 1.0 to avoid overfitting
        except ValueError as e:
            raise ValueError(f"Invalid fidelity schedule: {e}")

        print(f"Multi-fidelity enabled with schedule: {fidelity_schedule}")
        print(f"Pruning patience: {args.pruning_patience} fidelity levels")
        if args.strategy == "bayesian":
            print("Bayesian optimization with pruning enabled")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    search_space = load_search_space(Path(args.search_space))

    config_module = load_config_module(args.config_path)
    base_rl_config = ensure_config_dict(config_module.RL_CONFIG)
    locomotion_checkpoint = args.locomotion_checkpoint or config_module.LOCOMOTION_CHECKPOINT

    base_env_config = envs.get_default_config(args.env_name)

    summary_path = output_dir / "summary.json"
    results: List[TrialResult] = []

    if args.resume and summary_path.exists():
        existing = json.loads(summary_path.read_text())
        for item in existing:
            results.append(
                TrialResult(
                    trial_id=item["trial_id"],
                    overrides=item.get("overrides", {}),
                    reward_mean=item.get("reward_mean"),
                    reward_std=item.get("reward_std"),
                    checkpoint_path=item.get("checkpoint_path"),
                    run_dir=item.get("run_dir", ""),
                    error=item.get("error"),
                )
            )

    completed_overrides = {json.dumps(r.overrides, sort_keys=True) for r in results if r.error is None}

    run_root = (output_dir / f"{args.env_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}").resolve()
    run_root.mkdir(parents=True, exist_ok=True)

    if args.strategy == "grid":
        iterator = iter_grid(search_space)
    elif args.strategy == "random":
        rng = random.Random(args.seed)
        iterator = iter_random(search_space, args.num_samples, rng)
    elif args.strategy == "bayesian":
        study_name = f"{args.env_name}_bayesian_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        iterator = iter_bayesian(search_space, args.num_samples, study_name, enable_pruning=args.enable_multifidelity)
    else:
        raise ValueError(f"Unknown strategy: {args.strategy}")

    optuna_trial = None
    for item in iterator:
        if args.strategy == "bayesian":
            overrides, idx, optuna_trial = item
        else:
            overrides, idx = item

        override_key = json.dumps(serialize_for_json(overrides), sort_keys=True)
        if override_key in completed_overrides:
            if args.strategy == "bayesian" and optuna_trial:
                # Report a dummy value to keep Optuna happy, but don't train
                optuna_trial.report(0.0, step=0)
            continue

        print(f"=== Trial {idx:03d} :: overrides = {overrides} ===")

        trial_config = copy_config(base_rl_config)
        trial_config.episode_length = base_env_config.episode_length
        if args.num_timesteps is not None:
            trial_config.num_timesteps = args.num_timesteps

        for path, value in overrides.items():
            try:
                set_nested(trial_config, path, value)
            except Exception as exc:  # pylint: disable=broad-except
                error_msg = f"Failed to set override '{path}' -> {value}: {exc}"
                print(error_msg)
                trial_result = TrialResult(
                    trial_id=f"trial_{idx:03d}",
                    overrides=overrides,
                    reward_mean=None,
                    reward_std=None,
                    checkpoint_path=None,
                    run_dir="",
                    error=error_msg,
                )
                results.append(trial_result)

                if args.strategy == "bayesian" and optuna_trial:
                    # Report failure to Optuna
                    optuna_trial.report(-float('inf'), step=0)
                continue

        run_dir = make_trial_directory(run_root, idx).resolve()
        trial_config.save_checkpoint_path = str((run_dir / "checkpoints").resolve())

        trainer = NavigationTrainer(
            env_name=args.env_name,
            rl_config=trial_config,
            locomotion_checkpoint=str(Path(locomotion_checkpoint).expanduser().resolve()),
        )

        reward_mean = None
        reward_std = None
        checkpoint_path = None
        error = None

        try:
            if args.enable_multifidelity:
                # Parse fidelity schedule
                fidelity_schedule = [float(x.strip()) for x in args.fidelity_schedule.split(',')]

                # Use multi-fidelity training with early stopping
                reward_mean, reward_std = train_with_multifidelity(
                    trainer=trainer,
                    trial=optuna_trial if args.strategy == "bayesian" else None,
                    base_timesteps=trial_config.num_timesteps,
                    fidelity_schedule=fidelity_schedule,
                    pruning_patience=args.pruning_patience,
                    risk_tolerance=args.risk_tolerance
                )
                # For multi-fidelity, reward values are already floats
                reward_mean = serialize_for_json(reward_mean)
                reward_std = serialize_for_json(reward_std)
            else:
                # Standard training
                _, _, metrics = trainer.train()
                reward_mean = serialize_for_json(metrics.get("eval/episode_reward"))
                reward_std = serialize_for_json(metrics.get("eval/episode_reward_std"))

            checkpoint_path = trainer.get_best_checkpoint() or trainer.get_latest_checkpoint()

        except optuna.TrialPruned:
            error = "Trial pruned (early stopping)"
            print(f"    {error}")
        except Exception as exc:  # pylint: disable=broad-except
            error = f"Training failed: {exc}"
            print(error)

        trial_result = TrialResult(
            trial_id=f"trial_{idx:03d}",
            overrides=overrides,
            reward_mean=reward_mean,
            reward_std=reward_std,
            checkpoint_path=checkpoint_path,
            run_dir=str(run_dir),
            error=error,
        )

        results.append(trial_result)
        save_summary(summary_path, results)

        # Report results to Optuna for Bayesian optimization
        if args.strategy == "bayesian" and optuna_trial:
            if not args.enable_multifidelity:  # Multi-fidelity already reports to Optuna
                if error is None and reward_mean is not None:
                    # Use risk-adjusted score as the objective
                    objective_value = calculate_risk_adjusted_score(reward_mean, reward_std or 0.0, args.risk_tolerance)
                    optuna_trial.report(objective_value, step=0)
                else:
                    # Report failure
                    optuna_trial.report(-float('inf'), step=0)
            elif error and "pruned" not in error.lower():
                # Report actual failures (not pruning) for multi-fidelity
                optuna_trial.report(-float('inf'), step=0)

        if error is None:
            completed_overrides.add(override_key)

    if results:
        successful = [r for r in results if r.error is None and r.reward_mean is not None and r.reward_std is not None]
        if successful:
            best = max(successful, key=lambda r: calculate_risk_adjusted_score(r.reward_mean, r.reward_std, args.risk_tolerance))
            risk_adjusted_score = calculate_risk_adjusted_score(best.reward_mean, best.reward_std, args.risk_tolerance)
            print("=== Best configuration ===")
            print(json.dumps(
                {
                    "trial_id": best.trial_id,
                    "reward_mean": best.reward_mean,
                    "reward_std": best.reward_std,
                    "risk_adjusted_score": risk_adjusted_score,
                    "risk_tolerance": args.risk_tolerance,
                    "overrides": serialize_for_json(best.overrides),
                    "checkpoint_path": best.checkpoint_path,
                },
                indent=2,
            ))

            # Export best config if requested
            if args.export_best_config:
                export_best_config(best, base_rl_config, locomotion_checkpoint, args.export_best_config)
        else:
            print("No successful trials completed.")

    # Copy summary to example_data with descriptive filename
    if summary_path.exists():
        copy_summary_to_example_data(summary_path, args.env_name, run_root.name)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
