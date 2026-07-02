"""
Optimize the hyperparameters for a given training config file.
"""
from datetime import datetime
import importlib
import os
import optuna
import json
from ml_collections import config_dict
import time
from typing import Any, Dict
import sys
import signal

import envs
from training.trainer import Trainer

def _get_config(config_path: str):
    config_path = config_path.replace("/", ".").replace(".py", "")
    config = importlib.import_module(config_path)
    return config

# === GLOBAL CONFIG ===
current_dir = os.getcwd()
# User sets the following variables

CONFIG_PATH = "configs/Go1NavigationForestEnvV5/privileged_rl/training_config.py"
HPARAM_CONFIG_PATH = "configs/Go1NavigationForestEnvV5/privileged_rl/hparam_config.py"
# HPARAM_CONFIG_PATH = "configs/Go1NavigationForestEnvV3/room_30_30/privileged_rl/hparam_config.py"
# STUDY_NAME = "Go1NavigationForestEnvV3_optuna_20251222_160022" # Set to None if you want to start a new study
# STUDY_LOG_DIR = f"{current_dir}/data/navigation/hparam_tuning/{STUDY_NAME}"
STUDY_NAME = None
STUDY_LOG_DIR = None

config = _get_config(CONFIG_PATH)
hparam_config = _get_config(HPARAM_CONFIG_PATH).HPARAM_CONFIG

env_name = config.ENV_NAME
env_config = config.ENV_CONFIG if config.ENV_CONFIG is not None else envs.get_default_config(env_name)
rl_config_base = config.RL_CONFIG
locomotion_checkpoint = config.LOCOMOTION_CHECKPOINT
restore_navigation_checkpoint = True if config.RESTORE_CHECKPOINT_PATH else False
log_path = config.HPARAM_LOG_PATH
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

locomotion_checkpoint = os.path.join(current_dir, locomotion_checkpoint)
rl_config_base.num_timesteps = hparam_config.num_timesteps
if config.RESTORE_CHECKPOINT_PATH is not None:
    rl_config_base.restore_checkpoint_path = f"{current_dir}/{config.RESTORE_CHECKPOINT_PATH}"
    print(f"Restoring training from checkpoint: {rl_config_base.restore_checkpoint_path}")

# === STUDY DIRECTORY & STORAGE (created ONCE) ===
if STUDY_NAME is None and STUDY_LOG_DIR is None:
    study_name = f"{env_name}_optuna_{timestamp}"
    study_log_dir = os.path.join(current_dir, log_path, study_name) 
else:
    study_name = STUDY_NAME
    study_log_dir = STUDY_LOG_DIR

os.makedirs(study_log_dir, exist_ok=True)
storage_path = os.path.join(study_log_dir, "optuna_study.db") 
storage_url = f"sqlite:///{storage_path}" 

print(f"Study directory: {study_log_dir}")
print(f"Persistent storage: {storage_url}")

# === OBJECTIVE FUNCTION ===
def objective(trial: optuna.Trial) -> float:
    # 1. Hyperparameters
    learning_rate_bounds = hparam_config.learning_rate_bounds
    entropy_bounds = hparam_config.entropy_bounds
    unroll_lengths = hparam_config.unroll_lengths
    gamma_bounds = hparam_config.gamma_bounds
    lam_bounds = hparam_config.lam_bounds

    lr = trial.suggest_float("lr", learning_rate_bounds[0], learning_rate_bounds[1], log=True)
    entropy = trial.suggest_float("entropy", entropy_bounds[0], entropy_bounds[1], log=True)
    unroll = trial.suggest_categorical("unroll", unroll_lengths)
    gamma = trial.suggest_float("gamma", gamma_bounds[0], gamma_bounds[1])
    lam = trial.suggest_float("lam", lam_bounds[0], lam_bounds[1])
    lam = min(lam, gamma)  # λ ≤ γ constraint

    # 2. Keep batch size constant for fair comparison
    num_envs = rl_config_base.num_envs
    batch_size = num_envs * unroll

    # 3. Update RL config for this trial  
    updates = {
        "num_evals": 1,
        "learning_rate": lr,
        "entropy_cost": entropy,
        "unroll_length": unroll,
        "batch_size": batch_size,
        "discounting": gamma,
        "gae_lambda": lam,
    }

    trial_rl_config = rl_config_base.copy_and_resolve_references()
    trial_rl_config.update(updates)

    # 6. Train
    trainer = Trainer(
        env_name=env_name,
        env_config=env_config,
        rl_config=trial_rl_config,
        locomotion_checkpoint=locomotion_checkpoint,
    )

    make_inference_fn, params, metrics = trainer.train()

    # Return metric to optimize
    reward = metrics["eval/episode_reward"]
    trial.report(reward, step=0)  # Optional: for pruning
    return reward

# === GRACEFUL SHUTDOWN HANDLER ===
def save_and_exit(signum=None, frame=None):
    print("\n\nSIGINT received. Saving study and exiting gracefully...")
    if 'study' in globals():
        # Final save of best params
        try:
            best_params = study.best_params
            best_value = study.best_value

            results = {
                "study_metadata": {
                    "study_name": study_name,
                    "completed_trials": len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
                    "best_trial_id": study.best_trial.number if study.trials else None,
                    "best_value": best_value,
                    "timestamp": timestamp,
                    "interrupted": True,
                    "interrupted_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                },
                "best_params": best_params,
                "hparam_config": hparam_config.to_dict(),
            }

            interrupt_path = os.path.join(study_log_dir, "INTERRUPTED_best_params.json")
            with open(interrupt_path, 'w') as f:
                json.dump(results, f, indent=4)
            print(f"INTERRUPTED results saved to: {interrupt_path}")
        except Exception as e:
            print(f"Could not save final results: {e}")

    print("You can safely resume with the same command anytime.")
    print(f"Resume command:\n    optuna-dashboard {storage_url}")
    sys.exit(0)


# Register Ctrl+C handler
signal.signal(signal.SIGINT, save_and_exit)
signal.signal(signal.SIGTERM, save_and_exit)

# === MAIN OPTIMIZATION (SAFE & RESUMABLE) ===
def main():
    global study

    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        storage=storage_url,
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=20),
        sampler=optuna.samplers.TPESampler(seed=42, multivariate=True),
    )

    print(f"Loaded/created study: {study_name}")
    print(f"Completed trials so far: {len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])}")
    print(f"Best trial so far: {study.best_trial.number if study.trials else 'None'}")
    print("Press Ctrl+C anytime to stop safely — nothing will be lost!")

    try:
        start_time = time.time()
        study.optimize(
            objective,
            n_trials=hparam_config.num_trials,
            show_progress_bar=True,
            n_jobs=1,
            gc_after_trial=True,
            callbacks=[lambda study, trial: None]  # keep for future
        )
        time_elapsed = time.time() - start_time

        # Final save on clean finish
        best_params = study.best_params
        best_value = study.best_value

        results = {
            "study_metadata": {
                "study_name": study_name,
                "completed_trials": len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
                "total_trials": len(study.trials),
                "time_elapsed_seconds": time_elapsed,
                "best_trial_id": study.best_trial.number,
                "best_value": best_value,
                "finished_cleanly": True,
            },
            "best_params": best_params,
            "hparam_config": hparam_config.to_dict(),
        }

        final_path = os.path.join(study_log_dir, "best_params.json")
        with open(final_path, 'w') as f:
            json.dump(results, f, indent=4)

        study_df = study.trials_dataframe()
        study_df.to_csv(os.path.join(study_log_dir, "trials.csv"), index=False)

        print(f"\nOptimization FINISHED successfully!")
        print(f"Final results: {final_path}")
        print(f"Launch dashboard:\n    optuna-dashboard {storage_url}")

    except KeyboardInterrupt:
        save_and_exit()

if __name__ == "__main__":
    main()