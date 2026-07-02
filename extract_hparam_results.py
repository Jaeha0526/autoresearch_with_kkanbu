#!/usr/bin/env python3
"""
Extract hyperparameter search results into a consolidated CSV file.

This script extracts trial results from all hyperparameter search experiments,
including completed trials and any available individual trial data from older runs
without summary.json files. It creates a well-organized CSV with hyperparameters,
rewards, and metadata.
"""

import json
import csv
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd
import argparse


def extract_summary_results(summary_path: Path) -> List[Dict[str, Any]]:
    """Extract results from a summary.json file."""
    if not summary_path.exists():
        return []

    with open(summary_path, 'r') as f:
        data = json.load(f)

    results = []
    for trial in data:
        if trial.get('error') is None and trial.get('reward_mean') is not None:
            result = {
                'experiment_name': summary_path.parent.name,
                'trial_id': trial['trial_id'],
                'reward_mean': trial['reward_mean'],
                'reward_std': trial['reward_std'],
                'checkpoint_path': trial.get('checkpoint_path', ''),
                'run_dir': trial.get('run_dir', ''),
            }

            # Extract hyperparameters
            overrides = trial.get('overrides', {})
            for param, value in overrides.items():
                if param == 'network_factory.policy_hidden_layer_sizes':
                    # Convert list to string representation for CSV
                    result[f'hparam_{param}'] = str(value)
                else:
                    result[f'hparam_{param}'] = value

            results.append(result)

    return results


def extract_individual_trial_results(exp_dir: Path) -> List[Dict[str, Any]]:
    """Extract results from individual trial directories when no summary.json exists."""
    results = []

    # Look for trial directories
    trial_dirs = [d for d in exp_dir.iterdir() if d.is_dir() and d.name.startswith('trial_')]

    for trial_dir in sorted(trial_dirs):
        # Look for training progress or results in checkpoint directories
        checkpoint_dirs = []
        if (trial_dir / 'checkpoints').exists():
            checkpoint_dirs = list((trial_dir / 'checkpoints').iterdir())

        if checkpoint_dirs:
            # Get the latest checkpoint directory
            latest_checkpoint = max(checkpoint_dirs, key=lambda x: x.name)
            progress_file = latest_checkpoint / 'training_progress.json'

            if progress_file.exists():
                try:
                    with open(progress_file, 'r') as f:
                        progress_data = json.load(f)

                    # Extract reward information from progress data
                    reward_mean = progress_data.get('eval/episode_reward')
                    reward_std = progress_data.get('eval/episode_reward_std')

                    if reward_mean is not None:
                        result = {
                            'experiment_name': exp_dir.name,
                            'trial_id': trial_dir.name,
                            'reward_mean': reward_mean,
                            'reward_std': reward_std or 0.0,
                            'checkpoint_path': str(latest_checkpoint),
                            'run_dir': str(trial_dir),
                        }

                        # Try to extract hyperparameters from config if available
                        config_file = latest_checkpoint / 'ppo_network_config.json'
                        if config_file.exists():
                            with open(config_file, 'r') as f:
                                config_data = json.load(f)

                            # Extract relevant hyperparameters from config
                            # Note: This might not capture all search space parameters
                            # as they may not all be saved in the checkpoint config
                            if 'policy_hidden_layer_sizes' in config_data:
                                result['hparam_network_factory.policy_hidden_layer_sizes'] = str(config_data['policy_hidden_layer_sizes'])

                        results.append(result)

                except (json.JSONDecodeError, KeyError) as e:
                    print(f"Warning: Could not parse data from {progress_file}: {e}")
                    continue

    return results


def consolidate_results(hparam_search_dir: Path) -> List[Dict[str, Any]]:
    """Consolidate results from all experiment directories."""
    all_results = []

    # Find all experiment directories
    exp_dirs = [d for d in hparam_search_dir.iterdir() if d.is_dir() and d.name.startswith('Go1NavigationEnv_')]

    for exp_dir in exp_dirs:
        print(f"Processing experiment: {exp_dir.name}")

        # First try to get results from summary.json
        summary_path = exp_dir.parent / 'summary.json'
        if summary_path.exists():
            # Check if this summary file covers this experiment
            with open(summary_path, 'r') as f:
                summary_data = json.load(f)

            # Check if any results point to this experiment directory
            exp_results = []
            for trial in summary_data:
                if trial.get('run_dir') and exp_dir.name in trial['run_dir']:
                    exp_results.append(trial)

            if exp_results:
                print(f"  Found {len(exp_results)} trials in summary.json")
                # Create a temporary summary for this experiment
                temp_summary = exp_dir / 'temp_summary.json'
                with open(temp_summary, 'w') as f:
                    json.dump(exp_results, f)
                results = extract_summary_results(temp_summary)
                temp_summary.unlink()  # Clean up
                all_results.extend(results)
                continue

        # Check for experiment-specific summary file
        exp_summary = exp_dir / 'summary.json'
        if exp_summary.exists():
            print(f"  Found experiment-specific summary.json")
            results = extract_summary_results(exp_summary)
            print(f"  Extracted {len(results)} successful trials")
            all_results.extend(results)
        else:
            # Extract from individual trial directories
            print(f"  No summary.json, extracting from individual trials...")
            results = extract_individual_trial_results(exp_dir)
            print(f"  Extracted {len(results)} trials from individual directories")
            all_results.extend(results)

    return all_results


def create_csv_output(results: List[Dict[str, Any]], output_path: Path):
    """Create a well-organized CSV file from the results."""
    if not results:
        print("No results to export.")
        return

    # Convert to DataFrame for easier manipulation
    df = pd.DataFrame(results)

    # Organize columns: metadata first, then hyperparameters, then metrics
    metadata_cols = ['experiment_name', 'trial_id', 'run_dir', 'checkpoint_path']
    metric_cols = ['reward_mean', 'reward_std']
    hparam_cols = [col for col in df.columns if col.startswith('hparam_')]

    # Calculate risk-adjusted score (using 0.5 risk tolerance as default)
    df['risk_adjusted_score'] = df['reward_mean'] - 0.5 * df['reward_std']
    metric_cols.append('risk_adjusted_score')

    # Reorder columns
    ordered_cols = metadata_cols + metric_cols + sorted(hparam_cols)
    df = df.reindex(columns=ordered_cols)

    # Sort by risk-adjusted score (best first)
    df = df.sort_values('risk_adjusted_score', ascending=False)

    # Save to CSV
    df.to_csv(output_path, index=False)

    # Print summary
    print(f"\nConsolidated Results Summary:")
    print(f"Total trials: {len(df)}")
    print(f"Experiments: {df['experiment_name'].nunique()}")
    print(f"Best trial: {df.iloc[0]['trial_id']} from {df.iloc[0]['experiment_name']}")
    print(f"Best reward: {df.iloc[0]['reward_mean']:.3f} ± {df.iloc[0]['reward_std']:.3f}")
    print(f"Best risk-adjusted score: {df.iloc[0]['risk_adjusted_score']:.3f}")
    print(f"\nSaved to: {output_path}")

    # Print unique hyperparameters found
    unique_hparams = set()
    for col in hparam_cols:
        param_name = col.replace('hparam_', '')
        unique_hparams.add(param_name)

    print(f"\nHyperparameters found: {sorted(unique_hparams)}")


def main():
    parser = argparse.ArgumentParser(description="Extract hyperparameter search results to CSV")
    parser.add_argument(
        "--hparam-dir",
        default="data/navigation/hparam_search",
        help="Directory containing hyperparameter search results"
    )
    parser.add_argument(
        "--output",
        default="example_data/hparam_search_results.csv",
        help="Output CSV file path"
    )

    args = parser.parse_args()

    hparam_dir = Path(args.hparam_dir)
    output_path = Path(args.output)

    if not hparam_dir.exists():
        print(f"Error: Hyperparameter search directory not found: {hparam_dir}")
        return 1

    # Create output directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Extracting results from: {hparam_dir}")
    print(f"Output file: {output_path}")

    # Consolidate all results
    all_results = consolidate_results(hparam_dir)

    if not all_results:
        print("No successful trials found.")
        return 1

    # Create CSV output
    create_csv_output(all_results, output_path)

    return 0


if __name__ == "__main__":
    exit(main())