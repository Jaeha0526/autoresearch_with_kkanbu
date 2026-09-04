# autoresearch_with_kkanbu

Code and full research artifacts for
**"An AI Scientist that Doesn't Drift: Taste, Structure, and Falsifiable
Findings in a Quadruped Navigation Research Loop"**
(ICML 2026 Workshop on AI for Science).

An autonomous research loop for studying obstacle-density generalization in
quadruped navigation, run twice as a controlled ablation: once with
**kkanbu**, a preference oracle holding one researcher's taste as a typed
knowledge graph, and once with no taste artifact at all.

> This is the **public release** of the project: the minimal code substrate
> plus the complete research records of both ablation arms. Development
> happened in a separate private repository; cluster-specific context
> (filesystem paths, accounts, scratch locations) is masked here as
> `<...>` placeholders throughout the research records.

## What is in this repository

| Path | Contents |
|---|---|
| `src/` | Training, evaluation, and environment code (locomotion + navigation) |
| `autoresearch_round5a/` | The **with-kkanbu** arm: program description, experiment cards, brainstormer and websearch records, per-stream state, analysis tools |
| `autoresearch_round5b/` | The **without-kkanbu** arm: same structure, no oracle |
| `kkanbu/` | How to install the oracle and the frozen `scientist` profile snapshot the run used — see `kkanbu/README.md` |
| `experiment_for_paper/`, `docs/`, `tests/` | Supporting experiments, documentation, tests |

Every experiment card pairs a pre-registered prediction (immutable once the
experiment launches) with its measured outcome and mechanism analysis, so
each arm's full decision trail is readable from disk. Per-experiment git
worktrees are not included; each card records its branch and build notes.

The research protocol both arms followed — scoring rule, fair-comparison
envelope, subagent roster, seed protocol — is `autoresearch_round5a/program.md`
(reproduced, lightly masked, as an appendix of the paper).

## Setup

```bash
git clone https://github.com/Jaeha0526/autoresearch_with_kkanbu.git
cd autoresearch_with_kkanbu
source setup.sh      # first-time setup
source activate.sh   # every session: venv + CUDA/MuJoCo env vars
python src/locomotion/main.py list-envs   # verify
```

See the README files under `src/locomotion/` and `src/navigation/` for
per-module usage, and `docs/` for the hyperparameter-search and
privileged-imitation-learning guides.

## Demonstration data

The canonical expert-demonstration bundle (~2.7 GB) is a public Hugging Face
dataset; `data/` is not tracked in git:

```bash
pip install huggingface_hub
python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='eloisezeng/playground-test-v5-demos',
                  repo_type='dataset', local_dir='data/imitation/forest')
"
```

## The oracle

Install kkanbu and the frozen `scientist` profile per `kkanbu/README.md`.
The with-kkanbu arm consulted the oracle at four direction-setting
hand-offs (web-search direction, experiment design, analysis probes, and
gap synthesis), always with `learn=False` so the profile stayed frozen.
