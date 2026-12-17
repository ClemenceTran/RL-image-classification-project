# Intel Scene Data + Classifier

This component prepares the Intel Image Classification dataset and trains a reproducible
six-class image classifier. It is deliberately independent of the reinforcement-learning
environment: the RL agent can later call `load_classifier()` and score its selected crop.

## Download the dataset from code

Create a Kaggle API token in your Kaggle account, then set its values as environment variables:

```bash
export KAGGLE_USERNAME="your-kaggle-username"
export KAGGLE_KEY="your-kaggle-api-key"
```

Run the included Python downloader. It authenticates with Kaggle, downloads, extracts, and
checks the dataset layout automatically:

```bash
python3 -m scene_classifier.download_data --destination data/intel
```

After it finishes, the dataset is arranged as:

```text
data/intel/
  seg_train/
    buildings/ forest/ glacier/ mountain/ sea/ street/
  seg_test/
    buildings/ forest/ glacier/ mountain/ sea/ street/
```

`seg_train` is split deterministically into train and validation subsets. If your data has
`train`, `val`, and `test` directories instead, that layout is also supported.

## Install and train

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m scene_classifier.download_data --destination data/intel
python3 -m scene_classifier.train --data-dir data/intel --epochs 12 --output-dir outputs/baseline
```

The best checkpoint is saved as `outputs/baseline/best.pt`; `metrics.json` records validation
and test metrics. Use `--no-pretrained` if downloading ImageNet weights is not possible.

## Evaluate a checkpoint

```bash
python3 -m scene_classifier.train --data-dir data/intel --evaluate outputs/baseline/best.pt
```

The labels are always ordered as: `buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`.


## Region-selection environment (`env.py`)

`RegionSelectionEnv` is a Gymnasium environment. One episode is one image. The agent moves
and shrinks a crop window, and a frozen classifier scores each crop.

- Observation: current crop, 224 x 224 x 3 uint8 (no label, no window coordinates).
- Actions: 0 up, 1 down, 2 left, 3 right, 4 shrink, 5 select (ends the episode).
- Reward modes: `improvement` (default), `flip`, `bonus`.
- Termination: `max_steps`, `no_improve`, `since_best`.
- `eval_mode=True`: the classifier's own confidence drives window selection and stopping, so the
  ground-truth label never guides the agent (used for validation and test).

```bash
python test_random_agent.py     # random-action check of the environment
```

## SARSA agent (`sarsa_agent.py`)

On-policy one-step SARSA with a small CNN (input: crop reduced to 56 x 56, output: 6 action values)
and an epsilon-greedy policy. Requires `data/intel` and `outputs/baseline/best.pt`
(see the sections above).

```bash
# train (about 3 minutes on a CPU); logs, best.pt and last.pt go to outputs/sarsa/
python train_sarsa.py --episodes 3000

# test on the 3,000 test images: full image vs random actions vs SARSA
python evaluate_sarsa.py --agent outputs/sarsa/best.pt

# learning curves -> outputs/sarsa/learning_curves.png
python plot_training.py
```

Useful options of `train_sarsa.py`: `--lr`, `--gamma`, `--eps-start`, `--eps-end`,
`--eps-decay-frac`, `--episodes`, `--max-steps`, `--termination`, `--reward-mode`,
`--move-frac`, `--shrink-factor`, `--min-frac`, `--output-dir`, `--seed`. Use one
`--output-dir` per experiment, and pass the same `--reward-mode` to `evaluate_sarsa.py`.

Results (seed 0, label-free test on 3,000 images): in every run tried (improvement, flip and bonus
rewards, learning rate 0.0001 and 0.001, discount factor 0.9 and 0.99) the agent learned to select
the full image immediately, so it matches the baseline (93.67% accuracy). See the project report.
