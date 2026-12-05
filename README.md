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

