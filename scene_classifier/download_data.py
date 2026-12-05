"""Download and validate the Intel Image Classification dataset from Kaggle."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


DEFAULT_DATASET = "puneet6060/intel-image-classification"
REQUIRED_SPLITS = ("seg_train", "seg_test")


def _has_expected_layout(directory: Path) -> bool:
    return all((directory / split).is_dir() for split in REQUIRED_SPLITS)


def download_dataset(dataset: str, destination: str | Path, force: bool = False) -> Path:
    """Fetch, extract, and verify the dataset using Kaggle's authenticated Python API."""
    destination = Path(destination).expanduser().resolve()
    if _has_expected_layout(destination) and not force:
        print(f"Dataset already available at {destination}")
        return destination

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:
        raise RuntimeError("Install dependencies first: pip install -r requirements.txt") from exc

    destination.mkdir(parents=True, exist_ok=True)
    api = KaggleApi()
    try:
        api.authenticate()
        api.dataset_download_files(dataset, path=str(destination), force=force, quiet=False, unzip=True)
    except Exception as exc:
        raise RuntimeError(
            "Kaggle authentication or download failed. Create an API token in your Kaggle "
            "account and set KAGGLE_USERNAME and KAGGLE_KEY before running this script."
        ) from exc

    # The selected dataset normally extracts directly to destination. This also supports
    # an archive that adds one enclosing directory.
    if _has_expected_layout(destination):
        return destination
    candidates = [path.parent for path in destination.rglob("seg_train") if _has_expected_layout(path.parent)]
    if len(candidates) == 1:
        return candidates[0]
    raise RuntimeError(
        f"Download completed but seg_train and seg_test were not found under {destination}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", default="data/intel", help="Directory for the extracted dataset")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Kaggle dataset identifier")
    parser.add_argument("--force", action="store_true", help="Download again even if the dataset is present")
    args = parser.parse_args()
    try:
        location = download_dataset(args.dataset, args.destination, args.force)
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(f"Dataset is ready at {location}")


if __name__ == "__main__":
    main()
