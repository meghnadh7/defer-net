"""Pre-download HAM10000 to the local HuggingFace cache before the training job starts."""

import argparse
from datasets import load_dataset


def download(dataset_name: str = "marmal88/skin_cancer"):
    print(f"Downloading {dataset_name} from HuggingFace Hub...")
    ds = load_dataset(dataset_name)
    print(f"Dataset loaded: {ds}")
    print(f"Number of samples: {len(ds['train'])}")
    print(f"Features: {ds['train'].features}")
    print("Download complete. Dataset cached locally.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="marmal88/skin_cancer")
    args = parser.parse_args()
    download(args.dataset)
