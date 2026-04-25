from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from src.utils.config import load_config


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with dest.open("wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as pbar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    url = cfg["data"]["stocknet_repo_url"]

    external_dir = Path("data/external")
    zip_path = external_dir / "stocknet-dataset-master.zip"
    extract_dir = Path(cfg["data"]["stocknet_extract_dir"])

    if extract_dir.exists():
        print(f"Dataset already extracted at {extract_dir}")
        return

    if not zip_path.exists():
        print(f"Downloading StockNet dataset from {url}")
        download_file(url, zip_path)
    else:
        print(f"Using existing archive: {zip_path}")

    print(f"Extracting to {external_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(external_dir)

    if not extract_dir.exists():
        raise RuntimeError(f"Expected extraction directory not found: {extract_dir}")

    print("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    main(args.config)
