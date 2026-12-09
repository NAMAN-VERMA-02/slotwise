"""Download the Instacart Online Grocery Shopping Dataset 2017.

The dataset is not redistributed in this repo (Instacart released it for
non-commercial use; see README "Data"). This script fetches the original CSVs
from a public Hugging Face mirror, pinned to one revision, and checks each
file's byte size against the original release so a changed mirror is caught.

Usage:  python scripts/download_instacart.py [--out data/raw]
Alternative source: https://www.kaggle.com/c/instacart-market-basket-analysis/data
"""
import argparse
import sys
import urllib.request
from pathlib import Path

REPO = "attik/Instacart-Market-Basket-Analysis"
REVISION = "ff7fd3515d570a606635dfc263cf65216af57713"
# Byte sizes of the original 2017 release files.
FILES = {
    "aisles.csv": 2603,
    "departments.csv": 270,
    "products.csv": 2166953,
    "orders.csv": 108968645,
    "order_products__train.csv": 24680147,
    "order_products__prior.csv": 577550706,
}


def download(name: str, size: int, out: Path) -> None:
    target = out / name
    if target.exists() and target.stat().st_size == size:
        print(f"ok   {name} (already present)")
        return
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}"
    part = target.with_suffix(".part")
    print(f"get  {name} ({size / 1e6:.1f} MB)")
    with urllib.request.urlopen(url) as resp, open(part, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    if part.stat().st_size != size:
        part.unlink()
        sys.exit(f"size mismatch for {name}: mirror changed, refusing to use it")
    part.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw")
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for name, size in FILES.items():
        download(name, size, out)
    print("done")


if __name__ == "__main__":
    main()
