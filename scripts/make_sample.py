"""Cut a small sample of the real Instacart files into data/sample/ for tests.

Takes the first prior and train order lines (the files are sorted by
order_id) and only the products they mention. Reading with ``nrows`` keeps
this cheap. Usage: python scripts/make_sample.py
"""
from pathlib import Path

import pandas as pd

RAW, OUT = Path("data/raw"), Path("data/sample")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    prior = pd.read_csv(RAW / "order_products__prior.csv", nrows=20_000)
    train = pd.read_csv(RAW / "order_products__train.csv", nrows=3_000)
    # Drop the last order of each cut: it may be truncated mid-order.
    prior = prior[prior.order_id != prior.order_id.iloc[-1]]
    train = train[train.order_id != train.order_id.iloc[-1]]
    used = set(prior.product_id) | set(train.product_id)
    products = pd.read_csv(RAW / "products.csv")
    products[products.product_id.isin(used)].to_csv(OUT / "products.csv", index=False)
    prior.to_csv(OUT / "order_products__prior.csv", index=False)
    train.to_csv(OUT / "order_products__train.csv", index=False)
    print(f"{prior.order_id.nunique()} prior orders, {train.order_id.nunique()} held-out orders, "
          f"{len(used)} products -> {OUT}")


if __name__ == "__main__":
    main()
