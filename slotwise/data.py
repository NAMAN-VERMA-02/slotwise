"""Load the Instacart orders and derive what the slotting agent learns from.

Instacart's own split is used as a time-honest hold-out: ``prior`` orders are
each customer's history (slotting learns velocity and co-occurrence from
them), ``train`` orders are each customer's *next* order (replayed in the
benchmark, never seen by the slotting agent).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


@dataclass
class Catalog:
    product_ids: np.ndarray  # sku index -> Instacart product_id
    names: list[str]
    aisle_ids: np.ndarray
    department_ids: np.ndarray

    @property
    def n(self) -> int:
        return len(self.product_ids)


@dataclass
class Orders:
    """Orders as a CSR-style ragged array of SKU indices."""
    order_ids: np.ndarray
    offsets: np.ndarray  # order i spans skus[offsets[i]:offsets[i+1]]
    skus: np.ndarray

    def __len__(self) -> int:
        return len(self.order_ids)

    def __getitem__(self, i: int) -> np.ndarray:
        return self.skus[self.offsets[i]:self.offsets[i + 1]]

    def sample(self, n: int, seed: int) -> "Orders":
        if n >= len(self):
            return self
        rows = np.sort(np.random.default_rng(seed).choice(len(self), n, replace=False))
        parts = [self[i] for i in rows]
        offsets = np.concatenate([[0], np.cumsum([len(p) for p in parts])])
        return Orders(self.order_ids[rows], offsets, np.concatenate(parts))


def load_catalog(raw: Path) -> Catalog:
    p = pd.read_csv(raw / "products.csv").sort_values("product_id")
    return Catalog(p.product_id.to_numpy(), p.product_name.tolist(),
                   p.aisle_id.to_numpy(), p.department_id.to_numpy())


def load_orders(raw: Path, split: str, catalog: Catalog) -> Orders:
    """split is 'prior' (history) or 'train' (held-out next orders)."""
    lines = pd.read_csv(raw / f"order_products__{split}.csv",
                        usecols=["order_id", "product_id"],
                        dtype={"order_id": np.int32, "product_id": np.int32})
    order = lines.order_id.to_numpy()
    product = lines.product_id.to_numpy()
    del lines
    if (order[1:] < order[:-1]).any():  # the release files are sorted; keep memory low if so
        idx = np.argsort(order, kind="stable")
        order, product = order[idx], product[idx]
    lut = np.full(catalog.product_ids.max() + 1, -1, dtype=np.int32)
    lut[catalog.product_ids] = np.arange(catalog.n, dtype=np.int32)
    sku = lut[product]
    order_ids, starts = np.unique(order, return_index=True)
    offsets = np.append(starts, len(order))
    return Orders(order_ids, offsets, sku)


def velocity(orders: Orders, n_skus: int) -> np.ndarray:
    """Order lines per SKU in the history."""
    return np.bincount(orders.skus, minlength=n_skus)


def cooccurrence(orders: Orders, n_skus: int, min_count: int = 2) -> sparse.csr_matrix:
    """How many orders contain each pair of SKUs.

    The diagonal and pairs seen fewer than ``min_count`` times are dropped:
    one-off pairs are noise and would otherwise dominate memory.
    """
    rows = np.repeat(np.arange(len(orders), dtype=np.int32), np.diff(orders.offsets))
    x = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, orders.skus)),
                          shape=(len(orders), n_skus))
    del rows
    x.data[:] = 1  # a product listed twice in one order still counts once
    c = (x.T @ x).tocsr()
    del x
    # Zero in place (setdiag would copy the whole matrix).
    c.data[c.data < min_count] = 0
    for sku in range(n_skus):
        row = slice(c.indptr[sku], c.indptr[sku + 1])
        c.data[row][c.indices[row] == sku] = 0
    c.eliminate_zeros()
    return c
