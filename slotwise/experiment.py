"""Shared setup for the benchmark and the UI export: data -> slotting plans."""
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import data, slotting
from .layout import Layout
from .routing import POLICIES, pick_counts

STRATEGIES = ("random", "category", "abc", "cooccurrence")


@dataclass
class World:
    layout: Layout
    catalog: data.Catalog
    heldout: data.Orders
    velocity: np.ndarray
    plans: dict  # strategy -> face_of_sku
    timings: dict  # step -> seconds
    n_prior: int


def build_world(raw: Path, heldout_n: int, cooc_orders: int, seed: int,
                layout: Layout = Layout()) -> World:
    timings = {}
    t = time.perf_counter()
    catalog = data.load_catalog(raw)
    prior = data.load_orders(raw, "prior", catalog)
    heldout = data.load_orders(raw, "train", catalog).sample(heldout_n, seed)
    timings["load"] = time.perf_counter() - t

    t = time.perf_counter()
    velocity = data.velocity(prior, catalog.n)
    cooc = data.cooccurrence(prior.sample(cooc_orders, seed), catalog.n)
    n_prior = len(prior)
    del prior  # ~260 MB; nothing below needs it
    timings["learn"] = time.perf_counter() - t

    rng = np.random.default_rng(seed)
    plans = {}
    for name in STRATEGIES:
        t = time.perf_counter()
        if name == "random":
            plans[name] = slotting.random_slotting(layout, catalog.n, rng)
        elif name == "category":
            plans[name] = slotting.category_slotting(layout, catalog.department_ids, catalog.aisle_ids)
        elif name == "abc":
            plans[name] = slotting.abc_slotting(layout, velocity, rng)
        else:
            plans[name] = slotting.cooccurrence_slotting(layout, velocity, cooc)
        timings[f"slot_{name}"] = time.perf_counter() - t
    return World(layout, catalog, heldout, velocity, plans, timings, n_prior)


def order_routes(world: World, strategy: str, policy: str, rows):
    """Yield (route, n_lines) for the held-out orders at the given rows."""
    plan, route_fn = world.plans[strategy], POLICIES[policy]
    for i in rows:
        skus = world.heldout[i]
        yield route_fn(world.layout, pick_counts(world.layout, plan[skus])), len(skus)
