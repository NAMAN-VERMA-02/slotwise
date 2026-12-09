"""End-to-end checks on the committed sample of real Instacart orders."""
from pathlib import Path

import numpy as np
import pytest

from slotwise import data
from slotwise.experiment import STRATEGIES, build_world, order_routes
from slotwise.routing import route_length
from slotwise.sim import SimParams, simulate

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture(scope="module")
def world():
    return build_world(SAMPLE, heldout_n=10_000, cooc_orders=10_000, seed=0)


def test_loader_keeps_every_line_and_maps_products():
    catalog = data.load_catalog(SAMPLE)
    prior = data.load_orders(SAMPLE, "prior", catalog)
    assert prior.offsets[-1] == len(prior.skus)
    assert prior.skus.min() >= 0  # every product resolved to a SKU
    assert np.all(np.diff(prior.order_ids) > 0)


def test_cooccurrence_is_symmetric_without_diagonal():
    catalog = data.load_catalog(SAMPLE)
    c = data.cooccurrence(data.load_orders(SAMPLE, "prior", catalog), catalog.n)
    assert abs(c - c.T).max() == 0
    assert c.diagonal().sum() == 0
    assert c.data.min() >= 2


def test_held_out_orders_are_not_in_the_history(world):
    catalog = data.load_catalog(SAMPLE)
    prior = data.load_orders(SAMPLE, "prior", catalog)
    assert not set(prior.order_ids) & set(world.heldout.order_ids)


def mean_distance(world, strategy, policy="tsp"):
    rows = range(len(world.heldout))
    return np.mean([route_length(world.layout, r) for r, _ in order_routes(world, strategy, policy, rows)])


def test_learned_slotting_beats_random_on_held_out_orders(world):
    random_m = mean_distance(world, "random")
    assert mean_distance(world, "abc") < random_m
    assert mean_distance(world, "cooccurrence") < random_m


def test_agent_run_finishes_the_workload(world):
    for strategy in STRATEGIES:
        res = simulate(world.layout, order_routes(world, strategy, "largest_gap", range(40)), 4,
                       SimParams(shift_s=10 ** 6))
        assert res.orders == 40
        assert res.lines == sum(len(world.heldout[i]) for i in range(40))
