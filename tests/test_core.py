import itertools

import numpy as np
import pytest
from scipy import sparse

from slotwise.layout import Layout
from slotwise.routing import (POLICIES, exact_length, largest_gap, pick_counts,
                              route_length, s_shape, tsp)
from slotwise.sim import SimParams, expand, simulate
from slotwise.slotting import (abc_classes, abc_slotting, category_slotting,
                               cooccurrence_clusters, cooccurrence_slotting,
                               random_slotting)

SMALL = Layout(n_aisles=6, bays=10, pitch=3, capacity=2)


def random_picks(rng, layout, n):
    faces = rng.choice(layout.n_faces, n, replace=False)
    return pick_counts(layout, faces)


# --- geometry -------------------------------------------------------------

def test_distance_goes_round_the_shorter_end():
    L = SMALL.length  # 11
    assert SMALL.dist((0, 2), (1, 3)) == 3 + 2 + 3  # via the front
    assert SMALL.dist((0, 9), (1, 10)) == 3 + (L - 9) + (L - 10)  # via the back
    assert SMALL.dist((2, 4), (2, 9)) == 5  # same aisle


@pytest.mark.parametrize("p,q", [((0, 0), (3, 7)), ((2, 9), (0, 1)), ((1, 5), (1, 2))])
def test_walk_matches_distance_and_is_unit_steps(p, q):
    cells = SMALL.walk(p, q)
    assert len(cells) == SMALL.dist(p, q)
    prev = (p[0] * SMALL.pitch, p[1])
    for c in cells:
        assert abs(c[0] - prev[0]) + abs(c[1] - prev[1]) == 1
        prev = c
    assert prev == (q[0] * SMALL.pitch, q[1])


def test_walk_never_cuts_through_racks():
    # Horizontal moves may only happen in a cross aisle.
    for p, q in itertools.product([(0, 3), (2, 8), (5, 1)], repeat=2):
        prev = (p[0] * SMALL.pitch, p[1])
        for c in SMALL.walk(p, q):
            if c[0] != prev[0]:
                assert c[1] in (0, SMALL.length)
            prev = c


# --- routing --------------------------------------------------------------

def visits_every_pick(route, picks):
    picked = {}
    for point, lines in route:
        picked[point] = picked.get(point, 0) + lines
    return {p: n for p, n in picked.items() if n} == picks


@pytest.mark.parametrize("policy", POLICIES.values())
def test_every_policy_picks_every_line_once_and_returns(policy):
    rng = np.random.default_rng(1)
    for n in (1, 2, 5, 12, 30):
        picks = random_picks(rng, SMALL, n)
        route = policy(SMALL, picks)
        assert route[0][0] == route[-1][0] == SMALL.depot
        assert visits_every_pick(route, picks)


def test_s_shape_single_aisle_goes_in_and_out():
    picks = {(2, 4): 1, (2, 7): 2}
    assert route_length(SMALL, s_shape(SMALL, picks)) == 2 * (6 + 7)


def test_largest_gap_beats_s_shape_when_picks_hug_the_ends():
    # Picks near the front and back of middle aisles: largest gap avoids the middle.
    picks = {(0, 5): 1, (2, 1): 1, (2, 10): 1, (3, 1): 1, (3, 10): 1, (5, 5): 1}
    assert route_length(SMALL, largest_gap(SMALL, picks)) < route_length(SMALL, s_shape(SMALL, picks))


def test_tsp_never_worse_than_heuristics_and_close_to_optimal():
    rng = np.random.default_rng(7)
    gaps = []
    for _ in range(60):
        picks = random_picks(rng, SMALL, int(rng.integers(2, 9)))
        t = route_length(SMALL, tsp(SMALL, picks))
        assert t <= route_length(SMALL, s_shape(SMALL, picks))
        assert t <= route_length(SMALL, largest_gap(SMALL, picks))
        opt = exact_length(SMALL, picks)
        assert t >= opt
        gaps.append(t / opt - 1)
    assert np.mean(gaps) < 0.02


def test_exact_matches_brute_force():
    picks = {(0, 3): 1, (2, 8): 1, (4, 2): 1, (5, 9): 1}
    pts = list(picks)
    brute = min(
        sum(SMALL.dist(a, b) for a, b in zip((SMALL.depot,) + perm, perm + (SMALL.depot,)))
        for perm in itertools.permutations(pts))
    assert exact_length(SMALL, picks) == brute


# --- slotting -------------------------------------------------------------

def test_every_strategy_places_every_sku_within_capacity():
    rng = np.random.default_rng(0)
    n = 200  # 240 slots
    vel = rng.integers(0, 50, n)
    cooc = sparse.random(n, n, density=0.05, random_state=0, format="csr")
    cooc = (cooc + cooc.T).tocsr()
    layouts = [
        random_slotting(SMALL, n, rng),
        category_slotting(SMALL, rng.integers(1, 5, n), rng.integers(1, 20, n)),
        abc_slotting(SMALL, vel, rng),
        cooccurrence_slotting(SMALL, vel, cooc),
    ]
    for face_of_sku in layouts:
        assert len(face_of_sku) == n
        assert np.bincount(face_of_sku, minlength=SMALL.n_faces).max() <= SMALL.capacity


def test_abc_classes_split_by_pick_share():
    vel = np.array([80, 10, 5, 3, 2])
    assert abc_classes(vel).tolist() == [0, 1, 1, 2, 2]


def test_abc_puts_fast_movers_nearer_the_depot():
    rng = np.random.default_rng(0)
    vel = np.arange(240)[::-1]
    face_of_sku = abc_slotting(SMALL, vel, rng)
    d = SMALL.face_depot_distance()[face_of_sku]
    cls = abc_classes(vel)
    assert d[cls == 0].max() <= d[cls == 2].min()


def test_clusters_keep_co_bought_skus_together():
    # Two cliques that are always bought together, and equal velocity.
    n = 8
    cooc = np.zeros((n, n))
    for group in ([0, 2, 4, 6], [1, 3, 5, 7]):
        for a, b in itertools.permutations(group, 2):
            cooc[a, b] = 10
    clusters = cooccurrence_clusters(sparse.csr_matrix(cooc), np.ones(n), sizes=[4, 4])
    assert sorted(map(sorted, map(list, clusters))) == [[0, 2, 4, 6], [1, 3, 5, 7]]


# --- simulation -----------------------------------------------------------

def one_order_routes(picks, policy=s_shape, copies=1):
    route = policy(SMALL, picks)
    return [(route, sum(picks.values()))] * copies


def test_single_picker_time_matches_hand_calculation():
    p = SimParams(pick_s=8, setup_s=20, shift_s=10_000)
    picks = {(1, 4): 2}
    res = simulate(SMALL, one_order_routes(picks), 1, p)
    walk = 2 * (3 + 4)
    assert res.orders == 1 and res.lines == 2 and res.distance == walk
    assert res.wait_s == 0
    cells, dwell = expand(SMALL, s_shape(SMALL, picks), p)
    assert sum(dwell) == 20 + 2 * 8 and len(cells) == walk + 1


def test_two_pickers_same_route_block_each_other():
    p = SimParams(shift_s=5_000)
    picks = {(1, 3): 1, (1, 6): 1, (1, 9): 1}
    one = simulate(SMALL, one_order_routes(picks, copies=10), 1, p)
    two = simulate(SMALL, one_order_routes(picks, copies=10), 2, p)
    assert one.orders == two.orders == 10
    assert one.wait_s == 0 and two.wait_s > 0
    assert two.forced_moves == 0


def test_head_on_meeting_resolves_without_deadlock():
    p = SimParams(shift_s=3_000)
    rng = np.random.default_rng(3)
    routes = []
    for _ in range(60):
        picks = random_picks(rng, SMALL, 6)
        routes.append((tsp(SMALL, picks), 6))
    res = simulate(SMALL, routes, 6, p)
    assert res.orders == 60
    assert res.forced_moves == 0
