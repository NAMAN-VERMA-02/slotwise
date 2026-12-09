import numpy as np
import pytest

from slotwise.gridmap import GridMap, MapError, parallel_aisles
from slotwise.layout import Layout
from slotwise.routing import grid_route, pick_counts, route_length
from slotwise.sim import SimParams, energy_wh, simulate


def test_preset_rebuilds_the_benchmark_layout_exactly():
    lay = Layout(n_aisles=6, bays=10)
    grid = parallel_aisles(n_aisles=6, bays=10)
    assert grid.n_faces == lay.n_faces
    rng = np.random.default_rng(0)
    for _ in range(200):
        (a1, a2), (y1, y2) = rng.integers(0, 6, 2), rng.integers(0, lay.length + 1, 2)
        p, q = (a1, int(y1)), (a2, int(y2))
        to_grid = lambda pt: (pt[0] * lay.pitch + 1, pt[1])  # noqa: E731
        assert grid.dist(to_grid(p), to_grid(q)) == lay.dist(p, q)


@pytest.mark.parametrize("rows,msg", [
    (["..#", "D."], "same"),
    (["D.#", "..Q"], "unknown"),
    (["..#", "..."], "drop point"),
    (["D..", "..."], "no rack"),
    (["D.X#"], "cannot be reached"),
])
def test_bad_maps_are_refused_with_a_reason(rows, msg):
    with pytest.raises(MapError, match=msg):
        GridMap(rows)


def test_narrow_cells_are_walled_in_on_one_axis():
    grid = GridMap(["D....", "#.#..", "#.#..", "....."])
    assert grid.is_narrow((1, 1))      # rack left and right
    assert not grid.is_narrow((3, 1))  # open floor on its right
    assert GridMap(["D.", "#.", ".."]).is_narrow((1, 1))  # the map edge counts as a wall
    assert not grid.is_narrow((1, 3))  # cross aisle
    assert not grid.is_narrow((0, 0))  # drop points never count as narrow


def test_grid_route_picks_everything_and_drops_at_the_nearest_drop():
    grid = parallel_aisles(n_aisles=4, bays=8, drops="both")
    rng = np.random.default_rng(1)
    for policy in ("nearest", "tsp"):
        for _ in range(20):
            picks = pick_counts(grid, rng.choice(grid.n_faces, 6, replace=False))
            route = grid_route(grid, grid.depot, picks, policy)
            assert {p for p, n in route if n} == set(picks)
            last_pick = [p for p, n in route if n][-1]
            assert route[-1][0] == grid.nearest_drop(last_pick)


def test_two_opt_is_never_worse_than_greedy():
    grid = parallel_aisles(n_aisles=6, bays=10)
    rng = np.random.default_rng(2)
    for _ in range(30):
        picks = pick_counts(grid, rng.choice(grid.n_faces, 8, replace=False))
        greedy = route_length(grid, grid_route(grid, grid.depot, picks, "nearest"))
        assert route_length(grid, grid_route(grid, grid.depot, picks, "tsp")) <= greedy


def two_aisle_jam():
    """Two narrow aisles; every order picks deep in the left one, so the
    second picker can either queue behind the first or go round the right one."""
    rows = ["D....",
            "#.#.#",
            "#.#.#",
            "#.#.#",
            "#.#.#",
            "....."]
    grid = GridMap(rows)
    deep = grid.racks.index((0, 4))  # access (1, 4), deep in the left aisle
    mid = grid.racks.index((0, 2))
    return grid, [mid, deep]


def run(grid, faces, reroute, pickers=2, orders=6):
    picks = pick_counts(grid, faces)
    routes = [(lambda start, p=picks: grid_route(grid, start, p, "tsp"), len(faces))] * orders
    return simulate(grid, routes, pickers, SimParams(pick_s=30, shift_s=10_000, reroute=reroute))


def test_rerouting_cuts_waiting_when_a_detour_exists():
    grid, faces = two_aisle_jam()
    off, on = run(grid, faces, False), run(grid, faces, True)
    assert off.orders == on.orders == 6
    assert on.reroutes > 0
    assert on.wait_s < off.wait_s
    assert on.ticks <= off.ticks


def test_energy_counts_distance_stops_and_idle_draw():
    grid, faces = two_aisle_jam()
    res = run(grid, faces, False, pickers=1, orders=1)
    p = SimParams()
    expected = p.move_wh_per_m * res.distance + p.start_wh * res.starts + p.idle_w / 3600 * res.active_s
    assert energy_wh(res, p) == pytest.approx(expected)
    assert res.starts >= 2  # leaves the depot, leaves each pick
