"""Picker routing policies for a single-block parallel-aisle layout.

A route is a list of stops ``(point, lines)``: the picker walks the shortest
path between consecutive stops and picks ``lines`` order lines at each one.
Stops with ``lines == 0`` are turning points (aisle ends) that force the walk
a policy prescribes. Every route starts and ends at the depot.

Policies:
  * S-shape: fully traverse every aisle that has a pick, alternating direction.
  * Largest gap: traverse the first and last aisle; in the others, reach each
    pick from whichever cross aisle avoids the largest empty stretch.
  * TSP: 2-opt on true shortest-path distances, started from both heuristic
    tours, so it is never longer than either of them.
  * Exact: Held-Karp dynamic programme, only for small orders (tests/bench).
"""
from collections import Counter
from itertools import combinations

from .layout import Layout, Point

Stop = tuple[Point, int]


def route_length(layout: Layout, route: list[Stop]) -> int:
    return sum(layout.dist(a[0], b[0]) for a, b in zip(route, route[1:]))


def pick_counts(layout: Layout, faces) -> dict[Point, int]:
    """Order lines per pick point (two faces facing each other share a point)."""
    return Counter(layout.face_point(int(f)) for f in faces)


def _by_aisle(picks: dict[Point, int]) -> dict[int, list[int]]:
    aisles: dict[int, list[int]] = {}
    for a, y in picks:
        aisles.setdefault(a, []).append(y)
    return {a: sorted(ys) for a, ys in sorted(aisles.items())}


def s_shape(layout: Layout, picks: dict[Point, int]) -> list[Stop]:
    route: list[Stop] = [(layout.depot, 0)]
    aisles = _by_aisle(picks)
    last = len(aisles) - 1
    for i, (a, ys) in enumerate(aisles.items()):
        stops = [((a, y), picks[a, y]) for y in ys]
        if i == last and len(aisles) % 2 == 1:
            route += stops  # odd aisle count: go in to the deepest pick and back
        elif i % 2 == 0:
            route += [((a, 0), 0)] + stops + [((a, layout.length), 0)]
        else:
            route += [((a, layout.length), 0)] + stops[::-1] + [((a, 0), 0)]
    return route + [(layout.depot, 0)]


def _split_at_largest_gap(ys: list[int], length: int) -> tuple[list[int], list[int]]:
    """Picks reached from the front and from the back of one aisle."""
    edges = [0] + ys + [length]
    gaps = [b - a for a, b in zip(edges, edges[1:])]
    cut = max(range(len(gaps)), key=gaps.__getitem__)
    return ys[:cut], ys[cut:]


def largest_gap(layout: Layout, picks: dict[Point, int]) -> list[Stop]:
    aisles = _by_aisle(picks)
    if len(aisles) <= 1:
        return s_shape(layout, picks)  # one aisle: in and back out
    L = layout.length
    stop = lambda a, y: ((a, y), picks[a, y])  # noqa: E731
    order = list(aisles)
    first, middle, last = order[0], order[1:-1], order[-1]
    route: list[Stop] = [(layout.depot, 0), ((first, 0), 0)]
    route += [stop(first, y) for y in aisles[first]] + [((first, L), 0)]
    fronts = {}
    for a in middle:  # outbound along the back cross aisle
        front, back = _split_at_largest_gap(aisles[a], L)
        fronts[a] = front
        if back:
            route += [((a, L), 0)] + [stop(a, y) for y in reversed(back)] + [((a, L), 0)]
    route += [((last, L), 0)] + [stop(last, y) for y in reversed(aisles[last])]
    route += [((last, 0), 0)]
    for a in reversed(middle):  # homebound along the front cross aisle
        if fronts[a]:
            route += [((a, 0), 0)] + [stop(a, y) for y in fronts[a]] + [((a, 0), 0)]
    return route + [(layout.depot, 0)]


def _pick_sequence(route: list[Stop]) -> list[Point]:
    seen, seq = set(), []
    for point, lines in route:
        if lines and point not in seen:
            seen.add(point)
            seq.append(point)
    return seq


def _two_opt(d: list[list[int]], tour: list[int]) -> list[int]:
    """Classic 2-opt on a closed tour whose node 0 (the depot) stays first."""
    n = len(tour)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            a, b = tour[i - 1], tour[i]
            for j in range(i + 1, n):
                c, e = tour[j], tour[(j + 1) % n]
                if d[a][c] + d[b][e] < d[a][b] + d[c][e]:
                    tour[i:j + 1] = tour[i:j + 1][::-1]
                    b = tour[i]
                    improved = True
    return tour


def _tour_cost(d: list[list[int]], tour: list[int]) -> int:
    return sum(d[a][b] for a, b in zip(tour, tour[1:] + tour[:1]))


def _nearest_neighbour(d: list[list[int]]) -> list[int]:
    tour, left = [0], set(range(1, len(d)))
    while left:
        nxt = min(left, key=lambda j: (d[tour[-1]][j], j))
        tour.append(nxt)
        left.remove(nxt)
    return tour


def tsp(layout: Layout, picks: dict[Point, int]) -> list[Stop]:
    if not picks:
        return [(layout.depot, 0), (layout.depot, 0)]
    nodes = [layout.depot] + list(picks)
    index = {p: i for i, p in enumerate(nodes)}
    d = [[layout.dist(p, q) for q in nodes] for p in nodes]
    best = None
    for seed in (s_shape, largest_gap):
        tour = [0] + [index[p] for p in _pick_sequence(seed(layout, picks))]
        tour = _two_opt(d, tour)
        if best is None or _tour_cost(d, tour) < _tour_cost(d, best):
            best = tour
    stops = [(nodes[i], picks[nodes[i]]) for i in best[1:]]
    return [(layout.depot, 0)] + stops + [(layout.depot, 0)]


def exact_length(layout: Layout, picks: dict[Point, int]) -> int:
    """Optimal tour length via Held-Karp. Exponential: keep to <= 12 points."""
    nodes = [layout.depot] + list(picks)
    n = len(nodes)
    if n > 13:
        raise ValueError("Held-Karp is only for small orders")
    if n == 1:
        return 0
    d = [[layout.dist(p, q) for q in nodes] for p in nodes]
    best = {(1 << k, k): d[0][k] for k in range(1, n)}
    for size in range(2, n):
        for subset in combinations(range(1, n), size):
            mask = sum(1 << k for k in subset)
            for k in subset:
                prev = mask ^ (1 << k)
                best[mask, k] = min(best[prev, m] + d[m][k] for m in subset if m != k)
    full = (1 << n) - 2
    return min(best[full, k] + d[k][0] for k in range(1, n))


POLICIES = {"s_shape": s_shape, "largest_gap": largest_gap, "tsp": tsp}


def grid_route(grid, start, picks: dict, policy: str = "tsp") -> list[Stop]:
    """Route on any GridMap: from ``start`` through every pick, ending at the
    drop point nearest the last pick (so pickers drop where it is cheapest).

    policy "nearest" is the greedy nearest-neighbour baseline; "tsp" improves
    it with 2-opt and then picks the tour direction that ends best.
    """
    nodes = [start] + list(picks)
    d = [[grid.dist(p, q) for q in nodes] for p in nodes]
    tour = _nearest_neighbour(d)
    if policy == "tsp":
        tour = _two_opt(d, tour)
    elif policy != "nearest":
        raise ValueError(f"unknown grid policy {policy!r}")
    candidates = [tour[1:], tour[1:][::-1]] if policy == "tsp" else [tour[1:]]

    def cost(order):
        if not order:
            return grid.dist(start, grid.nearest_drop(start))
        walk = d[0][order[0]] + sum(d[a][b] for a, b in zip(order, order[1:]))
        return walk + grid.dist(nodes[order[-1]], grid.nearest_drop(nodes[order[-1]]))

    order = min(candidates, key=cost)
    last = nodes[order[-1]] if order else start
    stops = [(nodes[i], picks[nodes[i]]) for i in order]
    return [(start, 0)] + stops + [(grid.nearest_drop(last), 0)]


GRID_POLICIES = ("nearest", "tsp")
