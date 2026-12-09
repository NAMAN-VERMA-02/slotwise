"""Multi-picker agent simulation with narrow-aisle congestion.

Time advances in 1-second ticks; pickers walk 1 m per tick (1 m/s). Each
picker agent takes the next order from a shared queue when it is at the
depot, spends ``setup_s`` there, walks its route cell by cell and spends
``pick_s`` per order line at each pick point.

Congestion rules (narrow aisles, wide cross aisles):
  * An aisle cell holds one picker. A picker behind a slower or picking
    picker waits (no overtaking) - "pick-face blocking".
  * Two pickers meeting head-on squeeze past each other, both losing
    ``pass_s`` seconds.
  * Cross-aisle and depot cells have no capacity limit.
  * A picker held up longer than ``max_block_s`` behind a picker on a long
    pick (or queued behind one) squeezes past: a ``patience_pass``.
  * A picker stuck ten times that long counts as a ``forced_move`` (a true
    gridlock) and moves anyway, so a jam can never hang the run.
"""
from dataclasses import dataclass, field

import numpy as np

from .layout import Layout
from .routing import Stop

MOVE, PICK, WAIT, SETUP = 0, 1, 2, 3


@dataclass(frozen=True)
class SimParams:
    pick_s: int = 8
    setup_s: int = 20
    pass_s: int = 4
    max_block_s: int = 120
    shift_s: int = 4 * 3600  # stop here even if orders remain
    # Collision re-routing (custom grid maps only): after ``reroute_after_s``
    # blocked, and again at doubling intervals, re-plan the rest of the order
    # around busy narrow cells (other picks first, or a detour); see _reroute
    # for the do-no-harm rule that decides whether the new plan is taken.
    reroute: bool = False
    reroute_after_s: int = 2
    reroute_margin_s: int = 3  # a re-plan must save at least this much time
    lookahead_cells: int = 30  # how far ahead other pickers' paths count as busy
    # Electric pick cart, assumed values: traction per metre, the extra draw of
    # pulling away from a stop, and the always-on draw (scanner, display, BMS).
    move_wh_per_m: float = 0.07
    start_wh: float = 0.02
    idle_w: float = 20.0


@dataclass
class Picker:
    cells: list = field(default_factory=list)  # (x, y) per step, cells[0] = depot
    dwell_at: list = field(default_factory=list)  # seconds to dwell on arrival
    i: int = 0
    dwell: int = 0
    state: int = SETUP
    blocked: int = 0
    order_wait: int = 0
    order_lines: int = 0
    order_dist: int = 0
    order_starts: int = 0
    next_try: int = 0  # blocked seconds at which to re-plan again

    @property
    def cell(self):
        return self.cells[self.i]

    @property
    def next_cell(self):
        return self.cells[self.i + 1] if self.i + 1 < len(self.cells) else None


def expand(layout, route: list[Stop], params: SimParams):
    """Turn a stop list into per-metre cells and per-cell dwell times."""
    cells, dwell = [layout.cell(route[0][0])], [params.setup_s]
    for (p, _), (q, lines) in zip(route, route[1:]):
        steps = layout.walk(p, q)
        if steps:
            cells += steps
            dwell += [0] * len(steps)
        dwell[-1] += lines * params.pick_s
    return cells, dwell


@dataclass
class Result:
    orders: int = 0
    lines: int = 0
    distance: int = 0
    wait_s: int = 0
    starts: int = 0  # pull-aways from a standstill, for the energy model
    reroutes: int = 0
    forced_moves: int = 0
    patience_passes: int = 0
    active_s: int = 0  # picker-seconds spent working (idle pickers excluded)
    ticks: int = 0
    heat: dict = field(default_factory=dict)  # cell -> picker-seconds spent there
    trace: list = field(default_factory=list)  # per tick: [x, y, state] per picker


def simulate(layout: Layout, routes, n_pickers: int, params: SimParams = SimParams(),
             trace_s: int = 0) -> Result:
    """Run until the order queue is empty or the shift ends.

    ``routes`` yields (route, n_lines) per order; pickers pull from it in turn.
    A route may also be a function of the picker's current cell, so on grid
    maps each order starts where the picker dropped the last one.
    """
    routes = iter(routes)
    res = Result()
    pickers = [Picker() for _ in range(n_pickers)]
    occupied: dict = {}  # narrow cell -> picker index

    def start_order(p: Picker) -> bool:
        nxt = next(routes, None)
        if nxt is None:
            return False
        route = nxt[0](p.cell if p.cells else layout.depot) if callable(nxt[0]) else nxt[0]
        p.cells, p.dwell_at = expand(layout, route, params)
        p.i, p.dwell, p.state = 0, p.dwell_at[0], SETUP
        p.order_wait, p.order_lines, p.order_dist, p.order_starts = 0, nxt[1], 0, 0
        return True

    idle = [not start_order(p) for p in pickers]
    for tick in range(params.shift_s):
        if all(idle):
            break
        res.ticks += 1
        for k, p in enumerate(pickers):
            if idle[k]:
                continue
            res.active_s += 1
            res.heat[p.cell] = res.heat.get(p.cell, 0) + 1
            if p.dwell > 0:
                p.dwell -= 1
                continue
            target = p.next_cell
            if target is None:  # back at the depot: order done
                res.orders += 1
                res.wait_s += p.order_wait
                res.lines += p.order_lines
                res.distance += p.order_dist
                res.starts += p.order_starts
                idle[k] = not start_order(p)
                continue
            _step(layout, params, pickers, k, target, occupied, res)
        if tick < trace_s:
            res.trace.append([v for p in pickers for v in (*p.cell, p.state)])
    return res


def _step(layout, params, pickers, k, target, occupied, res) -> None:
    p = pickers[k]
    other = occupied.get(target) if layout.is_narrow(target) else None
    if other is None:
        _move(layout, p, k, target, occupied, res)
        return
    q = pickers[other]
    if q.dwell == 0 and q.next_cell == p.cell:  # head-on: squeeze past
        _move(layout, p, k, target, occupied, res, swap_with=(q, other))
        _move(layout, q, other, q.next_cell, occupied, res)
        for s in (p, q):
            s.dwell += params.pass_s
            s.order_wait += params.pass_s
            s.state = WAIT
        return
    # shortcut: a passer takes over the cell's occupancy, so the passed picker
    # is briefly invisible to others; fine while passes stay rare.
    held_up = q.dwell > 0 or q.blocked > 0  # on a long pick, or queued behind one
    if held_up and p.blocked >= params.max_block_s:
        res.patience_passes += 1
        _move(layout, p, k, target, occupied, res)
        return
    if params.reroute and hasattr(layout, "path") and p.blocked >= max(p.next_try, params.reroute_after_s):
        blocked = frozenset(_intents(layout, params, pickers, p) | set(occupied)) - {p.cell}
        if _reroute(layout, params, p, blocked, _queue_wait(pickers, q, occupied)):
            res.reroutes += 1
            return
        # Look again at 2, 4, 8, ... s: the longer the wait, the longer a detour may be.
        p.next_try = 2 * max(p.next_try, params.reroute_after_s)
    if p.blocked >= 10 * params.max_block_s:  # should never happen: a true gridlock
        res.forced_moves += 1
        _move(layout, p, k, target, occupied, res)
        return
    p.blocked += 1
    p.order_wait += 1
    p.state = WAIT


def _move(layout, p, k, target, occupied, res, swap_with=None) -> None:
    if layout.is_narrow(p.cell) and occupied.get(p.cell) == k:
        del occupied[p.cell]
    if swap_with is not None:  # free the target so the partner can take our cell
        occupied.pop(target, None)
    if layout.is_narrow(target):
        occupied[target] = k
    if p.state != MOVE:
        p.order_starts += 1
    p.i += 1
    p.blocked = 0
    p.next_try = 0
    p.order_dist += 1
    p.dwell = p.dwell_at[p.i]
    p.state = PICK if p.dwell else MOVE


def _intents(layout, params, pickers, p: Picker) -> set:
    """Narrow cells other pickers will walk through in their next steps."""
    cells = set()
    for r in pickers:
        if r is not p and r.cells:
            cells.update(c for c in r.cells[r.i:r.i + params.lookahead_cells] if layout.is_narrow(c))
    return cells


def _queue_wait(pickers, q: Picker, occupied: dict) -> int:
    """Seconds until the picker ahead moves: follow the queue to its head.

    The head is either picking (its remaining dwell) or free to move; every
    picker queued in between adds about a second.
    """
    waited = 0
    for _ in range(len(pickers)):
        if q.dwell:
            return waited + q.dwell
        ahead = occupied.get(q.next_cell) if q.blocked and q.next_cell else None
        if ahead is None:
            return waited + 1
        waited += 1
        q = pickers[ahead]
    return waited


def _reroute(layout, params, p: Picker, blocked: frozenset, expected_wait: int) -> bool:
    """Re-plan the rest of a picker's order around current traffic.

    The remaining picks are re-sequenced (nearest neighbour + 2-opt, the drop
    point stays last) using distances that avoid the ``blocked`` cells: cells
    occupied now and cells other pickers are about to walk through. A picker
    can then do its other picks first and come back, or take a detour.

    Do-no-harm rule: the plan is charged for the squeezes its later legs may
    cause (busy cells it would walk back through cost both pickers ``pass_s``),
    and is taken only if it still saves at least ``reroute_margin_s`` over
    waiting ``expected_wait``, AND uses no more cart energy (one extra metre
    costs as much as ~13 s of standing with the always-on draw), so it can
    never trade electricity for time or one picker's time for another's.
    """
    rest = range(p.i + 1, len(p.cells))
    picks = [(p.cells[k], p.dwell_at[k]) for k in rest if p.dwell_at[k] and k < len(p.cells) - 1]
    drop = p.cells[-1]
    here = layout.distances(p.cell, blocked)
    nodes = [p.cell] + [c for c, _ in picks] + [drop]
    big = 10 ** 6  # unreachable right now
    first = [0] + [int(here[c[1], c[0]]) if here[c[1], c[0]] >= 0 else big for c in nodes[1:]]
    d = [first] + [[layout.dist(a, b) for b in nodes] for a in nodes[1:]]
    order = _open_tour(d)
    if sum(d[a][b] for a, b in zip(order, order[1:])) >= big:
        return False
    cells, dwell, here_dwell, squeezes = [], [], 0, 0
    for leg, (a, b) in enumerate(zip(order, order[1:])):
        if leg == 0:
            steps = layout.path(nodes[a], nodes[b], blocked)
        else:  # later legs: busy cells on them are squeezes waiting to happen
            steps = layout.walk(nodes[a], nodes[b])
            squeezes += sum(c in blocked for c in steps)
        cells += steps
        dwell += [0] * len(steps)
        if 0 < b < len(nodes) - 1:
            if dwell:  # several picks on one cell simply add up
                dwell[-1] += picks[b - 1][1]
            else:  # a pick right where the picker stands
                here_dwell += picks[b - 1][1]
    if not cells:
        return False
    # Cost the plan for everyone: each squeeze it may cause costs both pickers pass_s.
    extra_m = len(cells) - (len(p.cells) - 1 - p.i)  # pick dwell is the same in both plans
    squeeze_s = 2 * params.pass_s * squeezes
    saved_s = expected_wait - extra_m - squeeze_s
    idle_wh_s = params.idle_w / 3600
    extra_wh = params.move_wh_per_m * extra_m + idle_wh_s * (extra_m + squeeze_s - expected_wait)
    if saved_s < params.reroute_margin_s or extra_wh > 0:
        return False
    assert sum(dwell) + here_dwell == sum(w for _, w in picks), "re-plan lost a pick"
    p.cells[p.i + 1:] = cells
    p.dwell_at[p.i + 1:] = dwell
    if here_dwell:
        p.dwell, p.state = here_dwell, PICK
    return True


def _open_tour(d: list[list[int]]) -> list[int]:
    """Visit nodes 1..n-2 from node 0, ending at node n-1: greedy, then 2-opt."""
    n = len(d)
    tour, left = [0], set(range(1, n - 1))
    while left:
        nxt = min(left, key=lambda j: (d[tour[-1]][j], j))
        tour.append(nxt)
        left.remove(nxt)
    tour.append(n - 1)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                a, b, c, e = tour[i - 1], tour[i], tour[j], tour[j + 1]
                if d[a][c] + d[b][e] < d[a][b] + d[c][e]:
                    tour[i:j + 1] = tour[i:j + 1][::-1]
                    improved = True
    return tour


def energy_wh(res: Result, params: SimParams) -> float:
    """Cart energy for the completed orders under the assumed cart model."""
    return (params.move_wh_per_m * res.distance + params.start_wh * res.starts
            + params.idle_w / 3600 * res.active_s)
