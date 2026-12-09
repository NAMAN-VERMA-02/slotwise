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
    # blocked, and again at doubling intervals, look for a detour around
    # occupied narrow cells; take it if its extra metres beat the expected wait.
    reroute: bool = False
    reroute_after_s: int = 2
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
    next_try: int = 0  # blocked seconds at which to look for a detour again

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
        if _reroute(layout, p, q, occupied):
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


def _reroute(layout, p: Picker, q: Picker, occupied: dict) -> bool:
    """Splice a detour to the next stop around occupied narrow cells.

    Taken only when the detour's extra metres (1 s each) beat the expected
    wait: the blocker's remaining dwell, or, if it is itself stuck, the time
    this picker has already waited (jams tend to persist).
    """
    j = next((k for k in range(p.i + 1, len(p.cells)) if p.dwell_at[k]), len(p.cells) - 1)
    goal = p.cells[j]
    blocked = frozenset(c for c in occupied if c != p.cell)
    if goal in blocked:
        return False
    detour = layout.path(p.cell, goal, blocked)
    expected_wait = q.dwell + 1 if q.dwell else p.blocked
    if detour is None or len(detour) - (j - p.i) >= expected_wait:
        return False
    p.cells[p.i + 1:j + 1] = detour
    p.dwell_at[p.i + 1:j + 1] = [0] * (len(detour) - 1) + [p.dwell_at[j]]
    return True


def energy_wh(res: Result, params: SimParams) -> float:
    """Cart energy for the completed orders under the assumed cart model."""
    return (params.move_wh_per_m * res.distance + params.start_wh * res.starts
            + params.idle_w / 3600 * res.active_s)
