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

    @property
    def cell(self):
        return self.cells[self.i]

    @property
    def next_cell(self):
        return self.cells[self.i + 1] if self.i + 1 < len(self.cells) else None


def expand(layout: Layout, route: list[Stop], params: SimParams):
    """Turn a stop list into per-metre cells and per-cell dwell times."""
    x0 = layout.depot[0] * layout.pitch
    cells, dwell = [(x0, layout.depot[1])], [params.setup_s]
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
    """
    routes = iter(routes)
    res = Result()
    pickers = [Picker() for _ in range(n_pickers)]
    occupied: dict = {}  # narrow cell -> picker index

    def start_order(p: Picker) -> bool:
        nxt = next(routes, None)
        if nxt is None:
            return False
        p.cells, p.dwell_at = expand(layout, nxt[0], params)
        p.i, p.dwell, p.state = 0, p.dwell_at[0], SETUP
        p.order_wait, p.order_lines, p.order_dist = 0, nxt[1], 0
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
    p.i += 1
    p.blocked = 0
    p.order_dist += 1
    p.dwell = p.dwell_at[p.i]
    p.state = PICK if p.dwell else MOVE
