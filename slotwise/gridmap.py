"""Custom warehouse maps on a 1 m grid.

A map is a list of equal-length text rows; ``rows[y][x]`` is one cell and
row 0 is the front of the building. Cell kinds:

  .  floor (walkable)
  #  rack cell: holds ``capacity`` SKUs, picked from an adjacent floor cell
  X  wall or column (blocks walking, holds nothing)
  D  drop point: pickers start here and drop finished orders at the nearest one

Every rack cell is one *face*. Its pick point (``access``) is a neighbouring
floor cell, left/right first (racks face aisles), then front/back. A floor
cell walled in on both sides along one axis is *narrow*: one picker at a time.

GridMap offers the same interface the routing policies and the simulation use
for the analytic ``Layout`` (dist, walk, is_narrow, face_point, ...), so all of
slotwise runs on custom maps.
"""
from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

FLOOR, RACK, WALL, DROP = ".", "#", "X", "D"
Cell = tuple[int, int]  # (x, y)
STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))


class MapError(ValueError):
    """The map cannot be used; the message says why and where."""


@dataclass(eq=False)
class GridMap:
    rows: list[str]
    capacity: int = 32
    racks: list = field(init=False)
    access: list = field(init=False)
    drops: list = field(init=False)

    def __post_init__(self):
        self.h, self.w = len(self.rows), len(self.rows[0]) if self.rows else 0
        if not self.h or any(len(r) != self.w for r in self.rows):
            raise MapError("every row must have the same, non-zero length")
        bad = {c for r in self.rows for c in r} - {FLOOR, RACK, WALL, DROP}
        if bad:
            raise MapError(f"unknown cell kinds {sorted(bad)}; use . # X D")
        self.drops = [(x, y) for y, r in enumerate(self.rows) for x, c in enumerate(r) if c == DROP]
        if not self.drops:
            raise MapError("the map needs at least one drop point (D)")
        self.racks, self.access = [], []
        for y, r in enumerate(self.rows):
            for x, c in enumerate(r):
                if c == RACK:
                    self.racks.append((x, y))
                    self.access.append(self._access_cell(x, y))
        if not self.racks:
            raise MapError("the map has no rack cells (#)")
        reach = self._bfs(self.drops[0])
        for (x, y), a in zip(self.racks, self.access):
            if a is None or reach[a[1], a[0]] < 0:
                raise MapError(f"rack at column {x}, row {y} cannot be reached from a drop point")
        self._walks: dict = {}

    # --- cells ---------------------------------------------------------------

    def kind(self, x: int, y: int) -> str:
        return self.rows[y][x] if 0 <= x < self.w and 0 <= y < self.h else WALL

    def walkable(self, x: int, y: int) -> bool:
        return self.kind(x, y) in (FLOOR, DROP)

    def _access_cell(self, x: int, y: int):
        for dx, dy in STEPS:
            if self.walkable(x + dx, y + dy):
                return (x + dx, y + dy)
        return None

    def is_narrow(self, cell: Cell) -> bool:
        x, y = cell
        if self.kind(x, y) == DROP:
            return False
        return ((not self.walkable(x - 1, y) and not self.walkable(x + 1, y))
                or (not self.walkable(x, y - 1) and not self.walkable(x, y + 1)))

    # --- the interface Layout also offers --------------------------------------

    @property
    def depot(self) -> Cell:
        return self.drops[0]

    @property
    def n_faces(self) -> int:
        return len(self.racks)

    def cell(self, point: Cell) -> Cell:
        return point

    def face_point(self, face: int) -> Cell:
        return self.access[face]

    def face_depot_distance(self) -> np.ndarray:
        d = self._bfs(self.depot)
        return np.array([2 * d[y, x] for x, y in self.access])

    def dist(self, p: Cell, q: Cell) -> int:
        return int(self._bfs(p)[q[1], q[0]])

    def walk(self, p: Cell, q: Cell) -> list[Cell]:
        """Cells of a shortest path p -> q, excluding p."""
        key = (p, q)
        if key not in self._walks:
            self._walks[key] = self.path(p, q)
        return list(self._walks[key])

    def nearest_drop(self, p: Cell) -> Cell:
        d = self._bfs(p)
        return min(self.drops, key=lambda c: d[c[1], c[0]])

    # --- search --------------------------------------------------------------

    def _bfs(self, src: Cell) -> np.ndarray:
        return _bfs_cached(self, src)

    def distances(self, src: Cell, blocked: frozenset) -> np.ndarray:
        """BFS distances from src that avoid ``blocked`` cells (-1 = unreachable)."""
        if not blocked:
            return self._bfs(src)
        dist = np.full((self.h, self.w), -1, dtype=np.int32)
        dist[src[1], src[0]] = 0
        frontier = deque([src])
        while frontier:
            x, y = frontier.popleft()
            for dx, dy in STEPS:
                n = (x + dx, y + dy)
                if self.walkable(*n) and dist[n[1], n[0]] < 0 and n not in blocked:
                    dist[n[1], n[0]] = dist[y, x] + 1
                    frontier.append(n)
        return dist

    def path(self, p: Cell, q: Cell, blocked: frozenset = frozenset()) -> list[Cell] | None:
        """BFS shortest path avoiding ``blocked`` cells; None if there is none.

        Searching from q back to p lets the parent pointers read forwards, and
        preferring to keep the current direction gives straight, natural paths.
        """
        if p == q:
            return []
        prev = {q: None}
        frontier = deque([q])
        while frontier:
            c = frontier.popleft()
            for dx, dy in STEPS:
                n = (c[0] + dx, c[1] + dy)
                if n in prev or not self.walkable(*n) or (n in blocked and n != p):
                    continue
                prev[n] = c
                if n == p:
                    out, cur = [], prev[p]
                    while cur is not None:
                        out.append(cur)
                        cur = prev[cur]
                    return out
                frontier.append(n)
        return None


@lru_cache(maxsize=4096)
def _bfs_cached(grid: GridMap, src: Cell) -> np.ndarray:
    dist = np.full((grid.h, grid.w), -1, dtype=np.int32)
    dist[src[1], src[0]] = 0
    frontier = deque([src])
    while frontier:
        x, y = frontier.popleft()
        for dx, dy in STEPS:
            nx, ny = x + dx, y + dy
            if grid.walkable(nx, ny) and dist[ny, nx] < 0:
                dist[ny, nx] = dist[y, x] + 1
                frontier.append((nx, ny))
    return dist


def parallel_aisles(n_aisles: int = 20, bays: int = 40, aisle_width: int = 1,
                    rack_depth: int = 2, cross_aisle: int = 1, drops: str = "left",
                    blocks: int = 1, capacity: int = 32) -> GridMap:
    """A single-block parallel-aisle floor; the defaults rebuild the benchmark layout.

    aisle_width  walkable cells between rack rows (1 = narrow, one picker at a time)
    rack_depth   2 = back-to-back racks between aisles, 1 = one shared rack row
    cross_aisle  width of the front and back cross aisles
    drops        "left" (in front of aisle 1), "centre", or "both" (left and right ends)
    blocks       rack blocks front to back; each extra block adds a middle cross
                 aisle, giving pickers a way round a blocked aisle
    """
    cols = []
    for a in range(n_aisles):
        cols += ["aisle"] * aisle_width
        if a < n_aisles - 1:
            cols += ["rack"] * rack_depth
    edge = ["rack"]  # outer racks on both walls
    cols = edge + cols + edge
    rack_row = "".join(RACK if k == "rack" else FLOOR for k in cols)
    open_row = FLOOR * len(cols)
    rows = [open_row] * cross_aisle
    for b in range(blocks):
        n = bays // blocks + (b < bays % blocks)  # spread the bays evenly
        rows += [rack_row] * n + [open_row] * cross_aisle
    front = list(rows[0])
    first_aisle = 1
    spots = {"left": [first_aisle], "centre": [len(cols) // 2],
             "both": [first_aisle, len(cols) - 2]}[drops]
    for x in spots:
        front[x] = DROP
    rows[0] = "".join(front)
    return GridMap(rows, capacity)
