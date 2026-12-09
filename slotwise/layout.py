"""Warehouse geometry: a single-block, parallel-aisle picking area.

Coordinates are integer metres. Aisle ``a`` runs along x = a * pitch. Every
aisle starts at the front cross aisle (y = 0) and ends at the back cross aisle
(y = length). Pick positions sit at y = 1 .. bays, one metre apart; both rack
sides of an aisle are picked from the same spot in the aisle, so a pick point
is just (aisle, y). The depot (where pickers start and drop orders) is in the
front cross aisle at aisle 0.

A *face* is one rack side at one bay: ``face = (aisle * 2 + side) * bays + bay``.
Each face holds up to ``capacity`` SKUs on its shelf levels.
"""
from dataclasses import dataclass

import numpy as np

Point = tuple[int, int]  # (aisle index, y in metres)


@dataclass(frozen=True)
class Layout:
    n_aisles: int = 20
    bays: int = 40
    pitch: int = 3  # metres between neighbouring aisle centre lines
    capacity: int = 32  # SKUs per face (shelf levels x bins)

    @property
    def length(self) -> int:
        return self.bays + 1

    @property
    def n_faces(self) -> int:
        return self.n_aisles * 2 * self.bays

    @property
    def depot(self) -> Point:
        return (0, 0)

    def cell(self, point: Point) -> tuple[int, int]:
        """Floor cell (x, y) in metres of a pick point."""
        return (point[0] * self.pitch, point[1])

    def face_point(self, face: int) -> Point:
        aisle_side, bay = divmod(face, self.bays)
        return (aisle_side // 2, bay + 1)

    def face_points(self) -> np.ndarray:
        """(n_faces, 2) array of every face's pick point."""
        faces = np.arange(self.n_faces)
        return np.stack([faces // (2 * self.bays), faces % self.bays + 1], axis=1)

    def dist(self, p: Point, q: Point) -> int:
        """Shortest walking distance between two points (metres)."""
        (a1, y1), (a2, y2) = p, q
        if a1 == a2:
            return abs(y1 - y2)
        around_front = y1 + y2
        around_back = 2 * self.length - y1 - y2
        return self.pitch * abs(a1 - a2) + min(around_front, around_back)

    def face_depot_distance(self) -> np.ndarray:
        """Round-trip distance from the depot to every face (used to rank slots)."""
        pts = self.face_points()
        one_way = self.pitch * pts[:, 0] + pts[:, 1]  # depot is (0, 0)
        return 2 * one_way

    def is_narrow(self, cell: tuple[int, int]) -> bool:
        """Aisle cells hold one picker; cross-aisle cells are wide."""
        return 0 < cell[1] < self.length

    def walk(self, p: Point, q: Point) -> list[tuple[int, int]]:
        """Metre-by-metre cells (x, y) of the shortest path p -> q, excluding p."""
        (a1, y1), (a2, y2) = p, q
        x1, x2 = a1 * self.pitch, a2 * self.pitch
        if a1 == a2:
            return _line(x1, y1, x2, y2)
        y_cross = 0 if y1 + y2 <= 2 * self.length - y1 - y2 else self.length
        return (_line(x1, y1, x1, y_cross)
                + _line(x1, y_cross, x2, y_cross)
                + _line(x2, y_cross, x2, y2))


def _line(x1: int, y1: int, x2: int, y2: int) -> list[tuple[int, int]]:
    """Axis-aligned unit steps from (x1, y1) to (x2, y2), excluding the start."""
    if x1 == x2:
        step = 1 if y2 > y1 else -1
        return [(x1, y) for y in range(y1 + step, y2 + step, step)] if y1 != y2 else []
    step = 1 if x2 > x1 else -1
    return [(x, y1) for x in range(x1 + step, x2 + step, step)]
