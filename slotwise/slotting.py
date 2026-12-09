"""The slotting agent: decides which face every SKU lives on.

Each strategy returns ``face_of_sku``, an int array (sku index -> face). All of
them fill faces up to ``layout.capacity`` SKUs and place every SKU.

  random       shuffled, the "no slotting" baseline
  category     grocery-store style: grouped by department then aisle
  abc          class-based: A (80% of picks), B (next 15%), C (rest) get
               zones ranked by distance from the depot; random within a zone
  cooccurrence the agent's strategy: grow one cluster per warehouse aisle from
               the SKUs most often bought together, nearest aisle first, then
               put each aisle's fastest movers at its front
"""
import numpy as np
from scipy import sparse

from .layout import Layout


def _fill(layout: Layout, sku_order: np.ndarray, face_order: np.ndarray) -> np.ndarray:
    """Place SKUs in the given order into faces in the given order."""
    slots = np.repeat(face_order, layout.capacity)
    if len(sku_order) > len(slots):
        raise ValueError(f"{len(sku_order)} SKUs do not fit in {len(slots)} slots")
    face_of_sku = np.empty(len(sku_order), dtype=np.int32)
    face_of_sku[sku_order] = slots[:len(sku_order)]
    return face_of_sku


def _faces_by_distance(layout: Layout) -> np.ndarray:
    return np.argsort(layout.face_depot_distance(), kind="stable")


def random_slotting(layout: Layout, n_skus: int, rng: np.random.Generator) -> np.ndarray:
    return _fill(layout, rng.permutation(n_skus), rng.permutation(layout.n_faces))


def category_slotting(layout, departments: np.ndarray, aisles: np.ndarray) -> np.ndarray:
    """Like a store: walk the aisles in order, shelving one category after another."""
    sku_order = np.lexsort((aisles, departments))
    faces = np.arange(layout.n_faces) if isinstance(layout, Layout) else np.concatenate(zones(layout))
    return _fill(layout, sku_order, faces)


def abc_classes(velocity: np.ndarray, cuts=(0.80, 0.95)) -> np.ndarray:
    """0/1/2 class per SKU from its share of cumulative picks."""
    order = np.argsort(-velocity, kind="stable")
    share = np.cumsum(velocity[order]) / max(velocity.sum(), 1)
    cls = np.empty(len(velocity), dtype=np.int8)
    cls[order] = np.searchsorted(cuts, share, side="left")
    return np.minimum(cls, 2)


def abc_slotting(layout: Layout, velocity: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cls = abc_classes(velocity)
    # Shuffle, then stable-sort by class: random placement inside each zone.
    shuffled = rng.permutation(len(velocity))
    sku_order = shuffled[np.argsort(cls[shuffled], kind="stable")]
    return _fill(layout, sku_order, _faces_by_distance(layout))


def cooccurrence_clusters(cooc: sparse.csr_matrix, velocity: np.ndarray,
                          sizes: list[int]) -> list[np.ndarray]:
    """Greedy seed-and-grow clustering into groups of the given sizes.

    Each cluster starts from the fastest unplaced SKU, then keeps adding the
    unplaced SKU with the most co-purchases with the cluster so far (velocity
    breaks ties, so SKUs with no co-purchase data still land sensibly).
    """
    n = len(velocity)
    if n > sum(sizes):
        raise ValueError(f"{n} SKUs do not fit in {sum(sizes)} slots")
    tie_break = velocity / (velocity.max() + 1.0)  # always < 1 co-purchase
    placed = np.zeros(n, dtype=bool)
    clusters = []
    for size in sizes:
        if placed.all():
            break
        affinity = np.zeros(n)
        members = []
        for _ in range(min(size, n - placed.sum())):
            score = np.where(placed, -np.inf, affinity + tie_break)
            sku = int(np.argmax(score))
            placed[sku] = True
            members.append(sku)
            row = slice(cooc.indptr[sku], cooc.indptr[sku + 1])
            affinity[cooc.indices[row]] += cooc.data[row]
        clusters.append(np.array(members))
    return clusters


def zones(layout) -> list[np.ndarray]:
    """Faces grouped by the aisle they are picked from, nearest aisle first,
    each zone's faces ordered front (nearest the depot) to back.

    On the analytic layout a zone is an aisle. On a custom grid map it is a
    connected run of pick cells, so any corridor lined with racks counts.
    """
    dist = layout.face_depot_distance()
    if isinstance(layout, Layout):
        groups = [np.arange(a * 2 * layout.bays, (a + 1) * 2 * layout.bays) for a in range(layout.n_aisles)]
    else:
        groups = _access_components(layout)
    groups = [g[np.argsort(dist[g], kind="stable")] for g in groups]
    return sorted(groups, key=lambda g: dist[g].min())


def _access_components(grid) -> list[np.ndarray]:
    by_cell: dict = {}
    for face, cell in enumerate(grid.access):
        by_cell.setdefault(cell, []).append(face)
    seen, groups = set(), []
    for start in by_cell:
        if start in seen:
            continue
        seen.add(start)
        stack, faces = [start], []
        while stack:
            x, y = stack.pop()
            faces += by_cell[(x, y)]
            for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if n in by_cell and n not in seen:
                    seen.add(n)
                    stack.append(n)
        groups.append(np.array(sorted(faces)))
    return groups


def cooccurrence_slotting(layout, velocity: np.ndarray, cooc: sparse.csr_matrix) -> np.ndarray:
    groups = zones(layout)  # zone 0 is next to the depot
    clusters = cooccurrence_clusters(cooc, velocity, [len(g) * layout.capacity for g in groups])
    sku_order = [m[np.argsort(-velocity[m], kind="stable")] for m in clusters]
    return _fill_grouped(layout, sku_order, groups[:len(clusters)])


def _fill_grouped(layout: Layout, sku_groups, face_groups) -> np.ndarray:
    n = sum(len(g) for g in sku_groups)
    face_of_sku = np.empty(n, dtype=np.int32)
    for skus, faces in zip(sku_groups, face_groups):
        slots = np.repeat(faces, layout.capacity)
        face_of_sku[skus] = slots[:len(skus)]
    return face_of_sku


def moves(before: np.ndarray, after: np.ndarray) -> int:
    """SKUs the re-slot would physically relocate."""
    return int((before != after).sum())
