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


def category_slotting(layout: Layout, departments: np.ndarray, aisles: np.ndarray) -> np.ndarray:
    """Like a store: walk the aisles in order, shelving one category after another."""
    sku_order = np.lexsort((aisles, departments))
    return _fill(layout, sku_order, np.arange(layout.n_faces))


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
                          size: int) -> list[np.ndarray]:
    """Greedy seed-and-grow clustering into groups of ``size`` SKUs.

    Each cluster starts from the fastest unplaced SKU, then keeps adding the
    unplaced SKU with the most co-purchases with the cluster so far (velocity
    breaks ties, so SKUs with no co-purchase data still land sensibly).
    """
    n = len(velocity)
    tie_break = velocity / (velocity.max() + 1.0)  # always < 1 co-purchase
    placed = np.zeros(n, dtype=bool)
    clusters = []
    while not placed.all():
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


def cooccurrence_slotting(layout: Layout, velocity: np.ndarray,
                          cooc: sparse.csr_matrix) -> np.ndarray:
    per_aisle = 2 * layout.bays * layout.capacity
    if len(velocity) > per_aisle * layout.n_aisles:
        raise ValueError(f"{len(velocity)} SKUs do not fit in the layout")
    clusters = cooccurrence_clusters(cooc, velocity, per_aisle)
    sku_order, face_order = [], []
    for aisle, members in enumerate(clusters):  # aisle 0 is next to the depot
        sku_order.append(members[np.argsort(-velocity[members], kind="stable")])
        faces = np.arange(aisle * 2 * layout.bays, (aisle + 1) * 2 * layout.bays)
        bay = faces % layout.bays
        face_order.append(faces[np.argsort(bay, kind="stable")])  # front first, both sides
    return _fill_grouped(layout, sku_order, face_order)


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
