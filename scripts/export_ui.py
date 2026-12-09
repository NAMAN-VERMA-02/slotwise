"""Export simulation traces for the 3D UI to ui/data/scene.json.

For every slotting strategy x routing policy, runs the agent simulation with
the same held-out order queue and records each picker's cell and state every
second for ``--trace-s`` seconds after a ``--warmup-s`` warm-up (so the replay
shows a running floor, not eight pickers leaving the depot together). The UI replays these traces; its
KPIs and heatmap are computed from them, so nothing on screen is invented.

Usage: python scripts/export_ui.py [--pickers 8] [--trace-s 1800]
"""
import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from slotwise.experiment import STRATEGIES, build_world, order_routes  # noqa: E402
from slotwise.gridmap import parallel_aisles  # noqa: E402
from slotwise.routing import POLICIES  # noqa: E402
from slotwise.sim import SimParams, simulate  # noqa: E402


def rack_order(layout, grid) -> np.ndarray:
    """Layout face index for each rack cell of the equivalent grid map.

    The grid puts aisle a at x = a * pitch + 1, with its racks one cell to
    either side, so the UI can draw the benchmark floor like any custom map.
    """
    index = {cell: i for i, cell in enumerate(grid.racks)}
    order = np.empty(layout.n_faces, dtype=int)
    for face in range(layout.n_faces):
        aisle_side, bay = divmod(face, layout.bays)
        aisle, side = divmod(aisle_side, 2)
        x = aisle * layout.pitch + 1 + (1 if side else -1)
        order[index[(x, bay + 1)]] = face
    return order


def face_load(world, plan, order) -> list[int]:
    """Held-out picks per rack cell on a log scale, 0-255 (how hot each face is)."""
    picks = np.bincount(plan[world.heldout.skus], minlength=world.layout.n_faces)[order]
    return np.round(255 * np.log1p(picks) / np.log1p(picks.max())).astype(int).tolist()


def aisle_highlights(world, plan, top: int = 3) -> list[list[str]]:
    """The fastest-moving products shelved in each aisle."""
    aisle = plan // (2 * world.layout.bays)
    out = []
    for a in range(world.layout.n_aisles):
        skus = np.flatnonzero(aisle == a)
        best = skus[np.argsort(-world.velocity[skus])[:top]]
        out.append([world.catalog.names[s] for s in best])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--pickers", type=int, default=8)
    ap.add_argument("--trace-s", type=int, default=1800)
    ap.add_argument("--warmup-s", type=int, default=1800)
    ap.add_argument("--heldout", type=int, default=20000)
    ap.add_argument("--cooc-orders", type=int, default=600000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    world = build_world(Path(a.raw), a.heldout, a.cooc_orders, a.seed)
    lay = world.layout
    grid = parallel_aisles(lay.n_aisles, lay.bays)
    order = rack_order(lay, grid)
    params = SimParams(shift_s=a.warmup_s + a.trace_s)
    queue = np.random.default_rng(a.seed).permutation(len(world.heldout))
    scenarios = {}
    for s in STRATEGIES:
        for p in POLICIES:
            res = simulate(world.layout, order_routes(world, s, p, queue), a.pickers, params,
                           trace_s=a.warmup_s + a.trace_s)
            trace = np.array(res.trace[a.warmup_s:], dtype=np.int16)  # (ticks, pickers * 3)
            trace[:, 0::3] += 1  # layout x -> grid x
            scenarios[f"{s}/{p}"] = {"trace": base64.b64encode(trace.tobytes()).decode()}
            print(f"  {s}/{p}: {res.orders} orders in {params.shift_s} s")
        plan = world.plans[s]
        scenarios[s] = {"faceLoad": face_load(world, plan, order), "aisles": aisle_highlights(world, plan)}

    bench = json.loads(Path("results/benchmark.json").read_text(encoding="utf-8"))
    scene = {
        "grid": grid.rows,
        "layout": {"aisles": lay.n_aisles, "bays": lay.bays, "pitch": lay.pitch,
                   "length": lay.length, "capacity": lay.capacity},
        "sim": {"pickers": a.pickers, "ticks": a.trace_s, "warmupS": a.warmup_s, "pickS": params.pick_s,
                "setupS": params.setup_s, "passS": params.pass_s},
        "strategies": list(STRATEGIES), "policies": list(POLICIES),
        "scenarios": scenarios,
        "benchmark": {"meta": {k: bench["meta"][k] for k in ("date", "heldout", "prior_orders", "workload")},
                      "static": bench["static"], "agent": bench["agent_runs"]},
    }
    out = Path("ui/data/scene.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(scene, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
