"""Local server for the floor builder: serves ui/ and runs simulations.

  GET  /api/preset?aisles=12&bays=20&aisle_width=1&rack_depth=2&cross_aisle=1&drops=left
       -> {"rows": [...]}  a parallel-aisle floor to start editing from
  POST /api/simulate  {"rows": [...], "strategy": "cooccurrence", "policy": "tsp",
                       "pickers": 8, "orders": 120}
       -> the same held-out orders run twice, collision re-routing off and on

Usage: python -m slotwise.server [--data data/sample] [--port 8000]
The slotting agent learns from the prior orders in --data; held-out orders
from the same folder are replayed. data/sample works without the download.
"""
import argparse
import base64
import json
import math
import time
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from . import data, slotting
from .gridmap import GridMap, MapError, parallel_aisles
from .routing import GRID_POLICIES, grid_route, pick_counts
from .sim import SimParams, energy_wh, simulate

UI = Path(__file__).resolve().parents[1] / "ui"
LIMITS = {"cells": 150 * 150, "pickers": 32, "orders": 400}
STRATEGIES = ("random", "category", "abc", "cooccurrence")


class Inputs:
    """What the slotting agent learns from, loaded once at start-up."""

    def __init__(self, folder: Path, cooc_orders: int, heldout: int, seed: int = 0):
        self.catalog = data.load_catalog(folder)
        prior = data.load_orders(folder, "prior", self.catalog)
        self.velocity = data.velocity(prior, self.catalog.n)
        self.cooc = data.cooccurrence(prior.sample(cooc_orders, seed), self.catalog.n)
        del prior
        self.heldout = data.load_orders(folder, "train", self.catalog).sample(heldout, seed)
        self.queue = np.random.default_rng(seed).permutation(len(self.heldout))
        self._plans: dict = {}

    def plan(self, grid: GridMap, strategy: str) -> np.ndarray:
        key = (tuple(grid.rows), strategy)
        if key not in self._plans:
            rng = np.random.default_rng(0)
            if strategy == "random":
                p = slotting.random_slotting(grid, self.catalog.n, rng)
            elif strategy == "category":
                p = slotting.category_slotting(grid, self.catalog.department_ids, self.catalog.aisle_ids)
            elif strategy == "abc":
                p = slotting.abc_slotting(grid, self.velocity, rng)
            else:
                p = slotting.cooccurrence_slotting(grid, self.velocity, self.cooc)
            # shortcut: one map's plans in memory at a time, no lock; fine for one local user.
            self._plans = {k: v for k, v in self._plans.items() if k[0] == key[0]}
            self._plans[key] = p
        return self._plans[key]


def build_grid(rows: list[str], n_skus: int) -> GridMap:
    """Validate an editor map and size rack cells so every SKU fits."""
    if not isinstance(rows, list) or not all(isinstance(r, str) for r in rows):
        raise MapError("rows must be a list of strings")
    if len(rows) * (len(rows[0]) if rows else 0) > LIMITS["cells"]:
        raise MapError(f"the map is larger than {LIMITS['cells']} cells")
    probe = GridMap(rows)  # validates shape, kinds, reachability
    return GridMap(rows, capacity=math.ceil(n_skus / probe.n_faces))


def run_compare(inputs: Inputs, rows, strategy="cooccurrence", policy="tsp",
                pickers=8, orders=120, shuffle: int = 0) -> dict:
    """Pick the same held-out orders with re-routing off and on.

    ``shuffle`` > 0 changes the order the pickers take them in (the set of
    orders stays the same), so repeated runs measure how much of a difference
    is just traffic luck.
    """
    if strategy not in STRATEGIES:
        raise MapError(f"strategy must be one of {', '.join(STRATEGIES)}")
    if policy not in GRID_POLICIES:
        raise MapError(f"policy must be one of {', '.join(GRID_POLICIES)}")
    pickers = int(np.clip(int(pickers), 1, LIMITS["pickers"]))
    orders = int(np.clip(int(orders), 1, min(LIMITS["orders"], len(inputs.heldout))))
    grid = build_grid(rows, inputs.catalog.n)
    plan = inputs.plan(grid, strategy)
    chosen = inputs.queue[:orders]
    if shuffle:
        chosen = np.random.default_rng(shuffle).permutation(chosen)
    picks = [pick_counts(grid, plan[inputs.heldout[i]]) for i in chosen]
    lines = [len(inputs.heldout[i]) for i in chosen]
    runs = {}
    for name, reroute in (("off", False), ("on", True)):
        params = SimParams(shift_s=12 * 3600, reroute=reroute)
        routes = [(lambda start, p=p: grid_route(grid, start, p, policy), n) for p, n in zip(picks, lines)]
        t = time.perf_counter()
        res = simulate(grid, routes, pickers, params, trace_s=4 * 3600)
        trace = np.array(res.trace, dtype=np.int16)
        runs[name] = {"trace": base64.b64encode(trace.tobytes()).decode(),
                      "ticks": len(trace), "kpi": kpis(res, params, pickers),
                      "seconds": round(time.perf_counter() - t, 2)}
    face_picks = np.bincount(plan[inputs.heldout.skus], minlength=grid.n_faces)
    load = np.round(255 * np.log1p(face_picks) / np.log1p(max(face_picks.max(), 1))).astype(int)
    return {"rows": grid.rows, "capacity": grid.capacity, "pickers": pickers, "orders": orders,
            "pickS": SimParams().pick_s,
            "faceLoad": load.tolist(), "racks": grid.racks, "runs": runs}


def kpis(res, params: SimParams, pickers: int) -> dict:
    done = max(res.orders, 1)
    return {"orders": res.orders, "makespan_min": res.ticks / 60,
            "distance_per_order_m": res.distance / done,
            "picks_per_picker_hour": res.lines / max(res.active_s / 3600, 1e-9),
            "wait_per_order_s": res.wait_s / done,
            "energy_per_order_wh": energy_wh(res, params) / done,
            "reroutes": res.reroutes, "patience_passes": res.patience_passes,
            "forced_moves": res.forced_moves}


def preset(query: dict) -> dict:
    def arg(name, default, lo, hi):
        return int(np.clip(int(query.get(name, [default])[0]), lo, hi))
    drops = query.get("drops", ["left"])[0]
    if drops not in ("left", "centre", "both"):
        raise MapError("drops must be left, centre or both")
    grid = parallel_aisles(n_aisles=arg("aisles", 12, 1, 40), bays=arg("bays", 20, 1, 100),
                           aisle_width=arg("aisle_width", 1, 1, 4), rack_depth=arg("rack_depth", 2, 1, 2),
                           cross_aisle=arg("cross_aisle", 1, 1, 4), drops=drops,
                           blocks=arg("blocks", 1, 1, 6))
    return {"rows": grid.rows}


def make_handler(inputs: Inputs):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(UI), **kwargs)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")  # always serve the files as edited
            super().end_headers()

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/api/preset":
                return self._json(lambda: preset(parse_qs(url.query)))
            return super().do_GET()

        def do_POST(self):
            if urlparse(self.path).path != "/api/simulate":
                return self.send_error(HTTPStatus.NOT_FOUND)
            size = int(self.headers.get("Content-Length", 0))
            if size > 2_000_000:
                return self.send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
            except json.JSONDecodeError:
                return self._send(400, {"error": "the request body is not valid JSON"})
            self._json(lambda: run_compare(inputs, body.get("rows"), body.get("strategy", "cooccurrence"),
                                           body.get("policy", "tsp"), body.get("pickers", 8),
                                           body.get("orders", 120)))

        def _json(self, fn):
            try:
                self._send(200, fn())
            except (MapError, ValueError, TypeError) as err:
                self._send(400, {"error": str(err)})

        def _send(self, status, payload):
            body = json.dumps(payload, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sample")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--cooc-orders", type=int, default=300_000)
    ap.add_argument("--heldout", type=int, default=5_000)
    a = ap.parse_args()
    print(f"loading {a.data} ...")
    inputs = Inputs(Path(a.data), a.cooc_orders, a.heldout)
    print(f"{inputs.catalog.n:,} SKUs, {len(inputs.heldout):,} held-out orders")
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(inputs))
    print(f"open http://127.0.0.1:{a.port}/build.html")
    server.serve_forever()


if __name__ == "__main__":
    main()
