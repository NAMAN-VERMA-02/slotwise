# slotwise

[![live demo](https://img.shields.io/badge/live%20demo-open-2ea44f)](https://naman-verma-02.github.io/slotwise/) (replay works in the browser; floor builder simulate needs the local server)

A warehouse digital twin that replays **real Instacart orders**. A slotting agent decides where 49,688 products live on a 20-aisle pick floor; picker agents walk the routes, pick, and get in each other's way in narrow aisles. The benchmark answers one question with measured numbers: *how much does smarter slotting actually save, and what happens to that saving when the floor gets busy?*

![slotwise replay UI: the 20-aisle floor with co-occurrence slotting, live KPIs and the benchmark table](docs/ui.png)

**The short answer** (from [`results/benchmark.md`](results/benchmark.md), 20,000 held-out orders):

- Co-occurrence slotting cuts walking per order by **61%** versus random (306 m to 119 m with TSP routing) and by 25% versus ABC velocity slotting.
- With one picker that becomes **170 picks per picker-hour vs 92** for random slotting.
- But packing what sells together into the same few aisles also packs the pickers together. At 16 pickers the congestion wait per order goes from 14 s (random) to **114 s**, and co-occurrence ends up **level with ABC** (113 vs 116 picks/h). The best slotting for one picker is not the best slotting for a busy floor.
- You can draw your own floor (aisle widths, cross aisles, walls, drop points) and watch the agents on it. On a busy floor, layout beats clever routing: two extra cross aisles lift co-occurrence from 113 to 129 picks/h and cut cart energy 17%. Collision re-routing is held to a do-no-harm rule: across 16 floor and slotting combinations it is never measurably worse, and it trims waiting by up to 4% on the most crowded floors ([`results/maps.md`](results/maps.md)).

## Results

All numbers below are copied from files the scripts write: [`results/benchmark.md`](results/benchmark.md) (`scripts/benchmark.py`) and [`results/maps.md`](results/maps.md) (`scripts/bench_maps.py`).

**Walking distance per held-out order, one picker (metres; 20,000 orders, 95% CI within ±2.6 m):**

| slotting | S-shape | largest gap | TSP (2-opt) | aisles visited / order |
|---|---|---|---|---|
| random | 409.5 | 322.7 | 305.9 | 7.54 |
| category | 307.7 | 257.9 | 242.5 | 5.31 |
| abc | 245.2 | 190.4 | 159.5 | 5.06 |
| cooccurrence | 148.1 | 135.4 | 119.0 | 2.98 |

**Picks per picker-hour as the floor gets busier (TSP routing, the same 800 held-out orders in every run):**

| slotting | 1 picker | 4 | 8 | 16 | congestion wait at 16, s / order |
|---|---|---|---|---|---|
| random | 91.6 | 91.1 | 90.3 | 88.8 | 14.3 |
| category | 107.2 | 105.8 | 104.2 | 100.6 | 24.7 |
| abc | 144.0 | 138.3 | 130.9 | 115.6 | 68.1 |
| cooccurrence | 170.4 | 155.8 | 141.0 | 113.0 | 114.1 |

Co-occurrence's lead shrinks from +18% over ABC at one picker to a tie at sixteen, because it concentrates the traffic in the aisles next to the depot. The full table (all three routing policies) is in `results/benchmark.md`.

**Routing quality.** On 300 held-out orders with 3 to 10 pick points, 2-opt TSP was exactly optimal in 98.3% of orders (checked against Held-Karp), mean gap 0.05%, worst 4.4%.

**Custom floors at 16 pickers** (co-occurrence slotting, TSP, 300 held-out orders, mean of 4 shuffles of who picks what; `results/maps.md`):

| floor (same 1,600 rack cells) | floor area m² | picks / picker-h | wait s / order | Wh / order |
|---|---|---|---|---|
| 1 block, 1 m aisles | 2,640 | 112.6 | 124.0 | 10.23 |
| 3 blocks, 1 m aisles | 2,880 | 128.9 | 98.8 | 8.51 |
| 1 block, 2 m aisles | 3,520 | 164.3 | 0.0 | 10.39 |

Two extra cross aisles (+9% floor area) cut both waiting and cart energy; 2 m aisles remove congestion completely for +33% area.

**Collision re-routing that never makes things worse.** The first version helped where traffic was spread out (ABC slotting: up to 31% less waiting) but backfired on crowded co-occurrence floors (16 pickers: +38 to +75% waiting). Two findings fixed it:

1. *Traffic luck is large.* With re-routing off, just shuffling which picker takes which order moves the average wait by 4 to 15%. So re-routing is now judged over 4 paired shuffles with a 95% interval, not from one run.
2. *The harm came from re-sequencing.* A picker that did its other picks first came back into the hot aisle from the far end and squeezed head-on past the whole queue, costing every picker in it 4 s. The planner only checked its first leg for traffic.

The do-no-harm rule now charges each new plan for the squeezes its later legs would cause, estimates the wait from the real queue ahead (whoever is actually picking), and refuses any plan that uses more cart energy than the standing it avoids. Result over all 16 floor, slotting and picker combinations: **0 cases measurably worse** on wait, time to finish, energy or distance. Gains are modest: up to 4.2% less waiting and 1.7% faster finish on the most crowded floor (3 blocks, co-occurrence, 16 pickers). The price is caution: an intermediate version of the rule still cut waiting 3 to 7% on ABC floors, and that gain is gone, because every busy cell now counts against a plan. Ideas tried and dropped: a head-on look-ahead at aisle entry (net harm), yielding at the aisle mouth (wait doubled), a cap on re-planning when many pickers are blocked (only diluted the harm), and a larger time margin (same).

## How it works

![slotwise pipeline drawn as an engineering drawing: Prior orders → Slotting agent → Routing → Pickers → Benchmark → Replay UI](docs/pipeline.svg)


```mermaid
flowchart LR
    subgraph data [Instacart 2017]
        P[prior orders<br/>3.2M, history]
        T[train orders<br/>131k, each customer's next order]
    end
    P --> V[velocity<br/>picks per SKU]
    P --> C[co-occurrence<br/>pairs bought together]
    V --> S{slotting agent}
    C --> S
    S -->|face of every SKU| R[routing<br/>S-shape / largest gap / TSP]
    T -->|held-out replay| R
    R --> A[picker agents<br/>1 s ticks, narrow-aisle blocking]
    A --> B[benchmark<br/>results/benchmark.md]
    A --> U[trace export<br/>ui/data/scene.json]
    U --> W[three.js replay UI]
    M[custom floor map<br/>drawn in the builder] --> G[grid routing +<br/>collision re-routing]
    S --> G
    G --> A
```

**The floor** ([`slotwise/layout.py`](slotwise/layout.py)). A single-block parallel-aisle layout: 20 aisles 3 m apart, 40 one-metre bays per side, a front and a back cross aisle, the depot at the front of aisle 1. Each rack face holds 32 SKUs on its shelf levels, so all 49,688 products fit (51,200 slots). Walking distance between two points has a closed form: same aisle, the difference in depth; different aisles, the horizontal gap plus the shorter way round (front or back).

**Held-out replay** ([`slotwise/data.py`](slotwise/data.py)). Instacart's own split is time-honest: `prior` is each customer's order history and `train` is the order they placed *next*. The slotting agent only sees `prior`; the benchmark replays a seeded sample of 20,000 `train` orders it has never seen.

**The slotting agent** ([`slotwise/slotting.py`](slotwise/slotting.py)) has four strategies:

| strategy | idea |
|---|---|
| random | shuffled; the "no slotting" baseline |
| category | grocery-store style: walk the aisles shelving department after department |
| abc | class-based: A = SKUs making 80% of picks, B = next 15%, C = the rest; zones ranked by distance from the depot, random inside a zone |
| cooccurrence | greedy seed-and-grow clustering: each aisle (nearest the depot first) starts from the fastest unplaced SKU and keeps adding the SKU with the most co-purchases with what is already there; inside the aisle, fastest movers go to the front |

Co-occurrence counts come from 600,000 prior orders (sparse `XᵀX`; pairs seen once are dropped as noise and to fit in memory).

**Routing** ([`slotwise/routing.py`](slotwise/routing.py)). S-shape traverses every aisle with a pick. Largest gap traverses the first and last aisle and reaches each middle-aisle pick from whichever cross aisle avoids the biggest empty stretch. TSP runs 2-opt on true shortest-path distances, started from both heuristic tours, so it is never longer than either. On 300 held-out orders it was within 0.05% of the exact Held-Karp optimum on average.

**Picker agents** ([`slotwise/sim.py`](slotwise/sim.py)). Time moves in 1-second ticks; pickers walk 1 m/s, spend 20 s at the depot per order and 8 s per order line. Aisles are narrow: an aisle cell holds one picker, so a picker behind someone who is picking waits (pick-face blocking), and two pickers meeting head-on squeeze past and both lose 4 s. Cross aisles are wide. Pickers pull orders from a shared queue. A picker held up for over 120 s squeezes past; the benchmark counts these separately from true jams so a gridlock can never hide.

**Custom floors** ([`slotwise/gridmap.py`](slotwise/gridmap.py)). Any floor can be drawn on a 1 m grid: `.` floor, `#` rack (holds SKUs, picked from a neighbouring floor cell), `X` wall or column, `D` drop point. A floor cell walled in on both sides along one axis is narrow: one picker at a time. `parallel_aisles()` generates floors with any number of aisles, rack length, aisle width, cross-aisle width, rack blocks (middle cross aisles) and drop points; its defaults rebuild the benchmark floor cell for cell, and a test checks the grid distances match the analytic ones. On a custom floor, routes are shortest paths on the grid (BFS), each order ends at the drop point nearest its last pick, and the slotting agent's "aisles" become the connected runs of pick cells it finds in the map.

**Collision re-routing** ([`slotwise/sim.py`](slotwise/sim.py), custom floors). A picker that is blocked re-plans the rest of its order: other picks first, or a detour, using paths that avoid both occupied narrow cells and the cells other pickers will walk through in their next 30 steps. It re-checks at 2, 4, 8, ... s. The new plan must pass a do-no-harm rule: it has to save at least 3 s against a realistic wait (follow the queue to whoever is actually picking and use their remaining pick time), and it must not use more cart energy than the standing it avoids (one extra metre costs as much as ~13 s of always-on draw), so time is never bought with electricity. Tests check that a blocked picker does its other pick first, that an energy-costly detour is refused (and taken once traction is free), that a re-plan never loses a pick, and that on a crowded sample floor re-routing costs no energy.

**Energy** is an assumed electric pick-cart model, not a measurement: 0.07 Wh per metre, 0.02 Wh per pull-away from a stop, 20 W always-on.

**Agent runs** use a fixed workload (the same 800 held-out orders for every configuration), so 1 and 16 pickers do the same work and picks per picker-hour counts only time pickers were busy.

## Run it

```powershell
pip install -e .[dev]
python scripts/download_instacart.py      # ~715 MB into data/raw (not redistributed here)
python -m pytest                          # 40 tests, includes a real-data sample
python scripts/benchmark.py               # ~4 min; writes results/benchmark.md and .json
python scripts/bench_maps.py --cooc-orders 300000   # ~8 min; results/maps.md (300k fits in 8 GB RAM)
python scripts/export_ui.py               # writes ui/data/scene.json from fresh sim runs
python -m slotwise.server                 # then open http://127.0.0.1:8000
```

The server serves both pages. **Benchmark replay** (`index.html`) works from the committed `ui/data/scene.json`. **Build a floor** (`build.html`) needs the server: start from a generated layout, paint racks, floor, walls and drop points on the plan (or edit the map as text), pick a slotting strategy and routing, and run. The same held-out orders are picked twice, re-routing off and on, and the page shows the 3D replay plus a whole-run comparison. By default the server learns from `data/sample`; pass `--data data/raw` for the full dataset.

![Floor builder: a two-block floor replayed in 3D, blocked pickers in red at the hot aisle mouths](docs/build.png)

The benchmark needs about 1.5 GB of free RAM. In the replay: pick a slotting strategy and routing policy, press **B** to flip between that strategy and random slotting at the same simulated minute, drag to orbit, scroll to zoom. The KPI panel and the heatmap are computed from the replayed trace, not stored separately.

## What the numbers do not say

- The floor geometry, walking speed and pick times are assumptions (listed above), not measurements from a real Instacart facility. Instacart orders were fulfilled from stores, not a warehouse like this one.
- Every SKU gets the same slot size; real slotting also handles cube, weight and replenishment.
- Re-slotting is not free: switching an ABC floor to co-occurrence relocates almost every SKU (the exact count is in the results). The benchmark compares steady states, not the move.
- 2-opt is a heuristic; the exact optimum is only checked on orders with up to 10 pick points.
- The custom-floor benchmark learns co-occurrence from 300,000 prior orders (the main one uses 600,000) so it fits in memory next to other work; its numbers are comparable with each other, not cell for cell with `results/benchmark.md`.
- A 1 m cross aisle squeezed between racks and a wall counts as narrow, which is why the custom floors use 2 m cross aisles.

## Data

The [Instacart Online Grocery Shopping Dataset 2017](https://www.kaggle.com/c/instacart-market-basket-analysis/data) was released by Instacart for non-commercial use, so this repo does not ship it. `scripts/download_instacart.py` fetches the original CSVs from a public Hugging Face mirror pinned to one revision and checks every file's byte size against the original release. `data/sample/` holds a small cut (2,030 prior orders, 292 held-out orders) so the tests run without the download.

> "The Instacart Online Grocery Shopping Dataset 2017", accessed from https://www.instacart.com/datasets/grocery-shopping-2017 on 2026-12-09.

Third-party code in `ui/vendor/`: three.js (MIT) and the Barlow typeface (SIL Open Font License).
