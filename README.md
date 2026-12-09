# slotwise

A warehouse digital twin that replays **real Instacart orders**. A slotting agent decides where 49,688 products live on a 20-aisle pick floor; picker agents walk the routes, pick, and get in each other's way in narrow aisles. The benchmark answers one question with measured numbers: *how much does smarter slotting actually save, and what happens to that saving when the floor gets busy?*

![slotwise replay UI](docs/ui.png)

**The short answer** (from [`results/benchmark.md`](results/benchmark.md), 20,000 held-out orders):

- Co-occurrence slotting cuts walking per order by **61%** versus random (306 m to 119 m with TSP routing) and by 25% versus ABC velocity slotting.
- With one picker that becomes **170 picks per picker-hour vs 92** for random slotting.
- But packing what sells together into the same few aisles also packs the pickers together. At 16 pickers the congestion wait per order goes from 14 s (random) to **114 s**, and co-occurrence ends up **level with ABC** (113 vs 116 picks/h). The best slotting for one picker is not the best slotting for a busy floor.

RESULTS_PLACEHOLDER

## How it works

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

**Agent runs** use a fixed workload (the same 800 held-out orders for every configuration), so 1 and 16 pickers do the same work and picks per picker-hour counts only time pickers were busy.

## Run it

```powershell
pip install -e .[dev]
python scripts/download_instacart.py      # ~715 MB into data/raw (not redistributed here)
python -m pytest                          # 24 tests, includes a real-data sample
python scripts/benchmark.py               # ~4 min; writes results/benchmark.md and .json
python scripts/export_ui.py               # writes ui/data/scene.json from fresh sim runs
python -m http.server 8000 -d ui          # then open http://localhost:8000
```

The benchmark needs about 1.5 GB of free RAM. In the UI: pick a slotting strategy and routing policy, press **B** to flip between that strategy and random slotting at the same simulated minute, drag to orbit, scroll to zoom. The KPI panel and the heatmap are computed from the replayed trace, not stored separately.

## What the numbers do not say

- The floor geometry, walking speed and pick times are assumptions (listed above), not measurements from a real Instacart facility. Instacart orders were fulfilled from stores, not a warehouse like this one.
- Every SKU gets the same slot size; real slotting also handles cube, weight and replenishment.
- Re-slotting is not free: switching an ABC floor to co-occurrence relocates almost every SKU (the exact count is in the results). The benchmark compares steady states, not the move.
- 2-opt is a heuristic; the exact optimum is only checked on orders with up to 10 pick points.

## Data

The [Instacart Online Grocery Shopping Dataset 2017](https://www.kaggle.com/c/instacart-market-basket-analysis/data) was released by Instacart for non-commercial use, so this repo does not ship it. `scripts/download_instacart.py` fetches the original CSVs from a public Hugging Face mirror pinned to one revision and checks every file's byte size against the original release. `data/sample/` holds a small cut (2,030 prior orders, 292 held-out orders) so the tests run without the download.

> "The Instacart Online Grocery Shopping Dataset 2017", accessed from https://www.instacart.com/datasets/grocery-shopping-2017 on 2026-12-09.

Third-party code in `ui/vendor/`: three.js (MIT) and the Barlow typeface (SIL Open Font License).
