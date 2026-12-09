"""The floor-builder API, called directly (no sockets) on the real sample."""
from pathlib import Path

import pytest

from slotwise.gridmap import MapError
from slotwise.server import Inputs, build_grid, preset, run_compare

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


@pytest.fixture(scope="module")
def inputs():
    return Inputs(SAMPLE, cooc_orders=10_000, heldout=500)


def test_preset_respects_spacing_parameters():
    narrow = preset({"aisles": ["4"], "bays": ["6"], "aisle_width": ["1"]})["rows"]
    wide = preset({"aisles": ["4"], "bays": ["6"], "aisle_width": ["3"]})["rows"]
    assert len(wide[0]) > len(narrow[0])
    assert len(narrow) == 6 + 2


def test_oversized_or_broken_maps_are_rejected(inputs):
    with pytest.raises(MapError, match="larger"):
        build_grid(["D" + "." * 300] * 300, inputs.catalog.n)
    with pytest.raises(MapError, match="list of strings"):
        build_grid("D#.", inputs.catalog.n)
    with pytest.raises(MapError, match="strategy"):
        run_compare(inputs, preset({"aisles": ["4"], "bays": ["6"]})["rows"], strategy="magic")


def test_compare_runs_the_same_orders_with_and_without_rerouting(inputs):
    rows = preset({"aisles": ["6"], "bays": ["12"]})["rows"]
    out = run_compare(inputs, rows, pickers=8, orders=60)
    off, on = out["runs"]["off"]["kpi"], out["runs"]["on"]["kpi"]
    assert off["orders"] == on["orders"] == 60
    assert off["reroutes"] == 0 and on["forced_moves"] == 0
    assert len(out["faceLoad"]) == len(out["racks"])
    # every SKU fits: capacity grows when the map is small
    assert out["capacity"] * len(out["racks"]) >= inputs.catalog.n


def test_rerouting_does_no_harm_on_a_crowded_floor(inputs):
    """The case that used to backfire: concentrated slotting, 16 pickers.
    Averaged over shuffles, re-routing must not cost energy, and any change
    in waiting must stay inside the traffic-luck noise band (a few %)."""
    rows = preset({"aisles": ["8"], "bays": ["18"], "cross_aisle": ["2"]})["rows"]
    off_w, on_w, off_e, on_e = [], [], [], []
    for shuffle in range(3):
        out = run_compare(inputs, rows, "cooccurrence", "tsp", pickers=16, orders=200, shuffle=shuffle)
        off, on = out["runs"]["off"]["kpi"], out["runs"]["on"]["kpi"]
        off_w.append(off["wait_per_order_s"]); on_w.append(on["wait_per_order_s"])
        off_e.append(off["energy_per_order_wh"]); on_e.append(on["energy_per_order_wh"])
    assert sum(on_e) <= sum(off_e) * 1.005
    assert sum(on_w) <= sum(off_w) * 1.05
