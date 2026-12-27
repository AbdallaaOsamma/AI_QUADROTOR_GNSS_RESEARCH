"""The logged data in results/ must reproduce the numbers printed in the paper."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "paper"))
import make_tables as mt  # noqa: E402

# run: return, length, collisions per 1,000 steps, eval collisions, distance, eval return
TABLE_I = {
    "A": (298, 325, 2.97, 20, 61.0, 195.9),
    "B": (240, 318, 3.05, 5, 287.7, 1405.6),
    "C": (245, 287, 3.27, 20, 96.9, 375.8),
    "D": (342, 339, 2.82, 20, 69.2, 230.2),
    "E": (396, 289, None, 20, 38.8, 95.5),
    "F": (449, 440, 2.08, 0, 288.9, 1413.6),
}


@pytest.mark.parametrize("run", TABLE_I)
def test_table_1(run):
    ret, length, coll, eval_coll, dist, eval_ret = TABLE_I[run]
    t, e = mt.training_averages(run), mt.evaluation(run)
    assert round(t["return"]) == ret
    assert round(t["length"]) == length
    if coll is not None:
        assert t["collisions"] == pytest.approx(coll, abs=0.005)
    assert e["collisions"] == eval_coll
    assert e["distance"] == pytest.approx(dist, abs=0.051)
    assert e["return"] == pytest.approx(eval_ret, abs=0.051)


def test_table_2():
    f, s = mt.evaluation("F"), mt.evaluation("S")
    assert (f["collisions"], s["collisions"]) == (0, 1)
    assert s["distance"] == pytest.approx(275.0, abs=0.051)
    assert s["distance_sd"] == pytest.approx(15.4, abs=0.051)
    assert s["return"] == pytest.approx(1252.4, abs=0.051)
    assert [round(v) for v in f["box"]] == [25, 25]
    assert [round(v) for v in s["box"]] == [135, 49]
    assert mt.interval(0, 20)[1] == pytest.approx(16.8, abs=0.05)
    assert mt.interval(1, 20)[1] == pytest.approx(24.9, abs=0.05)


def test_checkpoints():
    c = mt.checkpoint_summary()
    assert c["n"] == 106
    assert c["collision_free"] == [60_000, 180_000, 220_000, 370_000, 475_000]
    assert round(c["median_return"]) == 354
    assert (round(min(c["next_median_returns"])), round(max(c["next_median_returns"]))) == (115, 408)
    assert not c["next_any_success"]
    assert c["near_identical"] == 84
