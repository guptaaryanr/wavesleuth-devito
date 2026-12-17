from __future__ import annotations

from wavesleuth_devito.inversion import (
    default_radius_values,
    default_velocity_values,
    select_best_candidate,
)


def test_select_best_candidate() -> None:
    records = [
        {"center_x": 0.2, "center_z": 0.2, "mismatch": 3.0},
        {"center_x": 0.5, "center_z": 0.5, "mismatch": 1.0},
        {"center_x": 0.8, "center_z": 0.8, "mismatch": 2.0},
    ]
    best = select_best_candidate(records)
    assert best["center_x"] == 0.5
    assert best["mismatch"] == 1.0


def test_default_radius_and_velocity_values() -> None:
    assert default_radius_values(0.12) == [0.09, 0.12, 0.15]
    vals = default_velocity_values(1.5, 2.2)
    assert len(vals) == 3
    assert vals[1] == 2.2
