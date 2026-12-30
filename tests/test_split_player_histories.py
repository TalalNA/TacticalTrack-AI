"""Segment lineage must not manufacture people, answers or independent sessions."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_split_player_histories import split_people


def cohort():
    rows = []
    for p, n in enumerate([12, 13, 14, 15, 16]):
        for i in range(n):
            rows.append(
                dict(
                    participant_id=f"original-{p}",
                    sample_id=f"{p}-{i}",
                    session_id=f"session-{p}-{i}",
                    session_order_start=f"2020-01-{i + 1:02d}",
                    session_order_end=f"2020-01-{i + 1:02d}",
                    report_order=f"2020-01-{i + 1:02d}",
                    target_native=float(i % 10),
                    sensor=float(100 * p + i),
                )
            )
    return pd.DataFrame(rows)


def test_halves_preserve_all_real_people_sessions_labels_and_sensor_values():
    original = cohort()
    split = split_people(original)
    assert split.participant_id.nunique() == 5 and split.segment_id.nunique() == 10
    assert len(split) == len(original) and split.sample_id.is_unique
    pd.testing.assert_frame_equal(
        original.set_index("sample_id").sort_index(),
        split.set_index("sample_id")[original.columns.drop("sample_id")].sort_index(),
    )
    assert split.original_participant_id.equals(split.participant_id)


def test_each_half_uses_its_own_earlier_training_and_later_test_sessions():
    split = split_people(cohort())
    for person, g in split.groupby("participant_id"):
        first = g.loc[g.segment_half.eq(1)]
        second = g.loc[g.segment_half.eq(2)]
        assert len(first) == len(g) // 2 and len(second) == len(g) - len(first)
        assert first.session_order_end.max() < second.session_order_start.min()
        assert not set(first.sample_id) & set(second.sample_id)
    for identity, g in split.groupby("segment_id"):
        train = g.loc[g.segment_split.eq("train")]
        test = g.loc[g.segment_split.eq("test")]
        assert len(train) == int(np.ceil(0.8 * len(g)))
        assert train.session_order_end.max() < test.session_order_start.min()


def test_repeated_session_rows_cannot_be_halved_as_independent_sessions():
    original = cohort()
    original.loc[1, "session_id"] = original.loc[0, "session_id"]
    with pytest.raises(AssertionError):
        split_people(original)
