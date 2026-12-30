"""Benchmark boundary tests. Fixtures never enter the real-data comparison."""

import importlib.util
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
spec = importlib.util.spec_from_file_location(
    "real_running_benchmark", SCRIPT_DIR / "benchmark_real_running.py"
)
benchmark = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(SCRIPT_DIR))
try:
    spec.loader.exec_module(benchmark)
finally:
    sys.path.pop(0)


def test_personal_calibration_is_earlier_and_separated_by_a_gap():
    rows = pd.DataFrame({"speed_kmh": [15, 11, 14, 10, 13, 12]})
    calibration, test = benchmark.adaptation_split(rows)
    assert calibration.speed_kmh.tolist() == [10, 11, 12]
    assert test.speed_kmh.tolist() == [14, 15]
    assert benchmark.adaptation_split(rows.iloc[:5]) is None


def test_metrics_give_each_runner_equal_weight_instead_of_each_rating():
    rows = [{"method": "fixture", "participant": "a", "reported": 10, "predicted": 12}]
    rows += [
        {"method": "fixture", "participant": "b", "reported": 10, "predicted": 10}
    ] * 9
    score = benchmark.regression_summary(rows)[0]
    assert score["mae_rpe_points"] == 1
    assert score["within_one_point_fraction"] == 0.5
    assert score["observations"] == 10


def test_nonfinite_predictions_are_rejected_before_clipping():
    frame = pd.DataFrame(
        {"participant": ["fixture"], "speed_kmh": [12], "rpe_6_20": [13]}
    )
    with pytest.raises(ValueError):
        benchmark.save_predictions([], "fixture", frame, [np.inf])


def test_linear_trend_uses_only_earlier_speed_and_report_pairs():
    earlier = pd.DataFrame({"speed_kmh": [10, 11, 12], "rpe_6_20": [8, 10, 12]})
    later = pd.DataFrame({"speed_kmh": [14, 15]})
    np.testing.assert_allclose(benchmark.personal_speed_trend(earlier, later), [16, 18])


def test_source_parser_converts_height_and_excludes_future_test_outcomes(tmp_path):
    namespace = benchmark.NS["s"]
    headers = [
        "Participant",
        "Height",
        "Mass",
        "Age",
        "KmAWeek",
        "RunningDaysAWeek",
        "RPE10",
        "RPE11",
        "RPEmax",
        "MaxStartedSpeed",
    ]
    values = ["P001", "1.8", "75", "30", "40", "4", "9", "11", "20", "22"]

    def row(number, cells):
        return (
            "<row>"
            + "".join(
                f'<c r="{chr(65 + i)}{number}" t="inlineStr"><is><t>{value}</t></is></c>'
                for i, value in enumerate(cells)
            )
            + "</row>"
        )

    xml = f'<worksheet xmlns="{namespace}"><sheetData>{row(1, headers)}{row(2, values)}</sheetData></worksheet>'
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as workbook:
        workbook.writestr("xl/worksheets/sheet1.xml", xml)
    path = tmp_path / "fixture.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("data/MasterDataSheet.xlsx", buffer.getvalue())
    parsed = benchmark.bath_records(path)
    assert parsed.height_cm.tolist() == [180, 180]
    assert parsed.rpe_6_20.tolist() == [9, 11]
    assert parsed.speed_kmh.tolist() == [10, 11]
    assert "RPEmax" not in parsed and "MaxStartedSpeed" not in parsed


def test_stride_features_do_not_include_participant_or_labels():
    t = np.linspace(0, 2 * np.pi, 180)
    signal = np.array([10 + np.sin(t), 10 + 2 * np.sin(t)])
    features = benchmark.stride_features(signal)
    assert features.shape == (2, 13)
    assert np.isfinite(features).all()
    assert features[1, 1] > features[0, 1]
