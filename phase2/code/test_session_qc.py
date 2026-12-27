"""Unit tests for the behaviour-only session QC calculations."""
import numpy as np
import pandas as pd
import pytest

import session_qc
from session_qc import (
    apply_thresholds,
    calibrate_thresholds,
    count_biased_blocks,
    session_metrics,
)


def test_biased_blocks_are_contiguous_runs():
    assert count_biased_blocks(pd.Series([0.5, 0.2, 0.2, 0.5, 0.8, 0.8, 0.5])) == 2
    assert count_biased_blocks(pd.Series([0.5, 0.5, 0.5])) == 0


def test_session_metrics_full_contrast_accuracy_and_nogo():
    df = pd.DataFrame({
        "eid": ["s1"] * 5,
        "subject": ["m1"] * 5,
        "lab": ["lab"] * 5,
        "trial": range(5),
        "contrastLeft": [np.nan, 1.0, np.nan, 1.0, np.nan],
        "contrastRight": [1.0, np.nan, 1.0, np.nan, 1.0],
        "choice": [-1, 1, 1, -1, 0],
        "probabilityLeft": [0.2, 0.2, 0.5, 0.8, 0.8],
    })
    result = session_metrics(df).iloc[0]
    assert result["n_trials"] == 5
    assert result["n_full_contrast_trials"] == 5
    assert result["n_full_contrast_choices"] == 4
    assert result["n_full_contrast_correct"] == 2
    assert result["accuracy_100"] == 0.5
    assert result["n_biased_blocks"] == 2


def test_thresholds_are_derived_and_combined():
    dev = pd.DataFrame({
        "n_trials": [100, 200, 300, 400],
        "accuracy_100": [0.6, 0.7, 0.8, 0.9],
    })
    thresholds = calibrate_thresholds(dev, quantile=0.25)
    assert thresholds["minimum_trials"] == 175
    assert np.isclose(thresholds["minimum_accuracy_100"], 0.675)

    metrics = pd.DataFrame({
        "n_trials": [200, 100],
        "accuracy_100": [0.8, 0.9],
        "n_biased_blocks": [1, 0],
    })
    result = apply_thresholds(metrics, {
        "minimum_trials": 150,
        "minimum_accuracy_100": 0.7,
        "minimum_biased_blocks": 1,
    })
    assert result["qc_pass"].tolist() == [True, False]
    assert result.loc[1, "qc_fail_reasons"] == "minimum_trials;biased_blocks_absent"


def raw_session(eid, subject, number, n_trials):
    """A session with every full-contrast choice correct and one biased block."""
    return pd.DataFrame({
        "eid": eid,
        "subject": subject,
        "lab": "lab",
        "date": "2020-01-01",
        "number": number,
        "trial": range(n_trials),
        "contrastLeft": np.nan,
        "contrastRight": 1.0,
        "choice": -1,
        "probabilityLeft": 0.8,
    })


@pytest.fixture
def qc_files(tmp_path, monkeypatch):
    monkeypatch.setattr(session_qc, "RESULTS", tmp_path)
    raw_path, split_path = tmp_path / "trials.parquet", tmp_path / "split.csv"
    pd.concat([
        raw_session("uuid-first", "m1", 1, 400),
        raw_session("uuid-second", "m1", 2, 10),
        raw_session("uuid-test", "m2", 1, 400),
        raw_session("uuid-unused", "m3", 1, 400),
    ]).to_parquet(raw_path)
    # deliberately not sorted, to check that row order is kept
    pd.DataFrame({
        "eid": ["uuid-test", "m1/2020-01-01/002", "m1/2020-01-01/001"],
        "subject": ["m2", "m1", "m1"],
        "lab": "lab",
        "split": ["test", "dev", "dev"],
    }).to_csv(split_path, index=False)
    return raw_path, split_path


def test_run_with_both_eid_formats(qc_files):
    raw_path, split_path = qc_files
    before = pd.read_csv(split_path)
    session_qc.run(raw_path, split_path)
    first_run = split_path.read_bytes()
    after = pd.read_csv(split_path)
    pd.testing.assert_frame_equal(after[before.columns], before)
    assert after["n_trials"].tolist() == [400, 10, 400]
    assert after["qc_pass"].tolist() == [True, False, True]

    session_qc.run(raw_path, split_path)
    assert split_path.read_bytes() == first_run


def test_run_rejects_missing_session(qc_files):
    raw_path, split_path = qc_files
    raw = pd.read_parquet(raw_path)
    raw[raw["eid"] != "uuid-second"].to_parquet(raw_path)
    with pytest.raises(RuntimeError, match="1 split sessions are absent"):
        session_qc.run(raw_path, split_path)


def test_run_requires_number_column(qc_files):
    raw_path, split_path = qc_files
    pd.read_parquet(raw_path).drop(columns="number").to_parquet(raw_path)
    with pytest.raises(ValueError, match="Re-run fetch_trials.py"):
        session_qc.run(raw_path, split_path)


def test_run_rejects_two_sessions_with_one_split_eid(qc_files):
    raw_path, split_path = qc_files
    raw = pd.read_parquet(raw_path)
    copy = raw_session("uuid-copy", "m1", 1, 400)
    pd.concat([raw, copy]).to_parquet(raw_path)
    with pytest.raises(ValueError, match="same split eid"):
        session_qc.run(raw_path, split_path)
