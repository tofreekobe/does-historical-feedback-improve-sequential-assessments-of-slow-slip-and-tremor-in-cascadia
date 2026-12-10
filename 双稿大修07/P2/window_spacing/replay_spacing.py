"""Recompute the matched-phase adjudication under a seven-day longer interval.

Run inside the delivered version tree. The matcher, processed observations and
published primary labels are read from the frozen 02/03 releases. This diagnostic
changes only the dates used to verify an already-defined proposition.
"""
from datetime import timedelta
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
PROJECT = OUT.parents[2]
OLD = PROJECT / "互补与取证03" / "P2"
sys.path.insert(0, str(OLD))
from phase import match
from prepare import read_data

EXT = OLD.parent / "新年份" / "archive_2026.csv"
SCHEMES = {"original": 63, "later": 70}


def label(first, second):
    if not np.isfinite([first, second]).all():
        return "insufficient"
    if min(first, second) >= 0.02:
        return "positive"
    if max(first, second) <= -0.02:
        return "contrary"
    return "indeterminate"


def evaluate(extension):
    suffix = "_2026" if extension else ""
    obs = read_data(EXT if extension else None)
    groups = obs.groupby("band", sort=False)
    obs["a3"] = obs.v - groups.v.shift(3)
    obs["prior"] = groups.y.transform(lambda y: y.shift(1).rolling(14, min_periods=7).mean())
    periods = pd.read_csv(OLD / "phase" / f"evidence{suffix}.csv", parse_dates=["evidence_end"])
    years = [2026] if extension else [2023, 2024, 2025]
    periods = periods[periods.year.isin(years)]
    original = pd.read_csv(OLD / "phase" / f"adjudications{suffix}.csv").set_index("task")
    records = []
    for band, period in periods.groupby("band"):
        daily = obs.loc[obs.band == band].set_index("date")
        for row in period.itertuples():
            start = row.evidence_end.to_pydatetime() - timedelta(days=20)
            def extract(day):
                dates = pd.date_range(start + timedelta(days=day), periods=21)
                assert dates[0] >= daily.index.min() and dates[-1] <= daily.index.max()
                return match(daily.reindex(dates))
            first = extract(35)
            for scheme, day in SCHEMES.items():
                second = extract(day)
                if scheme == "original":
                    target = original.loc[row.task]
                    np.testing.assert_allclose([first["delta"], second["delta"]],
                                               [target.block1, target.block2], atol=1e-12, rtol=0, equal_nan=True)
                outcome = label(first["delta"], second["delta"])
                records.append(dict(task=row.task, year=row.year, epoch=row.epoch, band=band,
                                    design=scheme, day0=start.date(), second_start=day,
                                    pairs1=first["pairs"], pairs2=second["pairs"],
                                    delta1=first["delta"], delta2=second["delta"], outcome=outcome))
    return records


def main():
    data = pd.DataFrame(evaluate(False) + evaluate(True))
    assert data.groupby("design").size().eq(120).all()
    data["period"] = np.where(data.year == 2026, "2026", "2023-2025")
    wide = data.pivot(index=["period", "task", "epoch"], columns="design", values="outcome").reset_index()
    data.to_csv(OUT / "task_windows.csv", index=False, float_format="%.12g")
    summary = data.groupby(["period","design","outcome"]).size().unstack(fill_value=0)
    summary.to_csv(OUT / "outcomes.csv")
    transitions = wide.groupby(["period","original","later"]).size().rename("tasks")
    transitions.to_csv(OUT / "transitions.csv")
    by_epoch = data.groupby(["period","epoch","design","outcome"]).size().unstack(fill_value=0)
    by_epoch.to_csv(OUT / "epochs.csv")
    files = [OLD / "prepare.py", OLD / "phase.py", EXT,
             *[PROJECT / "实测重构02" / "P2" / "data" / name for name in ("features_UNR.pkl","features_PANGA.pkl")]]
    for suffix in ["","_2026"]:
        files += [OLD / "phase" / (name+suffix+".csv") for name in ("evidence","adjudications")]
    manifest = {}
    for f in files:
        with f.open("rb") as stream:
            manifest[f.relative_to(PROJECT).as_posix()] = hashlib.file_digest(stream,"sha256").hexdigest()
    (OUT / "inputs.sha256.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n",encoding="utf8")
    print(summary.to_string())
    print(transitions.to_string())


if __name__ == "__main__":
    main()
