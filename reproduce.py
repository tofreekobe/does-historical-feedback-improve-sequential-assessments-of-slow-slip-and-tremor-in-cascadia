"""Refit the archive policies; compare frozen history lengths, action menus and feedback outcomes."""
import argparse
import json
from pathlib import Path
import tempfile
from replication import configure, digest, disposable_copy, run


def compare(path, expected):
    import pandas as pd
    pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(expected),
                                  check_exact=False,rtol=1e-8,atol=1e-10)


def rebuild_evidence(root, model):
    """Recompute the evidence and delayed adjudications using the pinned CRESCENT records."""
    import pandas as pd
    from pandas.testing import assert_frame_equal
    raw = root / "实测重构02/P2"
    for row in json.loads((root / "sources/downloads.json").read_text(encoding="utf8")):
        path = root / row["target"]
        if not path.is_file() or digest(path) != row["sha256"]:
            raise ValueError(f"Fetch the pinned file before --rebuild-evidence: {row['target']}")
    names = ["evidence", "evidence_2026", "adjudications", "adjudications_2026"]
    paths = [folder / (name + ".csv") for folder in (model, model/"phase") for name in names]
    expected = {path: pd.read_csv(path) for path in paths}
    run(raw/"prepare.py")
    extension = model.parent/"新年份/archive_2026.csv"
    for args in ([], ["--extension", extension]):
        run(model/"prepare.py", *args)
        run(model/"phase.py", "prepare", *args)
    for path, frame in expected.items():
        assert_frame_equal(pd.read_csv(path), frame, check_exact=False, rtol=1e-8, atol=1e-10)
    print("Eight evidence/adjudication tables agree with the frozen archive.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-evidence", action="store_true",
                        help="Reprocess historical CRESCENT files and the included derived 2026 band-day archive.")
    args = parser.parse_args()
    configure()
    with tempfile.TemporaryDirectory(prefix="cascadia-") as tmp:
        root = Path(tmp)/"study"
        disposable_copy(root)
        model=root/"互补与取证03/P2"
        phase=model/"phase"
        revision=root/"双稿大修07/P2"
        ref=root/"reference"
        if args.rebuild_evidence:
            rebuild_evidence(root, model)
        # Refit every historical snapshot, then release the test labels for scoring.
        for suffix, opt in [("",[]),("_2026",["--extension", model.parent/"新年份/archive_2026.csv"])]:
            for name in ("decisions", "budgeted_decisions", "budgeted_summary"):
                (phase/(name+suffix+".csv")).unlink(missing_ok=True)
            run(model/"phase.py", "decide", *opt)
            run(model/"phase.py", "score", *opt)
            compare(phase/("budgeted_summary"+suffix+".csv"),ref/("budgeted_summary"+suffix+".csv"))
        # Three source menus and action-by-action replay, including native-route checks.
        run(revision/"paired_replay.py")
        for name in ("optional_summary","budget_summary"):
            compare(revision/"paired_results"/(name+".csv"),ref/(name+".csv"))
        run(revision/"evaluability/check.py")
        compare(revision/"evaluability/summary.csv", ref/"evaluability.csv")
        journal=root/"互补与取证03/命题登记"
        run(journal/"knowledge.py","--new",model/"adjudications_2026.csv",phase/"adjudications_2026.csv")
        compare(journal/"knowledge_versions.csv",ref/"knowledge_versions.csv")
    print("All requested comparisons passed.")


if __name__ == "__main__":
    main()
