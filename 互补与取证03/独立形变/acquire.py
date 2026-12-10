"""Fetch authoritative archives as opaque bytes, with digest and upstream revision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw"
OLD = BASE.parents[1] / "实测重构02" / "P2"
STATIONS = ("B003", "B004")
YEARS = range(2010, 2027)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def grab(job):
    folder, name, url = job
    out = RAW / folder / name
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt = out.with_name(out.name + ".json")
    if receipt.is_file() and out.is_file():
        assert json.loads(receipt.read_text())["sha256"] == sha(out)
        return
    part = out.with_name(out.name + ".part")
    cmd = [shutil.which("curl.exe") or "curl", "-fLsS", "--retry", "3",
           "--max-time", "180", "-w", "%{http_code}\n%{url_effective}\n%header{last-modified}\n%header{etag}",
           "-o", str(part), url]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf8", errors="replace")
    meta = r.stdout.splitlines()
    doc = {"url": url, "status": meta[0] if meta else None,
           "utc": datetime.now(timezone.utc).isoformat(), "headers": meta[1:]}
    if r.returncode:
        doc["error"] = r.stderr.strip()
        out.with_name(out.name+".error.json").write_text(json.dumps(doc, indent=2), encoding="utf8")
        part.unlink(missing_ok=True)
        print(name, doc["status"], flush=True)
        return
    if name.endswith(".tar"):
        with tarfile.open(part) as archive:
            members = [m.name for m in archive.getmembers()]
            assert any(m.endswith("2Ene.txt.gz") for m in members)
    if name.endswith(".tenv3"):
        with part.open("rb") as f:
            assert b"YYMMMDD" in f.readline()
    doc.update(bytes=part.stat().st_size, sha256=sha(part))
    part.replace(out)
    receipt.write_text(json.dumps(doc, indent=2), encoding="utf8")
    print(name, doc["bytes"], flush=True)


def jobs(kind):
    if kind == "strain":
        for station in STATIONS:
            base = "http://bsm.unavco.org/bsm/level2/" + station + "/"
            name = station + ".README.txt"
            yield "strain", name, base + name
            for year in YEARS:
                name = f"{station}.{year}.bsm.level2.tar"
                yield "strain", name, base + name
    else:
        import csv
        with (OLD/"outputs"/"stations_UNR.csv").open() as src:
            sites = [r["station"].upper() for r in csv.DictReader(src) if r["band"]=="7"]
        for site in sites:
            name = site+".tenv3"
            yield "gnss", name, "https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IGS20/"+name


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["strain", "gnss"])
    args = ap.parse_args()
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(grab, jobs(args.kind)))
