"""Retrieve only the byte versions described in the public source manifest."""
import argparse
import json
import os
from pathlib import Path
import tempfile
import urllib.request
import shutil
from replication import ROOT, digest


def main():
    rows=json.loads((ROOT/"sources/downloads.json").read_text(encoding="utf8"))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=sorted({r["group"] for r in rows}), help="Only fetch this source group.")
    args=parser.parse_args()
    for item in rows:
        if args.group and item["group"] != args.group:
            continue
        destination=ROOT/item["target"]
        if destination.exists():
            if digest(destination)!=item["sha256"]:
                raise ValueError(f"Existing file differs from the recorded version: {destination.name}")
            continue
        destination.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent,delete=False) as temp:
            staged=Path(temp.name)
        try:
            request=urllib.request.Request(item["url"],headers={"User-Agent":"geophysics-research-replication/1"})
            with urllib.request.urlopen(request,timeout=180) as response, staged.open("wb") as output:
                shutil.copyfileobj(response, output)
            if digest(staged)!=item["sha256"] or staged.stat().st_size!=item["bytes"]:
                raise ValueError(f"Provider bytes no longer match the recorded snapshot: {item['url']}")
            os.replace(staged, destination)
            print(destination.relative_to(ROOT))
        finally:
            staged.unlink(missing_ok=True)


if __name__=="__main__":
    main()
