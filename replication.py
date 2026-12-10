"""Utilities shared by the replication entry points. Python 3.12 was used for the archive."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_files(root):
    manifest = json.loads((root / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for name, expected in manifest.items():
        if digest(root / name) != expected:
            raise ValueError(f"Archive member changed: {name}")
    return len(manifest)


def run(script, *arguments):
    subprocess.run([sys.executable, "-B", str(script), *map(str, arguments)],
                   cwd=script.parent, check=True)


def disposable_copy(work):
    verify_files(ROOT)
    ignored = shutil.ignore_patterns(".venv", ".git", "__pycache__", ".pytest_cache", ".DS_Store")
    shutil.copytree(ROOT, work, ignore=ignored)


def configure():
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
