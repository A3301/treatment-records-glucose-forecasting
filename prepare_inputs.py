"""Rebuild data/processed (meal windows and treatment events) from the official source archives."""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
EXPECTED_SHANGHAI = "4bfb61cfa506b48155fd9e841ee48e21"
EXPECTED_FNDDS = "5ccc25ec2777a8982fbb61378a42f415316173eb11e48c9a8ba4cb19f5a4f29c"
FNDDS_FILES = {"food.csv", "food_nutrient.csv", "nutrient.csv"}


def digest(path, method):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, method).hexdigest()


def copy_member(archive, member, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member) as source, dest.open("wb") as output:
        shutil.copyfileobj(source, output)


def prepare(shanghai, fndds, transfer):
    if digest(shanghai, "md5") != EXPECTED_SHANGHAI:
        raise ValueError("Shanghai v5 MD5 mismatch")
    if digest(fndds, "sha256") != EXPECTED_FNDDS:
        raise ValueError("FNDDS 2024-10-31 SHA-256 mismatch")
    cohorts = ["t2dm", "t1dm"] if transfer else ["t2dm"]
    with ZipFile(shanghai) as archive:
        for cohort in cohorts:
            basename = f"Shanghai_{cohort.upper()}"
            dest = ROOT / "data/external/shanghai/raw"
            name = f"{basename}_Summary.xlsx"
            copy_member(archive, name, dest / name)
            for member in archive.namelist():
                path = PurePosixPath(member)
                if path.parent.name == basename and len(path.parts) == 2 and path.suffix.lower() in {".xls", ".xlsx"}:
                    copy_member(archive, member, dest / basename / path.name)
    with ZipFile(fndds) as archive:
        dest = ROOT / "data/external/fndds/raw"
        found = {PurePosixPath(member).name: member for member in archive.namelist()
                 if PurePosixPath(member).name in FNDDS_FILES}
        if found.keys() != FNDDS_FILES:
            raise ValueError(f"FNDDS required members missing: {FNDDS_FILES - found.keys()}")
        for name, member in found.items():
            copy_member(archive, member, dest / name)

    for cohort in cohorts:
        for script in ("src/prepare_shanghai.py", "src/treatment/insulin_events.py", "src/treatment/treatment_inputs.py"):
            subprocess.run([sys.executable, str(ROOT / script), cohort], cwd=ROOT, check=True,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Build data/processed from the official ShanghaiT2DM and FNDDS archives.")
    cli.add_argument("--shanghai", required=True, type=Path)
    cli.add_argument("--fndds", required=True, type=Path)
    cli.add_argument("--with-transfer", action="store_true")
    args = cli.parse_args()
    prepare(args.shanghai, args.fndds, args.with_transfer)
