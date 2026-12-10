"""Reproducible acquisition of the ULB credit card fraud dataset.

Source order:
1. Kaggle API (mlg-ulb/creditcardfraud) when credentials are configured.
2. The public copy of the same creditcard.csv hosted by TensorFlow for its imbalanced-data tutorial.

Every download is followed by schema and statistics validation and a provenance record
(data/raw/PROVENANCE.json) holding source, SHA-256, size, and timestamp.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import requests

from fraud.config import load_config, resolve


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def kaggle_credentials_available() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    cfg_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle"))
    return (cfg_dir / "kaggle.json").exists()


def download_kaggle(slug: str, dest: Path) -> str:
    from kaggle.api.kaggle_api_extended import KaggleApi  # imported lazily: needs credentials

    api = KaggleApi()
    api.authenticate()
    with tempfile.TemporaryDirectory() as tmp:
        api.dataset_download_files(slug, path=tmp, quiet=False)
        archive = next(Path(tmp).glob("*.zip"))
        with zipfile.ZipFile(archive) as zf:
            zf.extract("creditcard.csv", tmp)
        shutil.move(str(Path(tmp) / "creditcard.csv"), dest)
    return f"kaggle:{slug}"


def download_mirror(url: str, dest: Path) -> str:
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            f.writelines(r.iter_content(chunk_size=1 << 20))
    tmp.rename(dest)
    return url


def acquire(cfg: dict, force: bool = False, source: str = "auto") -> dict:
    ds = cfg["dataset"]
    dest = resolve(cfg["paths"]["raw_csv"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    prov_path = dest.parent / "PROVENANCE.json"

    if dest.exists() and not force:
        print(f"[acquire] {dest} already present; verifying only.")
        origin = json.loads(prov_path.read_text())["source"] if prov_path.exists() else "unknown (pre-existing)"
    else:
        use_kaggle = source == "kaggle" or (source == "auto" and kaggle_credentials_available())
        if use_kaggle:
            print(f"[acquire] downloading via Kaggle API: {ds['kaggle_slug']}")
            origin = download_kaggle(ds["kaggle_slug"], dest)
        else:
            print(f"[acquire] Kaggle credentials not found; downloading public mirror {ds['mirror_url']}")
            origin = download_mirror(ds["mirror_url"], dest)

    digest = sha256_of(dest)
    if ds.get("sha256") and ds["sha256"] != digest:
        raise ValueError(f"SHA-256 mismatch: expected {ds['sha256']}, got {digest}")

    from fraud.data.validate import validate_raw  # local import keeps CLI startup fast

    report = validate_raw(dest, cfg)
    record = {
        "source": origin,
        "kaggle_dataset": f"https://www.kaggle.com/datasets/{ds['kaggle_slug']}",
        "file": str(dest.relative_to(resolve("."))),
        "sha256": digest,
        "bytes": dest.stat().st_size,
        "retrieved_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "license": "Database Contents License (DbCL) v1.0, as listed on the Kaggle dataset page",
        "citation": "Dal Pozzolo et al., Calibrating Probability with Undersampling for Unbalanced "
        "Classification, IEEE SSCI 2015 (ULB Machine Learning Group and Worldline)",
        "validation": report,
    }
    if prov_path.exists() and not force:
        old = json.loads(prov_path.read_text())
        record["retrieved_utc"] = old.get("retrieved_utc", record["retrieved_utc"])
    prov_path.write_text(json.dumps(record, indent=2))
    print(f"[acquire] OK sha256={digest} rows={report['rows']} fraud={report['fraud']}")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--force", action="store_true", help="re-download even if the file exists")
    ap.add_argument("--source", choices=["auto", "kaggle", "mirror"], default="auto")
    args = ap.parse_args()
    acquire(load_config(args.config), force=args.force, source=args.source)


if __name__ == "__main__":
    main()
