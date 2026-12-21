"""Publish complete, source-specific builds and open verified inputs together."""

import hashlib
import json
import re
from pathlib import Path
from uuid import uuid4

import pandas as pd

from . import config
from .data_access import build_chain_catalog, resolve_parquet_path, settlement_lookup

CATALOG = "SPX/chain_catalog.parquet"
SET = "cboe_spx_set_values.parquet"
CONVENTION = {
    "licensed": "SPX monthly AM, Cboe SET",
    "synthetic": "synthetic third Friday, one simulated draw",
}


def fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def code_version() -> dict:
    files = sorted(config.PACKAGE_DIR.glob("*.py"))
    files.extend(sorted((config.PROJECT_ROOT / "notebooks").glob("*.ipynb")))
    return {path.name: fingerprint(path) for path in files}


def _manifest(root, source):
    record = json.loads((root / "manifest.json").read_text())
    if (
        record.get("source") != source
        or record.get("convention") != CONVENTION[source]
        or not record.get("files")
        or not re.fullmatch("[0-9a-f]{32}", record.get("run_id", ""))
    ):
        raise ValueError(f"Unknown or mismatched dataset under {root}")
    return record


def _check_settlements(catalog, settlements):
    settlement_lookup(settlements)
    # A dated SET record must describe the same opening as its quotes.
    # Legacy HTML supplies only a month, so use the quote calendar there.
    dates = settlements.set_index(["expiration_year", "expiration_month"])
    for date in catalog["settlement_date"].drop_duplicates():
        key = (date.year, date.month)
        if key in dates.index:
            reported = dates.at[key, "settlement_date"]
            if pd.notna(reported) and reported != date:
                raise ValueError(f"SET date mismatch for {date}")


class DatasetWriter:
    """Write into a fresh directory. Publish the manifest last, atomically."""

    def __init__(self, source: str, settings: dict, root: Path | None = None):
        default = config.dataset_root(source)
        self.root = Path(root or default).resolve()
        # Claim an empty destination once, so an interrupted first build can
        # be retried without ever treating unknown contents as our own.
        other = "licensed" if source == "synthetic" else "synthetic"
        reserved = [config.dataset_root(other), config.CACHE_DIR, config.SPX_RAW_DIR]
        if any(self.root.is_relative_to(path.resolve()) for path in reserved):
            raise ValueError(f"Refusing mismatched dataset root {self.root}")
        self.root.mkdir(parents=True, exist_ok=True)
        marker = self.root / ".source"
        if not any(self.root.iterdir()):
            with marker.open("x") as stream:
                stream.write(source)
        elif not marker.is_file() or marker.read_text() != source:
            raise ValueError(
                f"Refusing unknown or mismatched dataset under {self.root}"
            )
        if (self.root / "manifest.json").exists():
            _manifest(self.root, source)

        run_id = uuid4().hex
        self.directory = self.root / "processed" / run_id
        self.directory.mkdir(parents=True)
        self.months = []
        self.record = {
            "source": source,
            "run_id": run_id,
            "convention": CONVENTION[source],
            "settings": settings,
            "code": code_version(),
            "files": {},
        }

    def write(self, name: str, frame: pd.DataFrame):
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Expected a build-relative path: {name}")
        if frame.attrs.get("source", self.record["source"]) != self.record["source"]:
            raise ValueError(f"Mixed dataset sources for {name}")
        frame = frame.copy(deep=False)
        frame.attrs.update(source=self.record["source"], run_id=self.record["run_id"])
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            frame.to_parquet(stream, compression="zstd", index=False)
        self.record["files"][name] = {"rows": len(frame), "sha256": fingerprint(path)}
        return path

    def month(self, year, month, frame, *, include=True):
        name = f"SPX/{year}/spx_options_{year}_{month:02d}.parquet"
        path = self.write(name, frame)
        if include and len(frame):
            self.months.append(path)

    def publish(self, settlements: pd.DataFrame) -> pd.DataFrame:
        catalog = build_chain_catalog(self.months)
        _check_settlements(catalog, settlements)
        self.write(CATALOG, catalog)
        self.write(SET, settlements)
        self.record["dates"] = {
            col: [str(catalog[col].min()), str(catalog[col].max())]
            for col in ("data_date", "settlement_date")
        }
        temp = self.directory / "manifest.tmp"
        temp.write_text(json.dumps(self.record, indent=2))
        temp.replace(self.root / "manifest.json")
        return catalog


def load_dataset(source: str, root: Path | None = None):
    """Verify catalogue, SET and all referenced months against one manifest."""
    default = config.dataset_root(source)
    root = Path(root or default).resolve()
    record = _manifest(root, source)
    directory = root / "processed" / record["run_id"]

    def verify(path):
        name = path.relative_to(directory).as_posix()
        entry = record["files"].get(name)
        if not entry or fingerprint(path) != entry["sha256"]:
            raise ValueError(f"File does not match {source} manifest: {path}")
        return path

    def read(name):
        frame = pd.read_parquet(verify(directory / name))
        if (
            frame.attrs.get("source") != source
            or frame.attrs.get("run_id") != record["run_id"]
        ):
            raise ValueError(f"Source or run mismatch for {name}")
        return frame

    catalog = read(CATALOG)
    settlements = read(SET)
    for path in catalog["parquet_path"].unique():
        verify(resolve_parquet_path(path).resolve())
    _check_settlements(catalog, settlements)
    return catalog, settlements, record


def analysis_cache(record: dict) -> Path:
    """Keep each notebook execution and its reference data separate."""
    source = record["source"]
    config.dataset_root(source)
    cache = config.CACHE_DIR / source / record["run_id"] / uuid4().hex
    cache.mkdir(parents=True)
    (cache / "manifest.json").write_text(
        json.dumps(
            {
                "inputs": record,
                "analysis_code": code_version(),
            },
            indent=2,
        )
    )
    return cache
