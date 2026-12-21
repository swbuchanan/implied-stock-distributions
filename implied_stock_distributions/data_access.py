"""Locating, cataloguing and loading processed option chains.

The processed data are stored as one Parquet file per month, which is more
than fits in memory at once. The catalogue records which chains live in
which file so that an analysis can iterate over chains while holding only
one month at a time.

Paths in the catalogue are stored relative to the project root, so that a
catalogue built on one machine still works in another clone.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import CHAIN_COLUMNS, PROJECT_ROOT


def catalog_path(path: Path) -> str:
    """A Parquet path as the catalogue stores it: relative to the project
    root when the file is inside it, otherwise absolute (resolved against the
    current working directory)."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def build_chain_catalog(data_files: list[Path]) -> pd.DataFrame:
    """Include only successful months from this build."""
    if not data_files:
        raise ValueError("No processed months in this build.")
    parts = []
    for path in data_files:
        columns = [*CHAIN_COLUMNS, "settlement_date"]
        chains = pd.read_parquet(path, columns=columns).drop_duplicates()
        chains["parquet_path"] = catalog_path(path)
        parts.append(chains)
    catalog = pd.concat(parts, ignore_index=True)
    _validate_keys(catalog)
    return catalog.sort_values(CHAIN_COLUMNS, ignore_index=True)


def _validate_keys(catalog):
    if catalog[[*CHAIN_COLUMNS, "parquet_path"]].isna().any().any():
        raise ValueError("Missing catalogue key or path")
    if catalog.duplicated(CHAIN_COLUMNS).any():
        raise ValueError("Duplicate catalogue key")
    if "settlement_date" in catalog and catalog["settlement_date"].isna().any():
        raise ValueError("Missing settlement date")


def resolve_parquet_path(path_value: str | Path) -> Path:
    """Resolve a catalogue path against the project root."""
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_chain(info: pd.Series) -> pd.DataFrame:
    """Load the one chain described by a catalogue row."""
    return next(iter_chains(info.to_frame().T))[1]


def iter_chains(catalog: pd.DataFrame):
    """Yield ``(key, chain)`` while loading each monthly file only once."""
    _validate_keys(catalog)
    for stored_path, file_catalog in catalog.groupby("parquet_path", sort=False):
        monthly = pd.read_parquet(resolve_parquet_path(stored_path))
        for field in ("source", "run_id"):
            if field in catalog.attrs and (
                catalog.attrs[field] != monthly.attrs.get(field)
            ):
                raise ValueError(f"Mixed dataset {field} in {stored_path}")
        grouped = monthly.groupby(CHAIN_COLUMNS, sort=False)

        for info in file_catalog.itertuples(index=False):
            key = (
                info.data_date,
                info.expiration_date,
                info.target_dte_days,
            )

            try:
                chain = grouped.get_group(key)
            except KeyError as exc:
                raise KeyError(f"Stale catalogue key {key} in {stored_path}") from exc
            if hasattr(info, "settlement_date") and not (
                chain["settlement_date"].eq(info.settlement_date).all()
            ):
                raise ValueError(f"Stale settlement date for {key}")

            yield key, (
                chain.sort_values(["put_call", "strike_price"])
                .reset_index(drop=True)
                .copy()
            )


def load_random_chain(
    catalog: pd.DataFrame,
    target_dte_days: int | None = None,
    random_state: int | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Select and load one chain at random.

    ``random_state`` should always be supplied in the notebooks: an unseeded
    draw makes every figure change on re-execution.
    """
    candidates = catalog

    if target_dte_days is not None:
        candidates = candidates.loc[
            candidates["target_dte_days"].eq(target_dte_days)
        ]

    if candidates.empty:
        raise ValueError(f"No chains found for target DTE {target_dte_days}.")

    info = candidates.sample(n=1, random_state=random_state).iloc[0]
    return info, load_chain(info)


def settlement_lookup(settlement_values: pd.DataFrame) -> dict[tuple[int, int], float]:
    """Index SET values by ``(expiration_year, expiration_month)``.

    Standard monthly SPX options settle once a month against the opening
    print on the third Friday, so year and month identify the value. Doing
    the lookup through a dict rather than a DataFrame filter inside the
    chain loop removes a scan per chain.
    """
    duplicated = settlement_values.duplicated(
        subset=["expiration_year", "expiration_month"], keep=False
    )
    if duplicated.any():
        raise ValueError(
            "Settlement values contain more than one entry for a month."
        )

    return {
        (int(row.expiration_year), int(row.expiration_month)): float(row.set_value)
        for row in settlement_values.itertuples(index=False)
    }
