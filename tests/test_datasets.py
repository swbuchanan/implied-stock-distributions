"""Exercise the synthetic CLI and the processing notebook with private fixtures."""

import io
import json
import shutil
import urllib.request

import pandas as pd
import pytest

from implied_stock_distributions import config, synthetic
from implied_stock_distributions.data_access import iter_chains, resolve_parquet_path
from implied_stock_distributions.datasets import (
    SET,
    DatasetWriter,
    analysis_cache,
    fingerprint,
    load_dataset,
)


def _cells(name):
    path = config.PROJECT_ROOT / "notebooks" / name
    return ["".join(cell["source"]) for cell in json.loads(path.read_text())["cells"]]


def _process_fixture(raw, monkeypatch):
    # Independent daily CSVs with Friday and legacy Saturday labels for two months.
    for date, expiry in [("2024-01-17", "2024-02-17"), ("2024-02-14", "2024-03-15")]:
        frame = pd.DataFrame(
            [
                dict(
                    OptionKey=date,
                    Symbol="SPX",
                    DataDate=date,
                    ExpirationDate=expiry,
                    PutCall="call",
                    StrikePrice=1234,
                    BidPrice=12,
                    AskPrice=13,
                    BidSize=1,
                    AskSize=2,
                    LastPrice=12,
                    Volume=1,
                    OpenInterest=1,
                    UnderlyingPrice=1234,
                )
            ]
        )
        frame.to_csv(raw / "2024" / f"{date}.csv", index=False)

    def download(*args, **kwargs):
        data = [
            dict(
                trading_symbol="SPX",
                settlement_symbol="SET",
                expiration_date=date,
                settlement_value=1234.50,
            )
            for date in ["2024-02-16", "2024-03-15"]
        ]
        return io.BytesIO(json.dumps({"data": data}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", download)
    monkeypatch.setattr(config, "SPX_RAW_DIR", raw)
    monkeypatch.setattr(config, "SET_DOWNLOAD_YEARS", (2024,))
    cells = _cells("01_processing.ipynb")
    monkeypatch.setenv("ISD_DATASET", "synthetic")
    with pytest.raises(ValueError, match="ISD_DATASET=licensed"):
        exec(cells[2], {})
    monkeypatch.setenv("ISD_DATASET", "licensed")
    ns = {}
    for index in [2, 4, 5, 6, 8, 10, 11, 19, 21]:
        exec(cells[index], ns)
    return ns


def test_default_command_then_licensed_rebuild(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    old = tmp_path / "processed"
    markers = [
        old / "SPX/2018/spx_options_2018_01.parquet",
        old / "SPX/chain_catalog.parquet",
        old / SET,
    ]
    for marker in markers:
        marker.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"sentinel": [42]}).to_parquet(marker)
    synthetic._main(["--months", "3"])
    for marker in markers:
        assert pd.read_parquet(marker).sentinel.tolist() == [42]

    with pytest.raises(ValueError, match="unknown"):
        synthetic._main(["--out", str(tmp_path), "--months", "3"])
    _, draws, generated = load_dataset("synthetic")
    assert generated["settings"]["seed"] == 20260903
    with pytest.raises(ValueError, match="mismatched"):
        load_dataset("licensed", tmp_path / "synthetic")

    raw = tmp_path / "raw/SPX"
    (raw / "2024").mkdir(parents=True)
    ns = _process_fixture(raw, monkeypatch)
    dates = pd.Series(pd.to_datetime(["2024-01-18", "2022-04-14", "2022-04-16"]))
    assert ns["is_standard_monthly_expiration"](dates).tolist() == [False, True, True]
    assert ns["standard_spx_settlement_date"](dates).iloc[-1] == dates.iloc[1]
    catalog, values, licensed = load_dataset("licensed")
    assert values.set_value.eq(1234.5).all()
    assert not draws.set_value.eq(1234.5).any()
    assert len(licensed["inputs"]) == len(catalog) == 2
    assert catalog.settlement_date.iloc[0] == pd.Timestamp("2024-02-16")
    assert next(iter_chains(catalog))[1].strike_price.tolist() == [1234]
    assert analysis_cache(licensed).parent != analysis_cache(generated).parent
    with pytest.raises(ValueError, match="mismatched"):
        DatasetWriter("synthetic", {}, tmp_path / "licensed")

    # Guard against a simulated in-memory table in the processing notebook.
    with pytest.raises(ValueError, match="Mixed"):
        DatasetWriter("licensed", {}).write(SET, draws)

    # The new run has no February quotes. The old file still exists.
    writer = DatasetWriter("licensed", {})
    writer.month(2024, 1, next(iter_chains(catalog))[1])
    writer.publish(values)
    current, _, manifest = load_dataset("licensed")
    assert len(current) == 1
    assert resolve_parquet_path(catalog.parquet_path.iloc[-1]).exists()
    assert analysis_cache(licensed).parent != analysis_cache(manifest).parent
    # Refuse to publish a matching month with a conflicting settlement date.
    bad = DatasetWriter("licensed", {})
    bad.month(2024, 1, next(iter_chains(catalog))[1])
    with pytest.raises(ValueError, match="SET date mismatch"):
        bad.publish(values.assign(settlement_date=pd.Timestamp("2024-02-17")))
    assert load_dataset("licensed")[2] == manifest

    # Even a valid SET file from a different root fails before scoring.
    dest = tmp_path / "licensed/processed" / manifest["run_id"] / SET
    src = tmp_path / "synthetic/processed" / generated["run_id"] / SET
    shutil.copyfile(src, dest)
    with pytest.raises(ValueError, match="manifest"):
        load_dataset("licensed")
    # Updating the SET file entry alone cannot disguise its embedded origin.
    manifest["files"][SET]["sha256"] = fingerprint(dest)
    (tmp_path / "licensed/manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Source or run mismatch"):
        load_dataset("licensed")


def test_stale_keys_and_mixed_quotes_are_fatal(tmp_path):
    with pytest.raises(ValueError, match="ISD_DATASET"):
        load_dataset("")
    market = synthetic.SyntheticMarket(n_months=1, target_dtes=(30,))
    synthetic.write_synthetic_dataset(tmp_path, market)
    catalog, _, _ = load_dataset("synthetic", tmp_path)
    stale = catalog.head(1).assign(data_date=pd.Timestamp("1900-01-01"))
    with pytest.raises(KeyError, match="Stale catalogue key"):
        list(iter_chains(stale))
    with pytest.raises(ValueError, match="Missing"):
        list(iter_chains(catalog.assign(parquet_path=None)))
    with pytest.raises(ValueError, match="Duplicate"):
        list(iter_chains(pd.concat([catalog, catalog])))
    path = resolve_parquet_path(catalog.parquet_path.iloc[0])
    pd.DataFrame({"other": [1]}).to_parquet(path)
    with pytest.raises(ValueError, match="manifest"):
        load_dataset("synthetic", tmp_path)
