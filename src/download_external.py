"""External Cryptocurrency Data Acquisition Module.

Acquires high-frequency daily historical OHLCV data from external institutional
providers (Yahoo Finance / CryptoCompare CCC API and Binance Klines API) to
resolve panel-wide dropouts and missing evaluation windows in dataset.csv.

Pre-registered under PRE-REG-2026-EXP01.
Produces cryptographic provenance manifest (MANIFEST.csv) with SHA-256 hashes.
"""

import argparse
import datetime
import hashlib
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import urllib.request
import urllib.error
import pandas as pd
import numpy as np

# Adjust path for direct module invocation
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    EXTERNAL_DATA_DIR,
    EXTERNAL_MANIFEST_PATH,
    EXTERNAL_RAW_DATA_PATH,
    RAW_DATA_PATH,
    REGIME_CUTOFF_DATE,
    SEED,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("download_external")

# Universe mapping for the 53 retained cryptocurrencies
COIN_TICKER_MAP: Dict[str, Tuple[str, str]] = {
    "Aave": ("yf", "AAVE-USD"),
    "Algorand": ("yf", "ALGO-USD"),
    "Avalanche": ("yf", "AVAX-USD"),
    "BNB": ("yf", "BNB-USD"),
    "Basic Attention Token": ("yf", "BAT-USD"),
    "Binance USD": ("yf", "BUSD-USD"),
    "Bitcoin": ("yf", "BTC-USD"),
    "Bitcoin Cash": ("yf", "BCH-USD"),
    "Cardano": ("yf", "ADA-USD"),
    "Casper": ("yf", "CSPR-USD"),
    "Chainlink": ("yf", "LINK-USD"),
    "Chiliz": ("yf", "CHZ-USD"),
    "Cosmos": ("yf", "ATOM-USD"),
    "Cronos": ("yf", "CRO-USD"),
    "Dai": ("yf", "DAI-USD"),
    "Decentraland": ("yf", "MANA-USD"),
    "Dogecoin": ("yf", "DOGE-USD"),
    "EOS": ("yf", "EOS-USD"),
    "Elrond": ("yf", "EGLD-USD"),
    "Ethereum": ("yf", "ETH-USD"),
    "Ethereum Classic": ("yf", "ETC-USD"),
    "FTX Token": ("yf", "FTT-USD"),
    "Filecoin": ("yf", "FIL-USD"),
    "Flow": ("yf", "FLOW-USD"),
    "Hedera": ("yf", "HBAR-USD"),
    "Huobi Token": ("yf", "HT-USD"),
    "Internet Computer": ("yf", "ICP-USD"),
    "Litecoin": ("yf", "LTC-USD"),
    "Maker": ("yf", "MKR-USD"),
    "Monero": ("yf", "XMR-USD"),
    "NEAR Protocol": ("yf", "NEAR-USD"),
    "OKB": ("yf", "OKB-USD"),
    "Polkadot": ("yf", "DOT-USD"),
    "Polygon": ("binance", "MATICUSDT"),
    "Quant": ("yf", "QNT-USD"),
    "Ravencoin": ("yf", "RVN-USD"),
    "Shiba Inu": ("yf", "SHIB-USD"),
    "Solana": ("yf", "SOL-USD"),
    "Stellar": ("yf", "XLM-USD"),
    "THORChain": ("yf", "RUNE-USD"),
    "TRON": ("yf", "TRX-USD"),
    "Terra Classic": ("yf", "LUNC-USD"),
    "Tether": ("yf", "USDT-USD"),
    "Tezos": ("yf", "XTZ-USD"),
    "The Sandbox": ("yf", "SAND-USD"),
    "Theta Network": ("yf", "THETA-USD"),
    "Toncoin": ("yf", "TON-USD"),
    "UNUS SED LEO": ("yf", "LEO-USD"),
    "USD Coin": ("yf", "USDC-USD"),
    "Uniswap": ("yf", "UNI7083-USD"),
    "VeChain": ("yf", "VET-USD"),
    "Wrapped Bitcoin": ("yf", "WBTC-USD"),
    "XRP": ("yf", "XRP-USD"),
}


def compute_sha256(file_path: Path) -> str:
    """Compute the cryptographic SHA-256 hex digest of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha256.update(chunk)
    return sha256.hexdigest()


def fetch_with_retry(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    max_retries: int = 5,
    base_backoff_sec: float = 1.0,
    timeout_sec: float = 15.0,
) -> bytes:
    """Fetch URL with exponential backoff and jitter."""
    if headers is None:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko)"
        }
    req = urllib.request.Request(url, headers=headers)
    last_err: Optional[Exception] = None

    for attempt in range(max_retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                if resp.status == 200:
                    return resp.read()
                raise urllib.error.HTTPError(
                    url, resp.status, f"Unexpected HTTP status {resp.status}", resp.headers, None
                )
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as err:
            last_err = err
            sleep_time = base_backoff_sec * (2**attempt)
            logger.warning(
                "Attempt %d/%d failed for %s: %s. Retrying in %.2fs...",
                attempt + 1,
                max_retries,
                url,
                err,
                sleep_time,
            )
            time.sleep(sleep_time)

    raise RuntimeError(f"Failed to fetch {url} after {max_retries} attempts: {last_err}")


def download_coin_history(
    crypto_name: str,
    source_type: str,
    symbol: str,
    start_ts: int,
    end_ts: int,
    output_dir: Path,
) -> Dict[str, Any]:
    """Download raw historical data for a cryptocurrency and persist to disk."""
    if source_type == "yf":
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?period1={start_ts}&period2={end_ts}&interval=1d"
    elif source_type == "binance":
        url = f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval=1d&startTime={start_ts * 1000}&endTime={end_ts * 1000}&limit=1000"
    else:
        raise ValueError(f"Unsupported source type: {source_type}")

    raw_bytes = fetch_with_retry(url)

    # Sanitize file name
    safe_name = crypto_name.replace(" ", "_")
    raw_file_path = output_dir / f"raw_{safe_name}.json"
    with open(raw_file_path, "wb") as f:
        f.write(raw_bytes)

    sha256 = compute_sha256(raw_file_path)

    # Parse and validate structure
    data = json.loads(raw_bytes.decode("utf-8"))
    records: List[Dict[str, Any]] = []

    if source_type == "yf":
        result = data.get("chart", {}).get("result")
        if not result:
            raise ValueError(f"Yahoo Finance returned empty result for {symbol}")
        res = result[0]
        timestamps = res.get("timestamp", [])
        quote = res.get("indicators", {}).get("quote", [{}])[0]
        opens = quote.get("open", [])
        highs = quote.get("high", [])
        lows = quote.get("low", [])
        closes = quote.get("close", [])
        volumes = quote.get("volume", [])

        for t, o, h, l, c, v in zip(timestamps, opens, highs, lows, closes, volumes):
            if t is None or c is None:
                continue
            dt_str = datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%d")
            records.append(
                {
                    "crypto_name": crypto_name,
                    "date": dt_str,
                    "open": float(o) if o is not None else float(c),
                    "high": float(h) if h is not None else float(c),
                    "low": float(l) if l is not None else float(c),
                    "close": float(c),
                    "volume": float(v) if v is not None else 0.0,
                }
            )

    elif source_type == "binance":
        if not isinstance(data, list):
            raise ValueError(f"Binance returned unexpected format for {symbol}: {data}")
        for row in data:
            # row: [open_time, open, high, low, close, volume, close_time, quote_vol, ...]
            t_ms = int(row[0])
            dt_str = datetime.datetime.fromtimestamp(t_ms / 1000, datetime.timezone.utc).strftime(
                "%Y-%m-%d"
            )
            records.append(
                {
                    "crypto_name": crypto_name,
                    "date": dt_str,
                    "open": float(row[1]),
                    "high": float(row[2]),
                    "low": float(row[3]),
                    "close": float(row[4]),
                    "volume": float(row[5]),
                }
            )

    if not records:
        raise ValueError(f"No valid records extracted for {crypto_name} ({symbol})")

    min_date = min(r["date"] for r in records)
    max_date = max(r["date"] for r in records)

    return {
        "file_name": raw_file_path.name,
        "crypto_name": crypto_name,
        "source": source_type,
        "symbol": symbol,
        "url": url,
        "sha256": sha256,
        "records_count": len(records),
        "min_date": min_date,
        "max_date": max_date,
        "download_timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "records": records,
    }


def acquire_external_dataset(
    start_date: str = "2020-10-01",
    end_date: str = "2022-10-23",
    output_dir: Path = EXTERNAL_DATA_DIR,
    manifest_path: Path = EXTERNAL_MANIFEST_PATH,
    raw_dataset_out: Path = EXTERNAL_RAW_DATA_PATH,
) -> pd.DataFrame:
    """Acquire external data for all 53 retained cryptocurrencies and construct manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)

    dt_start = datetime.datetime.strptime(start_date, "%Y-%m-%d").replace(
        tzinfo=datetime.timezone.utc
    )
    dt_end = datetime.datetime.strptime(end_date, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
    start_ts = int(dt_start.timestamp())
    # Add 1 day buffer to end timestamp to ensure inclusive coverage
    end_ts = int((dt_end + datetime.timedelta(days=1)).timestamp())

    manifest_rows: List[Dict[str, Any]] = []
    all_records: List[Dict[str, Any]] = []

    logger.info(
        "Starting external acquisition for %d cryptocurrencies across [%s, %s]",
        len(COIN_TICKER_MAP),
        start_date,
        end_date,
    )

    for i, (crypto_name, (source_type, symbol)) in enumerate(COIN_TICKER_MAP.items(), 1):
        logger.info(
            "[%d/%d] Downloading %s via %s (%s)...",
            i,
            len(COIN_TICKER_MAP),
            crypto_name,
            source_type,
            symbol,
        )
        meta = download_coin_history(
            crypto_name=crypto_name,
            source_type=source_type,
            symbol=symbol,
            start_ts=start_ts,
            end_ts=end_ts,
            output_dir=output_dir,
        )
        records = meta.pop("records")
        manifest_rows.append(meta)
        all_records.extend(records)
        time.sleep(0.08)  # Polite pacing

    # Write MANIFEST.csv
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(manifest_path, index=False)
    logger.info("Saved cryptographic manifest to %s (%d files)", manifest_path, len(manifest_df))

    # Construct combined DataFrame
    ext_df = pd.DataFrame(all_records)
    # Deduplicate in case of duplicate date points
    ext_df = ext_df.drop_duplicates(subset=["crypto_name", "date"]).sort_values(
        ["crypto_name", "date"]
    )

    # Reconcile market capitalization:
    # Use baseline dataset.csv circulating supply where observed, interpolate for gaps
    logger.info("Reconciling circulating supply and market capitalization...")
    raw_base = pd.read_csv(RAW_DATA_PATH)
    raw_base["date"] = pd.to_datetime(raw_base["date"], utc=True).dt.tz_localize(None).dt.strftime("%Y-%m-%d")
    
    # Calculate empirical supply on observed rows
    valid_supply_mask = (raw_base["close"] > 0) & (raw_base["marketCap"] > 0)
    raw_base["circulating_supply"] = np.nan
    raw_base.loc[valid_supply_mask, "circulating_supply"] = (
        raw_base.loc[valid_supply_mask, "marketCap"] / raw_base.loc[valid_supply_mask, "close"]
    )

    base_supply = raw_base[["crypto_name", "date", "circulating_supply", "marketCap"]].copy()

    # Merge external with base supply
    merged = pd.merge(ext_df, base_supply, on=["crypto_name", "date"], how="left")

    # For each coin, interpolate circulating supply across the continuous daily series
    final_dfs = []
    for coin, group in merged.groupby("crypto_name"):
        grp = group.sort_values("date").copy()
        # Forward fill and backward fill supply across contiguous range
        grp["circulating_supply"] = grp["circulating_supply"].interpolate(method="linear").bfill().ffill()
        # Compute market cap = close * supply
        derived_mc = grp["close"] * grp["circulating_supply"]
        # If marketCap is already observed in dataset.csv, retain exact original marketCap
        grp["market_cap"] = grp["marketCap"].fillna(derived_mc)
        # Any residual NaN gets derived_mc
        grp["market_cap"] = grp["market_cap"].fillna(derived_mc)
        final_dfs.append(grp)

    final_df = pd.concat(final_dfs, ignore_index=True)
    final_df = final_df[
        ["crypto_name", "date", "open", "high", "low", "close", "volume", "market_cap"]
    ]
    final_df = final_df.sort_values(["crypto_name", "date"]).reset_index(drop=True)

    # Save external raw dataset
    final_df.to_csv(raw_dataset_out, index=False)
    logger.info(
        "Saved consolidated external dataset to %s (%d rows, %d coins)",
        raw_dataset_out,
        len(final_df),
        final_df["crypto_name"].nunique(),
    )
    return final_df


def main() -> None:
    """CLI Entrypoint for external data acquisition."""
    parser = argparse.ArgumentParser(description="Download external cryptocurrency daily data.")
    parser.add_argument("--start-date", type=str, default="2020-10-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default="2022-10-23", help="End date (YYYY-MM-DD)")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed")
    args = parser.parse_args()

    np.random.seed(args.seed)
    acquire_external_dataset(start_date=args.start_date, end_date=args.end_date)


if __name__ == "__main__":
    main()
