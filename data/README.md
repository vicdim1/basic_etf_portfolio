# Data

## prices.parquet

The pipeline reads `data/prices.parquet`. **The file is not committed to this repository.**

It is the primary price panel of the [ML4T: Foundations](https://ml4trading.io/learn/foundations/) course by Stefan Jansen, used unchanged from the course release. It is licensed course material, so only course students can get it, from the course itself.

To run the pipeline, put the file in this folder. Course students: copy `data/prices.parquet` from your private fork of the course repository.

The file the results were checked on:

| | |
|---|---|
| Rows | 470,662 (one per ETF per session) |
| ETFs | 100 |
| Sessions | 2006-01-03 to 2025-12-31 |
| Columns | `timestamp`, `symbol`, `open`, `high`, `low`, `close`, `volume` |
| Prices | split- and dividend-adjusted (Yahoo Finance `auto_adjust=True`) |
| Volume | on the matching split-adjusted share basis |
| Original source | Yahoo Finance, fetched by the course through `ml4t-data` |
| Size | 13,393,934 bytes |
| SHA-256 | `1fda7b376e99edddfbe7a4afb2c49943ab6d9786e5c74645cae68b5dfb68ced5` |

The pipeline prints the first 16 characters of the SHA-256 as the data fingerprint (`1fda7b376e99eddd`). If that changes, the file is no longer the course file.

## Without the course file

The same 100 ETFs can be fetched from Yahoo Finance with `ml4t-data` or `yfinance`. Save the result as `data/prices.parquet` with the same seven columns and types (`timestamp` as a UTC datetime). Yahoo revises adjusted history, so the numbers will differ slightly from the course file and the data fingerprint will change.
