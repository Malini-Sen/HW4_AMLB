# HW4: Who Should Be in the Room

Builds one shared 16-dimensional embedding space for 197 stocks and 200 investors. An investor-stock score is the cosine similarity of their two vectors.

## Files

| File | Purpose |
|---|---|
| `make_vectors.py` | Reproduces `stocks.csv` and `managers.csv` offline |
| `external.parquet` | The one external data file: one row per stock with its SIC code, a text embedding and the source filing |
| `stocks.csv`, `managers.csv` | The two vector tables produced by the script |

## How to run

1. Place the four supplied files (`companies.csv`, `filings.csv`, `holdings.csv`, `manager_info.csv`) in a folder named `data/` next to `make_vectors.py`. They are not stored in this repository.
2. Keep `external.parquet` in the same folder as the script. Put `check_tables.py` there too if you want the format check to run automatically.
3. Run:

```
pip install torch==2.14.1 numpy==2.4.6 pandas==2.2.3 scipy==1.16.3 pyarrow==23.0.1
python make_vectors.py
```

The script needs no network access. It writes `stocks.csv` and `managers.csv` to the current folder and runs `check_tables.py` if it is present.

## Environment

The tables were produced with Python 3.13 and these library versions (the Colab runtime's torch was `2.14.1+cu130`, a CUDA build; the script itself uses the CPU only):

| Library | Version |
|---|---|
| torch | 2.14.1 |
| numpy | 2.4.6 |
| pandas | 2.2.3 |
| scipy | 1.16.3 |
| pyarrow | 23.0.1 |

## Reproducibility

Random seeds are fixed, BPR training uses float64 on a single CPU thread, and SVD and BPR components have a fixed sign convention. Repeated runs on one machine give identical output.

## What `external.parquet` contains

One row per stock (197):

- **Identity:** `stock_id`, `ticker`, `status`, `listing_date`.
- **Industry:** `sic`, `sic_desc`, `sic2`. The SIC code is EDGAR's current record, not the code as of listing.
- **Source filing** (with `form`, `filing_date`, `accession`, `url`): for established stocks, an annual report filed by 2 March 2026; for 2025H2 IPOs, the final prospectus (424B4); for 2026 listings, the latest complete S-1/F-1 or amendment filed strictly before the listing date.
- **`bge_embedding`:** 768 numbers. Boilerplate sentences are removed from the filing's business or summary section, which is split into 150-word chunks (up to 16 per document) and embedded with `BAAI/bge-base-en-v1.5` (revision `70e8c52057794ed37381f7da00a03097927500a7`, maximum sequence length 256). The chunk embeddings are averaged and normalised.

Only `stock_id`, `sic` and `bge_embedding` are used by `make_vectors.py`; the other columns document and date each source.

## Method in brief

Each vector has 16 coordinates: one IPO-appetite coordinate, 10 SVD coordinates and 5 BPR coordinates. Stocks with no holdings (the 2026 listings and some late-2025 IPOs) take a weighted average of the vectors of their ten nearest text neighbours. See `design.md` for the full description.
