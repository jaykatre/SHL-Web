# Data

## `catalog_snapshot.csv`

377 SHL "Individual Test Solutions", scraped from SHL's public product catalog in 2025 with `notebooks/01_data_acquisition.ipynb`.

| Column | Notes |
|---|---|
| `id` | SHL's catalog entity ID (unique) |
| `Individual Test Solutions` | assessment name |
| `URL` | original catalog page |
| `Remote Testing (y/n)`, `Adaptive/IRT (y/n)` | stored as `Yes` / `No` |
| `Test Type` | space-separated codes (A, B, C, D, E, K, P, S) |
| `Description`, `Job Levels`, `Languages` | free text; lists are comma-separated |
| `Assessment Length` | minutes; sometimes `Untimed, approx. N`. 84 rows have no number (61 empty, others `Untimed`, `-`, `Variable`, `TBC`, `N/A`) and are parsed as unknown |

**This is a frozen snapshot.** SHL has since redesigned its website. The item-level catalog is gone, and the old `.../product-catalog/view/...` URLs now redirect to category pages. The snapshot is the only item-level source of this data, so it stays the core index.

## `live/shl_live.json`: live layer

Scraped from SHL's **current** site by `scripts/refresh_live_data.py` (see `src/shl_rec/live.py`):

- `pages`: SHL's current assessment pages (title, meta description, headings, main text, content hash).
- `redirects`: where each of the 377 snapshot URLs redirects today.

Each snapshot assessment is linked to a current page. The specific redirect target is used when there is one; if the old URL lands on the generic `/products/` page, the assessment's test type decides (e.g. `K` → Technical Skills). The API returns this as `current_url`.

How it stays fresh:

| Where | What | When |
|---|---|---|
| API startup (`LIVE_REFRESH_ON_STARTUP=true`) | Re-scrapes pages in a background thread; keeps serving the old copy until done | When the copy is older than `LIVE_MAX_AGE_HOURS` |
| GitHub Actions (`live-data-check.yml`) | Full refresh plus all 377 link checks, with a drift report in the run summary; fails if SHL changes its layout | Weekly, or run manually |
| Locally | `python scripts/refresh_live_data.py --check-links` | Before committing an updated copy |

The scraper honours robots.txt, identifies itself with a User-Agent, waits 1 s between requests and retries with backoff.
