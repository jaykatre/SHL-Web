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

**This is a frozen snapshot.** SHL has since redesigned its website. The item-level catalog is gone, and the old `.../product-catalog/view/...` URLs now redirect to category pages. The snapshot is the only item-level source of this data, so it stays the core index. A live layer that tracks SHL's current product pages is added in Phase 1.
