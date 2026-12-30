# Used Car Listings — Data Cleaning & Feature Engineering (Task 2)

This repository contains the data cleaning pipeline, notebook, and cleaned output for `used_car_listings.csv`.

## Files
- `Copy of Untitled2.ipynb` — Exploratory cleaning notebook with step-by-step code and outputs
- `cleaning_pipeline.py` — Reusable `clean_listings(df)` pipeline function
- `cleaned_car_listings.csv` — Final cleaned and encoded dataset (`4,168` rows × `42` columns)

## Cleaning Log Table

| Step | Rows Before | Rows After | Reason / Decision |
|------|-------------|------------|-------------------|
| Initial Load | — | 4,269 | Raw `used_car_listings.csv` loaded |
| Exact Duplicates | 4,269 | 4,244 | Dropped 25 identical rows |
| Car-Level Duplicates | 4,244 | 4,180 | Dropped 64 duplicate car listings ignoring `listing_id` |
| Label Standardization | 4,180 | 4,180 | Stripped whitespace; title-cased `fuel` & `city`; mapped `M/A` → `Manual/Automatic` and `Bangalore` → `Bengaluru` |
| Outlier Filtering | 4,180 | 4,168 | Removed 12 rows outside valid bounds (`0 < km_driven <= 500,000` and `0 < price_lakh <= 200`) |
| Missing Values | 4,168 | 4,168 | Filled `owners` with `"Unknown"`; set `engine_cc` & `mileage_kmpl` to `0` for EVs and median otherwise |
| Feature Engineering & Encoding | 4,168 | 4,168 | Added 4 features (`car_age`, `km_per_year`, `is_electric`, `price_per_cc`) and one-hot encoded 7 categorical columns |

## How to Run
```bash
python cleaning_pipeline.py
