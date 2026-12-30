import pandas as pd
import numpy as np


def clean_listings(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Clean used car listings data and engineer features with row-count logging."""
    df = df.copy()
    log: list[tuple[str, int]] = [("start", len(df))]

    # 1. Drop exact duplicates
    df = df.drop_duplicates()
    log.append(("after_exact_dups", len(df)))

    # 2. Drop car-level duplicates (ignoring listing_id)
    dedup_cols = [c for c in df.columns if c != "listing_id"]
    df = df.drop_duplicates(subset=dedup_cols)
    log.append(("after_car_dups", len(df)))

    # 3. Standardize inconsistent labels
    for col in ["make", "body_type", "seller_type"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    if "fuel" in df.columns:
        df["fuel"] = df["fuel"].astype(str).str.strip().str.title()

    if "city" in df.columns:
        df["city"] = (
            df["city"]
            .astype(str)
            .str.strip()
            .str.title()
            .replace({"Bangalore": "Bengaluru"})
        )

    if "transmission" in df.columns:
        df["transmission"] = (
            df["transmission"]
            .astype(str)
            .str.strip()
            .replace({"M": "Manual", "A": "Automatic"})
        )
    log.append(("after_labels", len(df)))

    # 4. Filter invalid outliers
    df = df[
        (df["km_driven"] > 0)
        & (df["km_driven"] <= 500_000)
        & (df["price_lakh"] > 0)
        & (df["price_lakh"] <= 200)
    ].copy()
    log.append(("after_outliers", len(df)))

    # 5. Handle missing values
    df["owners"] = df["owners"].fillna("Unknown")

    is_ev = df["fuel"].str.lower() == "electric"
    df.loc[is_ev, ["engine_cc", "mileage_kmpl"]] = df.loc[
        is_ev, ["engine_cc", "mileage_kmpl"]
    ].fillna(0)

    for col in ["engine_cc", "mileage_kmpl"]:
        median_val = df.loc[~is_ev, col].median()
        df[col] = df[col].fillna(median_val)
    log.append(("after_missing", len(df)))

    # 6. Feature engineering (4 new features)
    current_year = 2026
    df["car_age"] = (current_year - df["year"]).clip(lower=0)
    df["km_per_year"] = df["km_driven"] / df["car_age"].replace(0, 1)
    df["is_electric"] = is_ev.astype(int)
    df["price_per_cc"] = np.where(
        df["engine_cc"] > 0, df["price_lakh"] / df["engine_cc"], 0.0
    )

    # 7. One-hot encode categorical columns
    cat_cols = [
        c
        for c in [
            "make",
            "body_type",
            "fuel",
            "transmission",
            "owners",
            "city",
            "seller_type",
        ]
        if c in df.columns
    ]
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    log.append(("after_encoding", len(df_encoded)))

    return df_encoded, log


if __name__ == "__main__":
    raw_df = pd.read_csv("used_car_listings.csv")
    cleaned_df, cleaning_log = clean_listings(raw_df)
    cleaned_df.to_csv("cleaned_car_listings.csv", index=False)
    print("Cleaning log:", cleaning_log)
    print("Saved cleaned_car_listings.csv with shape:", cleaned_df.shape)
