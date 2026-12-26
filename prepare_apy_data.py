import os
import numpy as np
import pandas as pd


FILES_MAP = {
    "Kharif": os.path.join("data", "raw", "kharif.xls"),
    "Rabi": os.path.join("data", "raw", "Rabi.xls"),
    "Summer": os.path.join("data", "raw", "summer.xls"),
    "Whole Year": os.path.join("data", "raw", "whole Year.xls"),
}

DISTRICT_NAME_MAP = {
    "Ahmadabad": "Ahmedabad",
    "Amreli": "Amreli",
    "Anand": "Anand",
    "Aravalli": "Aravalli",
    "Banas kantha": "Banaskantha",
    "Bharuch": "Bharuch",
    "Bhavnagar": "Bhavnagar",
    "Botad": "Botad",
    "Chhotaudepur": "Chhota Udepur",
    "Dang": "Dang",
    "Devbhumi dwarka": "Devbhumi Dwarka",
    "Dohad": "Dahod",
    "Gandhinagar": "Gandhinagar",
    "Gir somnath": "Gir Somnath",
    "Jamnagar": "Jamnagar",
    "Junagadh": "Junagadh",
    "Kachchh": "Kachchh",
    "Kheda": "Kheda",
    "Mahesana": "Mehsana",
    "Mahisagar": "Mahisagar",
    "Morbi": "Morbi",
    "Narmada": "Narmada",
    "Navsari": "Navsari",
    "Panch mahals": "Panchmahal",
    "Patan": "Patan",
    "Porbandar": "Porbandar",
    "Rajkot": "Rajkot",
    "Sabar kantha": "Sabarkantha",
    "Surat": "Surat",
    "Surendranagar": "Surendranagar",
    "Tapi": "Tapi",
    "Vadodara": "Vadodara",
    "Valsad": "Valsad",
}

DISTRICT_TO_ZONE = {
    "Dang": "Zone I",
    "Valsad": "Zone I",
    "Tapi": "Zone I",
    "Navsari": "Zone II",
    "Surat": "Zone II",
    "Bharuch": "Zone II",
    "Narmada": "Zone II",
    "Panchmahal": "Zone III",
    "Dahod": "Zone III",
    "Chhota Udepur": "Zone III",
    "Mahisagar": "Zone III",
    "Vadodara": "Zone III",
    "Anand": "Zone IV",
    "Kheda": "Zone IV",
    "Gandhinagar": "Zone IV",
    "Mehsana": "Zone IV",
    "Sabarkantha": "Zone IV",
    "Aravalli": "Zone IV",
    "Banaskantha": "Zone IV",
    "Patan": "Zone V",
    "Kachchh": "Zone V",
    "Surendranagar": "Zone VI",
    "Morbi": "Zone VI",
    "Jamnagar": "Zone VI",
    "Devbhumi Dwarka": "Zone VI",
    "Rajkot": "Zone VI",
    "Botad": "Zone VI",
    "Amreli": "Zone VII",
    "Bhavnagar": "Zone VII",
    "Junagadh": "Zone VII",
    "Gir Somnath": "Zone VII",
    "Porbandar": "Zone VII",
    "Ahmedabad": "Zone VIII",
}


def parse_desagri_html(filepath: str) -> pd.DataFrame:
    df = pd.read_html(filepath)[0]
    meta_cols = {}
    crop_triplets = {}

    for col in df.columns:
        c0, c1, c2 = str(col[0]).strip(), str(col[1]).strip(), str(col[2]).strip()
        if c0 in ("State", "District", "Year"):
            meta_cols[c0] = col
        else:
            crop_triplets.setdefault((c0, c1), {})[c2] = col

    state_clean = df[meta_cols["State"]].astype(str).str.replace(r"^\d+\.\s*", "", regex=True).str.strip()
    dist_clean = df[meta_cols["District"]].astype(str).str.replace(r"^\d+\.\s*", "", regex=True).str.strip()
    year_clean = df[meta_cols["Year"]].astype(str).str.replace(r"\s+", "", regex=True)

    records = []
    for (crop, season), metric_map in crop_triplets.items():
        area_col = [v for k, v in metric_map.items() if "Area" in k][0]
        prod_col = [v for k, v in metric_map.items() if "Production" in k][0]
        yld_col = [v for k, v in metric_map.items() if "Yield" in k][0]
        prod_unit = [k for k in metric_map.keys() if "Production" in k][0]
        yld_unit = [k for k in metric_map.keys() if "Yield" in k][0]

        records.append(
            pd.DataFrame(
                {
                    "state": state_clean,
                    "district_raw": dist_clean,
                    "year_label": year_clean,
                    "season": season.strip(),
                    "crop": crop.strip(),
                    "area_ha": pd.to_numeric(df[area_col], errors="coerce"),
                    "production_raw": pd.to_numeric(df[prod_col], errors="coerce"),
                    "production_unit": prod_unit,
                    "yield_raw": pd.to_numeric(df[yld_col], errors="coerce"),
                    "yield_unit": yld_unit,
                }
            )
        )
    return pd.concat(records, ignore_index=True)


def main():
    parts = []
    for label, path in FILES_MAP.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"File missing: {path}")
        print(f"Reading {label}: {path}")
        parts.append(parse_desagri_html(path))

    raw_all = pd.concat(parts, ignore_index=True)
    clean = raw_all.dropna(subset=["area_ha", "production_raw", "yield_raw"]).copy()
    clean = clean[(clean["area_ha"] > 0) & (clean["production_raw"] > 0) & (clean["yield_raw"] > 0)].copy()

    # Naming cleanup
    clean["crop"] = clean["crop"].replace(
        {
            "Rapeseed &Mustard": "Rapeseed & Mustard",
            "other oilseeds": "Other oilseeds",
        }
    )
    clean["district"] = clean["district_raw"].map(DISTRICT_NAME_MAP)
    clean["year_start"] = clean["year_label"].str.split("-").str[0].astype(int)

    # Cotton(lint) Bales -> Tonnes (1 bale = 170 kg = 0.17 tonnes)
    is_bales = clean["production_unit"].str.contains("Bales", case=False)
    clean["production_tonnes"] = np.where(is_bales, clean["production_raw"] * 0.17, clean["production_raw"])
    clean["yield_t_ha"] = np.where(is_bales, clean["yield_raw"] * 0.17, clean["yield_raw"])

    # Zone lookup merge
    clean["zone_code"] = clean["district"].map(DISTRICT_TO_ZONE)
    zones = pd.read_csv(os.path.join("data", "reference_tables", "03_gujarat_agro_zones.csv")).copy()
    zones["rainfall_max_mm_clean"] = zones["rainfall_max_mm"].fillna(2200.0)
    zones["rainfall_mid_mm"] = (zones["rainfall_min_mm"] + zones["rainfall_max_mm_clean"]) / 2.0
    zones["fertility_k_clean"] = zones["fertility_k"].fillna("Unknown")

    fert_map = {"Poor": 1, "Low": 2, "Low-Medium": 2.5, "Medium": 3, "Medium-High": 3.5, "High": 4, "Unknown": np.nan}
    zones["fert_n_score"] = zones["fertility_n"].map(fert_map)
    zones["fert_p_score"] = zones["fertility_p"].map(fert_map)
    zones["fert_k_score"] = zones["fertility_k_clean"].map(fert_map)

    clean = clean.merge(
        zones[
            [
                "zone_code",
                "zone_name",
                "climate_type",
                "rainfall_min_mm",
                "rainfall_max_mm",
                "rainfall_mid_mm",
                "fertility_n",
                "fertility_p",
                "fertility_k_clean",
                "fert_n_score",
                "fert_p_score",
                "fert_k_score",
            ]
        ],
        on="zone_code",
        how="left",
    ).rename(columns={"fertility_k_clean": "fertility_k"})

    # Groundwater CGWB 2025 merge
    gw = pd.read_csv(os.path.join("data", "reference_tables", "09_groundwater_cgwb2025.csv")).copy()
    gw_dist_map = {
        "Banaskantha": "Banaskantha",
        "Patan": "Patan",
        "Gandhinagar": "Gandhinagar",
        "Mahesana": "Mehsana",
        "Sabarkantha": "Sabarkantha",
        "Ahmedabad (District)": "Ahmedabad",
        "Devbhumi Dwarka": "Devbhumi Dwarka",
    }
    gw_dist = gw[gw["entity"].isin(gw_dist_map.keys())].copy()
    gw_dist["district"] = gw_dist["entity"].map(gw_dist_map)
    gw_state_pct = float(gw.loc[gw["entity"] == "Gujarat (Statewide)", "extraction_stage_pct"].iloc[0])

    clean = clean.merge(
        gw_dist[["district", "extraction_stage_pct", "status_category"]].rename(
            columns={"extraction_stage_pct": "gw_extraction_pct", "status_category": "gw_status"}
        ),
        on="district",
        how="left",
    )
    clean["gw_data_level"] = np.where(
        clean["gw_extraction_pct"].notna(), "District (CGWB 2025)", "Statewide Benchmark Fallback"
    )
    clean["gw_extraction_pct"] = clean["gw_extraction_pct"].fillna(gw_state_pct)
    clean["gw_status"] = clean["gw_status"].fillna("Safe (Statewide Fallback)")

    # Anomaly & noise flags
    clean["is_anomaly_flag"] = (
        (clean["year_label"] == "2022-2023")
        & (clean["crop"] == "Potato")
        & (clean["district"].isin(["Banaskantha", "Kachchh", "Gandhinagar", "Mehsana", "Patan"]))
    )
    clean["is_tiny_area"] = clean["area_ha"] < 50

    out_path = os.path.join("data", "processed", "gujarat_apy_master_clean.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    clean = clean.sort_values(["year_start", "district", "season", "crop"]).reset_index(drop=True)
    clean.to_csv(out_path, index=False)

    print(f"\nDONE! Saved: {out_path}")
    print(f"Shape: {clean.shape} | Districts: {clean['district'].nunique()} | Crops: {clean['crop'].nunique()}")
    print(f"Anomaly flagged rows: {int(clean['is_anomaly_flag'].sum())}")


if __name__ == "__main__":
    main()
