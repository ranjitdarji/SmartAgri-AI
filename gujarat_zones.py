"""
gujarat_zones.py
Hybrid Agro-Climatic Knowledge & Rule Engine for SmartAgri AI (Gujarat Edition).
Sources aligned with ICAR / GoG Agro-Climatic Zones, CGWB 2025 Assessment,
and ICAR-CSSRI / Soil Health Card benchmarks.
"""

AGRO_CLIMATIC_ZONES = {
    "Zone I: South Gujarat (Heavy Rainfall & Hilly)": {
        "short_name": "South Gujarat (Heavy Rainfall & Hilly)",
        "rainfall_range": ">= 1,500 mm (~63 rainy days)",
        "rainfall_min_mm": 1500.0,
        "rainfall_max_mm": 2000.0,
        "soil_type": "Deep Black, Coastal Alluvial, Lateritic & Shallow Hill/Forest Soils",
        "npk_baseline": "N: Poor | P: Medium | K: Medium",
        "defaults": {"N": 45.0, "P": 40.0, "K": 45.0, "ph": 6.2, "rainfall": 1600.0},
        "signature_crops": [
            "Paddy (Rice)",
            "Ragi / Hill Millets",
            "Sorghum (Jowar)",
            "Mango",
            "Sapota (Chikoo)",
            "Cotton",
            "Vegetables",
        ],
        "regional_note": (
            "High-rainfall humid zone. Dang is India's first 100% natural farming district; "
            "Navsari anchors GI-tagged Amalsad Chikoo."
        ),
    },
    "Zone II: South Gujarat": {
        "short_name": "South Gujarat",
        "rainfall_range": "1,000 - 1,500 mm",
        "rainfall_min_mm": 1000.0,
        "rainfall_max_mm": 1500.0,
        "soil_type": "Very Deep Black Clayey (Regur / Vertisols)",
        "npk_baseline": "N: Poor | P: Medium | K: Medium",
        "defaults": {"N": 55.0, "P": 45.0, "K": 45.0, "ph": 7.4, "rainfall": 1200.0},
        "signature_crops": [
            "Sugarcane",
            "Banana",
            "Paddy (Rice)",
            "Cotton",
            "Wheat",
            "Horticultural Crops",
        ],
        "regional_note": (
            "Deep moisture-retentive black clay with perennial canals supports high-yield "
            "sugarcane (Surat) and banana (Bharuch ~71.2 t/ha). Ensure proper drainage."
        ),
    },
    "Zone III: Middle Gujarat": {
        "short_name": "Middle Gujarat",
        "rainfall_range": "800 - 1,000 mm",
        "rainfall_min_mm": 800.0,
        "rainfall_max_mm": 1000.0,
        "soil_type": "Deep/Medium Black to Loamy Sand (Goradu)",
        "npk_baseline": "N: Low | P: Medium | K: High",
        "defaults": {"N": 50.0, "P": 45.0, "K": 70.0, "ph": 7.2, "rainfall": 900.0},
        "signature_crops": [
            "Cotton",
            "Tobacco",
            "Maize",
            "Pearl Millet (Bajra)",
            "Paddy (Rice)",
            "Pulses (Tur)",
            "Banana",
            "Sugarcane",
        ],
        "regional_note": (
            "Eastern tribal hills (Dahod, Panchmahal) form Gujarat's maize belt, while "
            "Vadodara/Anand pockets excel in cotton, tobacco, and pulses."
        ),
    },
    "Zone IV: North Gujarat": {
        "short_name": "North Gujarat",
        "rainfall_range": "625 - 875 mm",
        "rainfall_min_mm": 625.0,
        "rainfall_max_mm": 875.0,
        "soil_type": "Sandy Loam (Goradu) to Sandy Alluvial",
        "npk_baseline": "N: Poor | P: Medium | K: Medium",
        "defaults": {"N": 50.0, "P": 40.0, "K": 45.0, "ph": 7.6, "rainfall": 700.0},
        "signature_crops": [
            "Potato",
            "Castor",
            "Cumin (Jeera)",
            "Fennel (Saunf)",
            "Isabgol",
            "Mustard",
            "Pearl Millet (Bajra)",
            "Tobacco",
            "Wheat",
            "Vegetables",
        ],
        "regional_note": (
            "India's #1 processed-potato belt (Banaskantha/Deesa & Sabarkantha) and Unjha APMC "
            "spice hub (GI-tagged Unjha Cumin, Fennel, Isabgol). Strong drip adoption is crucial."
        ),
    },
    "Zone V: North-West Arid Zone": {
        "short_name": "North-West Arid Zone",
        "rainfall_range": "250 - 500 mm (~18 rainy days; CV > 60%)",
        "rainfall_min_mm": 250.0,
        "rainfall_max_mm": 500.0,
        "soil_type": "Sandy & Saline Aridisols (Rann & Coastal Fringes)",
        "npk_baseline": "N: Low | P: Low | K: Low",
        "defaults": {"N": 35.0, "P": 25.0, "K": 30.0, "ph": 8.1, "rainfall": 350.0},
        "signature_crops": [
            "Pearl Millet (Bajra)",
            "Castor",
            "Cumin (Jeera)",
            "Date Palm (Kachchhi Kharek)",
            "Guar",
            "Pomegranate",
            "Groundnut",
            "Cotton",
        ],
        "regional_note": (
            "Extreme arid heat and salinity risk. Prefer drought- and salt-hardy crops like "
            "Bajra, Castor, Guar, Cumin, and Kachchhi Kharek (>85% of India's date palm area)."
        ),
    },
    "Zone VI: North Saurashtra": {
        "short_name": "North Saurashtra",
        "rainfall_range": "400 - 700 mm",
        "rainfall_min_mm": 400.0,
        "rainfall_max_mm": 700.0,
        "soil_type": "Shallow to Medium Black (Calcareous)",
        "npk_baseline": "N: Medium-High | P: Low | K: Low-Medium",
        "defaults": {"N": 70.0, "P": 28.0, "K": 35.0, "ph": 7.8, "rainfall": 550.0},
        "signature_crops": [
            "Groundnut",
            "Cotton",
            "Cumin (Jeera)",
            "Sesame (Til)",
            "Pearl Millet (Bajra)",
            "Onion",
        ],
        "regional_note": (
            "Shallow calcareous black soil dries quickly during monsoon breaks. Saurashtra "
            "anchors Gujarat's #1 national groundnut share (43.7%). Check-dams & drip help greatly."
        ),
    },
    "Zone VII: South Saurashtra": {
        "short_name": "South Saurashtra",
        "rainfall_range": "625 - 750 mm",
        "rainfall_min_mm": 625.0,
        "rainfall_max_mm": 750.0,
        "soil_type": "Shallow to Medium Black & Calcareous",
        "npk_baseline": "N: Medium-High | P: Low | K: High",
        "defaults": {"N": 70.0, "P": 28.0, "K": 70.0, "ph": 7.7, "rainfall": 680.0},
        "signature_crops": [
            "Groundnut",
            "Wheat",
            "Pulses (Gram/Tur)",
            "Gir Kesar Mango",
            "Onion",
            "Garlic",
            "Coriander",
            "Coconut",
            "Sugarcane",
        ],
        "regional_note": (
            "High-value oilseed, onion (Bhavnagar/Amreli), and GI-tagged Gir Kesar Mango belt "
            "(Junagadh/Gir Somnath). Watch out for alkaline iron lock-up in calcareous soil."
        ),
    },
    "Zone VIII: Bhal & Coastal Area": {
        "short_name": "Bhal & Coastal Area",
        "rainfall_range": "625 - 1,000 mm",
        "rainfall_min_mm": 625.0,
        "rainfall_max_mm": 1000.0,
        "soil_type": "Medium Black, Poorly Drained & Saline-Sodic (Kharopat)",
        "npk_baseline": "N: Poor | P: Medium | K: Medium",
        "defaults": {"N": 45.0, "P": 40.0, "K": 45.0, "ph": 8.2, "rainfall": 720.0},
        "signature_crops": [
            "Bhalia Durum Wheat (GW-1)",
            "Salt-Tolerant Desi Cotton (G. Cot. 23)",
            "Sorghum (Jowar)",
            "Dill (Suva)",
            "Pearl Millet (Bajra)",
            "Salvadora (Pilu)",
        ],
        "regional_note": (
            "High salinity and poor drainage. Bunded rainwater conservation enables GI-tagged "
            "rainfed Bhalia durum wheat (25-50% price premium) and G. Cot. 23 cotton."
        ),
    },
}


# All 34 Gujarat Districts (including Vav-Tharad formed on 2 Oct 2025) + 3 sub-regions
DISTRICT_TO_ZONE = {
    "Ahmedabad": "Zone IV: North Gujarat",
    "Amreli": "Zone VII: South Saurashtra",
    "Anand": "Zone IV: North Gujarat",
    "Aravalli": "Zone IV: North Gujarat",
    "Banaskantha": "Zone IV: North Gujarat",
    "Bharuch": "Zone II: South Gujarat",
    "Bhavnagar": "Zone VII: South Saurashtra",
    "Botad": "Zone VI: North Saurashtra",
    "Chhota Udepur": "Zone III: Middle Gujarat",
    "Dahod": "Zone III: Middle Gujarat",
    "Dang": "Zone I: South Gujarat (Heavy Rainfall & Hilly)",
    "Devbhumi Dwarka": "Zone VI: North Saurashtra",
    "Gandhinagar": "Zone IV: North Gujarat",
    "Gir Somnath": "Zone VII: South Saurashtra",
    "Jamnagar": "Zone VI: North Saurashtra",
    "Junagadh": "Zone VII: South Saurashtra",
    "Kachchh": "Zone V: North-West Arid Zone",
    "Kheda": "Zone IV: North Gujarat",
    "Mahisagar": "Zone III: Middle Gujarat",
    "Mehsana": "Zone IV: North Gujarat",
    "Morbi": "Zone VI: North Saurashtra",
    "Narmada": "Zone II: South Gujarat",
    "Navsari": "Zone II: South Gujarat",
    "Panchmahal": "Zone III: Middle Gujarat",
    "Patan": "Zone IV: North Gujarat",
    "Porbandar": "Zone VII: South Saurashtra",
    "Rajkot": "Zone VI: North Saurashtra",
    "Sabarkantha": "Zone IV: North Gujarat",
    "Surat": "Zone II: South Gujarat",
    "Surendranagar": "Zone VI: North Saurashtra",
    "Tapi": "Zone I: South Gujarat (Heavy Rainfall & Hilly)",
    "Vadodara": "Zone III: Middle Gujarat",
    "Valsad": "Zone I: South Gujarat (Heavy Rainfall & Hilly)",
    "Vav-Tharad": "Zone V: North-West Arid Zone",
    # Special sub-regions for accurate agro-climatic demos
    "Bhal Belt (Dholka / Dhandhuka / Limbdi)": "Zone VIII: Bhal & Coastal Area",
    "Coastal Bharuch (Hansot / Vagra)": "Zone VIII: Bhal & Coastal Area",
    "West Patan (Radhanpur / Santalpur)": "Zone V: North-West Arid Zone",
}


# Best city names for OpenWeatherMap live queries
WEATHER_CITY_MAP = {
    "Aravalli": "Modasa",
    "Banaskantha": "Palanpur",
    "Bhal Belt (Dholka / Dhandhuka / Limbdi)": "Dholka",
    "Chhota Udepur": "Chhota Udaipur",
    "Coastal Bharuch (Hansot / Vagra)": "Bharuch",
    "Dang": "Ahwa",
    "Devbhumi Dwarka": "Dwarka",
    "Gir Somnath": "Veraval",
    "Kachchh": "Bhuj",
    "Kheda": "Nadiad",
    "Mahisagar": "Lunawada",
    "Narmada": "Rajpipla",
    "Panchmahal": "Godhra",
    "Sabarkantha": "Himmatnagar",
    "Tapi": "Vyara",
    "Vav-Tharad": "Tharad",
    "West Patan (Radhanpur / Santalpur)": "Radhanpur",
}


# CGWB 2025 Groundwater Extraction Assessment
GROUNDWATER_STATUS = {
    "Banaskantha": {
        "level": "Over-Exploited",
        "extraction_pct": "121.47%",
        "detail": "Dark Zone (8 of 14 undivided units over-exploited incl. Deesa, Palanpur, Dantiwada, Tharad).",
    },
    "Vav-Tharad": {
        "level": "Over-Exploited",
        "extraction_pct": "Part of 121.47% undivided Banaskantha",
        "detail": "Tharad unit is classified Over-Exploited (CGWB 2025, assessed pre-bifurcation).",
    },
    "Patan": {
        "level": "Over-Exploited",
        "extraction_pct": "118.57%",
        "detail": "Dark Zone (up from 101% in 2017). Avoid water-guzzling flood-irrigated crops.",
    },
    "West Patan (Radhanpur / Santalpur)": {
        "level": "Over-Exploited",
        "extraction_pct": "118.57% (Patan district)",
        "detail": "Dark Zone + arid salinity stress. Prioritize low-water hardy crops.",
    },
    "Gandhinagar": {
        "level": "Over-Exploited",
        "extraction_pct": "111.28%",
        "detail": "Dark Zone aquifer. Adopt drip irrigation and crop-water budgeting.",
    },
    "Mehsana": {
        "level": "Over-Exploited",
        "extraction_pct": "108.74%",
        "detail": "Dark Zone deep alluvial aquifer. Shift to micro-irrigated cash crops & spices.",
    },
    "Sabarkantha": {
        "level": "Semi-Critical",
        "extraction_pct": "75.0%",
        "detail": "Semi-Critical stress. Use GGRC drip irrigation for potato and vegetable belts.",
    },
    "Ahmedabad": {
        "level": "Semi-Critical",
        "extraction_pct": "72.74%",
        "detail": "Semi-Critical (Urban unit at 93.76% Critical). Conserve groundwater.",
    },
    "Devbhumi Dwarka": {
        "level": "Semi-Critical",
        "extraction_pct": "70.0%",
        "detail": "Semi-Critical + coastal salinity ingress risk.",
    },
    "Rajkot": {
        "level": "Stressed",
        "extraction_pct": "Half of units Over-Exploited",
        "detail": "Hard-rock aquifers recharge slowly; combine check-dams/SAUNI water with drip.",
    },
    "Amreli": {
        "level": "Semi-Critical",
        "extraction_pct": "Expanding stress",
        "detail": "Monitor borewell levels; prioritize drip for cotton and groundnut.",
    },
    "Vadodara": {
        "level": "Semi-Critical",
        "extraction_pct": "Expanding stress",
        "detail": "Semi-critical pressure rising in pockets.",
    },
    "Kheda": {
        "level": "Semi-Critical",
        "extraction_pct": "Expanding stress",
        "detail": "Rising extraction; avoid excess flood irrigation.",
    },
    "Tapi": {
        "level": "Semi-Critical",
        "extraction_pct": "Expanding stress",
        "detail": "Emerging stress despite higher rainfall; adopt water-efficient irrigation.",
    },
}

DEFAULT_GW_INFO = {
    "level": "Moderate / State Avg",
    "extraction_pct": "Gujarat Avg: 55.95%",
    "detail": "Always verify local taluka groundwater category; 92.5% of Gujarat extraction goes to irrigation.",
}


# Crop compatibility lists (lowercase for matching ML model outputs)
HIGH_WATER_CROPS = {"rice", "paddy", "sugarcane", "banana", "jute", "coffee"}
HUMID_OR_HILL_CROPS = {"coffee", "tea", "apple", "jute"}
DROUGHT_TOLERANT_KEYWORDS = (
    "bajra",
    "millet",
    "castor",
    "cumin",
    "guar",
    "date palm",
    "sesame",
    "sorghum",
    "groundnut",
    "pomegranate",
    "dill",
)
SALT_TOLERANT_KEYWORDS = (
    "bhalia",
    "g. cot. 23",
    "date palm",
    "salvadora",
    "dill",
    "castor",
    "sorghum",
    "bajra",
)
OILSEED_KEYWORDS = ("groundnut", "mustard", "sesame", "castor", "soybean")

# Maps common XGBoost dataset labels to Gujarat regional crop terms
ML_TO_REGIONAL_MATCH = {
    "cotton": ("cotton",),
    "rice": ("paddy", "rice"),
    "maize": ("maize",),
    "banana": ("banana",),
    "mango": ("mango",),
    "coconut": ("coconut",),
    "pomegranate": ("pomegranate",),
    "chickpea": ("pulses", "gram"),
    "pigeonpeas": ("pulses", "tur"),
    "mungbean": ("pulses",),
    "blackgram": ("pulses",),
    "lentil": ("pulses",),
    "mothbeans": ("pulses",),
}


def get_district_profile(district: str) -> dict:
    """Returns full agro-climatic zone, groundwater status, and weather query city."""
    zone_name = DISTRICT_TO_ZONE.get(district, "Zone VI: North Saurashtra")
    zone_data = AGRO_CLIMATIC_ZONES[zone_name]
    gw_info = GROUNDWATER_STATUS.get(district, DEFAULT_GW_INFO)
    weather_city = WEATHER_CITY_MAP.get(district, district)
    return {
        "district": district,
        "zone_name": zone_name,
        "weather_city": weather_city,
        "groundwater": gw_info,
        **zone_data,
    }


def evaluate_soil_and_water_risks(
    district: str,
    ph: float,
    ec: float,
    rainfall: float,
    temp: float = 28.0,
    ml_crop: str = "",
) -> dict:
    """Evaluates Soil Health Card, salinity, aquifer stress, and ML-vs-Region fit."""
    profile = get_district_profile(district)
    gw = profile["groundwater"]
    zone_name = profile["zone_name"]
    sig_crops_lower = " | ".join(c.lower() for c in profile["signature_crops"])

    water_alerts = []
    salinity_alerts = []
    micronutrient_alerts = []
    ml_warnings = []
    variety_suggestions = []

    # 1. Groundwater Dark Zone / Stress Alerts
    if gw["level"] == "Over-Exploited":
        water_alerts.append(
            f"Dark Zone Alert ({district} — {gw['extraction_pct']}): "
            f"{gw['detail']} Use GGRC micro-irrigation (up to 70-80% water savings; "
            f"subsidies up to 80% for small/marginal dark-zone farmers, 90% for SC/ST)."
        )
    elif gw["level"] in ("Semi-Critical", "Stressed"):
        water_alerts.append(
            f"Groundwater {gw['level']} ({district} — {gw['extraction_pct']}): "
            f"{gw['detail']}"
        )

    # 2. Salinity (EC) & Sodicity Checks
    if ec > 4.0:
        salinity_alerts.append(
            f"Saline Soil Detected (EC = {ec:.1f} dS/m > 4.0 threshold): "
            f"Gujarat holds ~33% (2.22 Mha) of India's salt-affected land. "
            f"Use subsurface drainage/bunded leaching (and gypsum if sodic, ESP > 15 / pH > 8.5)."
        )
        variety_suggestions.extend([
            "G. Cot. 23 Desi Cotton (yields 1.7-1.82 t/ha even at EC 9.4-10.2 dS/m)",
            "KRL 210 / KRL 19 Salt-Tolerant Wheat (yields 3.60-3.95 t/ha at EC 5.9-7.2 dS/m)",
            "Bhalia Durum Wheat (GW-1) for bunded rainfed saline black soils",
        ])
    elif ec >= 2.0:
        salinity_alerts.append(
            f"Moderate Salinity Caution (EC = {ec:.1f} dS/m): Monitor salt build-up, "
            f"especially under drip or coastal irrigation."
        )

    # 3. Soil pH & Gujarat Micronutrient Warnings
    if ph > 7.5:
        micronutrient_alerts.append(
            f"Alkaline Soil (pH = {ph:.1f}): High pH (common in calcareous Saurashtra & "
            f"North Gujarat soils) locks Iron (Fe) into unavailable forms — 23.9% of Gujarat "
            f"soils test Fe-deficient. Consider 1%-2% ferrous sulphate foliar spray + organic FYM."
        )
    elif ph < 6.5:
        micronutrient_alerts.append(
            f"Acidic Soil (pH = {ph:.1f}): Watch out for nutrient leaching and phosphorus "
            f"fixation (typical in heavy-rainfall lateritic pockets like Dang/Valsad)."
        )

    # Sulphur & Organic Carbon general Gujarat alerts
    if any(k in sig_crops_lower for k in OILSEED_KEYWORDS):
        micronutrient_alerts.append(
            "Sulphur (S) Priority: 79.2% of Gujarat sampled soils are S-deficient — "
            "essential for oilseeds (Groundnut, Mustard, Sesame). Balance N:P:K (Gujarat avg 14.7:4.6:1 vs ideal 4:2:1)."
        )
    micronutrient_alerts.append(
        "Soil Organic Carbon (SOC): ~33% of Gujarat SHC samples (2024-25) are low in SOC (<0.5%). "
        "Add FYM / compost / green manure alongside Soil Health Card-guided doses."
    )

    # 4. Sanity-check XGBoost ML prediction against Gujarat geography & water
    crop_low = ml_crop.strip().lower()
    if crop_low:
        if crop_low in HIGH_WATER_CROPS and (
            gw["level"] == "Over-Exploited" or rainfall < 650
        ):
            ml_warnings.append(
                f"Mismatch Alert: ML model suggested '{ml_crop.title()}', which needs high water, "
                f"but {district} has groundwater '{gw['level']}' and rainfall {rainfall:.0f} mm. "
                f"Prefer regional drought-hardy crops instead!"
            )

        if crop_low in HUMID_OR_HILL_CROPS and zone_name not in (
            "Zone I: South Gujarat (Heavy Rainfall & Hilly)",
        ):
            ml_warnings.append(
                f"Climate Bias Alert: '{ml_crop.title()}' is typical of humid hills/high-rainfall "
                f"belts in the generic Kaggle dataset — NOT suited for {zone_name}."
            )

        # Check if ML crop matches zone's regional signature crops
        match_terms = ML_TO_REGIONAL_MATCH.get(crop_low, (crop_low,))
        is_regional_match = any(t in sig_crops_lower for t in match_terms)
        if not is_regional_match and not ml_warnings:
            ml_warnings.append(
                f"Note: '{ml_crop.title()}' is not a flagship crop of {zone_name}. "
                f"Cross-check local APMC demand and check the Zone-Matched Regional Suggestions below."
            )

    # 5. Re-rank regional signature crops for current rainfall, temp & salinity
    ranked_regional = []
    for crop in profile["signature_crops"]:
        c_low = crop.lower()
        score = 1
        reasons = ["Zone signature crop"]

        if ec > 4.0 and any(k in c_low for k in SALT_TOLERANT_KEYWORDS):
            score += 3
            reasons.append("salt-tolerant")
        if (rainfall < 550 or temp >= 32) and any(k in c_low for k in DROUGHT_TOLERANT_KEYWORDS):
            score += 2
            reasons.append("heat & drought hardy")
        if gw["level"] == "Over-Exploited" and any(
            k in c_low for k in ("bajra", "castor", "cumin", "fennel", "isabgol", "mustard", "guar", "pomegranate")
        ):
            score += 2
            reasons.append("low-water fit for Dark Zone")
        if gw["level"] == "Over-Exploited" and c_low in ("sugarcane", "paddy (rice)"):
            score -= 2
            reasons.append("high water demand — avoid in Dark Zone")

        ranked_regional.append((crop, score, ", ".join(reasons)))

    ranked_regional.sort(key=lambda x: x[1], reverse=True)

    return {
        "profile": profile,
        "water_alerts": water_alerts,
        "salinity_alerts": salinity_alerts,
        "micronutrient_alerts": micronutrient_alerts,
        "ml_warnings": ml_warnings,
        "variety_suggestions": variety_suggestions,
        "ranked_regional_crops": ranked_regional,
    }


def get_all_districts() -> list:
    """Sorted list of Gujarat districts & key sub-regions for dropdowns."""
    return sorted(DISTRICT_TO_ZONE.keys())


if __name__ == "__main__":
    print("=== Test 1: Vav-Tharad (Arid + High Temp + Dark Zone) ===")
    res1 = evaluate_soil_and_water_risks(
        "Vav-Tharad", ph=8.1, ec=4.5, rainfall=350, temp=38, ml_crop="coffee"
    )
    print("Zone:", res1["profile"]["zone_name"])
    print("Water Alert:", res1["water_alerts"][0])
    print("ML Warning:", res1["ml_warnings"][0])
    print("Top Regional Crops:", [c[0] for c in res1["ranked_regional_crops"][:4]])

    print("\n=== Test 2: Rajkot (Saurashtra Calcareous Black Soil) ===")
    res2 = evaluate_soil_and_water_risks(
        "Rajkot", ph=7.8, ec=1.2, rainfall=550, temp=33, ml_crop="rice"
    )
    print("Zone:", res2["profile"]["zone_name"])
    print("ML Warning:", res2["ml_warnings"][0])
    print("Top Regional Crops:", [c[0] for c in res2["ranked_regional_crops"][:4]])

    print("\n=== Test 3: Bhal Belt (Saline Coastal) ===")
    res3 = evaluate_soil_and_water_risks(
        "Bhal Belt (Dholka / Dhandhuka / Limbdi)", ph=8.3, ec=6.8, rainfall=700, temp=30, ml_crop="apple"
    )
    print("Zone:", res3["profile"]["zone_name"])
    print("Salinity Varieties:", res3["variety_suggestions"][:2])
    print("Top Regional Crops:", [c[0] for c in res3["ranked_regional_crops"][:4]])
