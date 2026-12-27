import hashlib
import html
import json
import os
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from i18n import (
    CLIMATE_LABELS,
    CROP_LABELS,
    DISTRICT_LABELS,
    DRIP_CROP_LABELS,
    FERT_LABELS,
    GEO_LABELS,
    GW_ENTITY_LABELS,
    GW_STATUS_LABELS,
    LANG_TO_RAG,
    NUTRIENT_LABELS,
    SEASON_LABELS,
    UI_TEXT,
    ZONE_CODE_LABELS,
    ZONE_LABELS,
    localize_disease_label,
    localize_supported_crops,
    translate_val,
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_PATH = BASE_DIR / "data" / "processed" / "gujarat_apy_master_clean.csv"
CSV_DIR = BASE_DIR / "data" / "reference_tables"


INDIC_FONT = "Nirmala UI, Noto Sans Gujarati, Noto Sans Devanagari, Inter, sans-serif"

st.set_page_config(
    page_title="SmartAgri AI — Gujarat",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Gujarati:wght@400;500;600;700&family=Noto+Sans+Devanagari:wght@400;500;600;700&display=swap');

:root {
    --bg: #f6f8f4;
    --card: #ffffff;
    --primary: #14532d;
    --primary-light: #e7f3ea;
    --text: #18221b;
    --muted: #4b5d50;
    --border: #d8e2d8;
    --danger-bg: #fef2f2;
    --danger-bd: #fca5a5;
    --danger-tx: #991b1b;
    --warn-bg: #fffbeb;
    --warn-bd: #fcd34d;
    --warn-tx: #92400e;
}

html, body, [class*="css"], .stApp, .stMarkdown, button, input, select, textarea, label, [data-baseweb="select"] {
    font-family: 'Noto Sans Gujarati', 'Noto Sans Devanagari', 'Nirmala UI', 'Inter', sans-serif !important;
    line-height: 1.62 !important;
}

.stApp { background: var(--bg); color: var(--text); }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

.block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1280px !important;
}

section[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid var(--border);
}

.hero-banner {
    background: linear-gradient(135deg, #14532d 0%, #166534 55%, #1e7a42 100%);
    border-radius: 18px;
    padding: 24px 30px;
    color: #ffffff;
    margin-bottom: 18px;
    box-shadow: 0 8px 24px rgba(20, 83, 45, 0.14);
}
.hero-eyebrow { font-size: 0.78rem; font-weight: 600; letter-spacing: 0.08em; color: #bbf7d0; margin-bottom: 6px; }
.hero-title { font-size: 1.85rem; font-weight: 700; line-height: 1.5; margin: 0 0 6px 0; }
.hero-sub { font-size: 0.96rem; color: #ecfdf5; margin: 0; line-height: 1.65; }

.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background: #edf3ed;
    padding: 8px;
    border-radius: 14px;
    border: 1px solid var(--border);
    overflow-x: auto;
}
.stTabs [data-baseweb="tab"] {
    height: auto !important;
    min-height: 48px !important;
    padding: 10px 18px !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.94rem !important;
    line-height: 1.7 !important;
    color: var(--primary) !important;
    background: transparent !important;
    overflow: visible !important;
}
.stTabs [data-baseweb="tab"] p {
    line-height: 1.7 !important;
    padding-top: 2px !important;
    padding-bottom: 2px !important;
    overflow: visible !important;
}
.stTabs [aria-selected="true"] {
    background: #ffffff !important;
    color: var(--primary) !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
}

.section-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--primary);
    margin: 18px 0 10px 0;
    line-height: 1.7;
    padding: 2px 0;
}

.chart-title {
    font-size: 1.0rem;
    font-weight: 700;
    color: #18221b;
    margin: 12px 0 6px 2px;
    line-height: 1.75;
    padding: 4px 0;
    overflow: visible;
}

.kpi-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 18px;
    height: 100%;
    box-shadow: 0 2px 6px rgba(0,0,0,0.03);
}
.kpi-label { font-size: 0.84rem; color: var(--muted); font-weight: 600; line-height: 1.6; margin-bottom: 6px; }
.kpi-value { font-size: 1.3rem; font-weight: 700; color: var(--primary); line-height: 1.55; padding: 2px 0; }
.kpi-sub { font-size: 0.82rem; color: var(--muted); margin-top: 4px; line-height: 1.6; }

.crop-card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 16px 20px;
    margin-bottom: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.03);
}
.crop-card-top { display: flex; align-items: center; gap: 12px; margin-bottom: 8px; }
.rank-badge {
    display: inline-flex; align-items: center; justify-content: center;
    width: 30px; height: 30px; border-radius: 8px;
    background: var(--primary); color: #fff; font-weight: 700; font-size: 0.9rem; flex-shrink: 0;
}
.crop-name { font-size: 1.12rem; font-weight: 700; color: #18221b; line-height: 1.65; }
.crop-metrics { font-size: 0.92rem; color: #2f3e34; line-height: 1.85; }
.pill-pos { display: inline-block; background: #dcfce7; color: #166534; border: 1px solid #86efac; border-radius: 999px; padding: 2px 10px; font-size: 0.82rem; font-weight: 700; }
.pill-neg { display: inline-block; background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; border-radius: 999px; padding: 2px 10px; font-size: 0.82rem; font-weight: 700; }

.alert-box { border-radius: 12px; padding: 13px 16px; margin: 8px 0; font-size: 0.92rem; line-height: 1.72; }
.alert-danger { background: var(--danger-bg); border: 1px solid var(--danger-bd); color: var(--danger-tx); }
.alert-warn { background: var(--warn-bg); border: 1px solid var(--warn-bd); color: var(--warn-tx); }
.alert-info { background: var(--primary-light); border: 1px solid #b6dfc0; color: var(--primary); }

.prob-row {
    background: #ffffff; border: 1px solid var(--border);
    border-radius: 12px; padding: 12px 16px; margin-bottom: 10px;
}
.prob-header {
    display: flex; justify-content: space-between; align-items: center; gap: 12px;
    font-size: 0.96rem; font-weight: 600; line-height: 1.68; margin-bottom: 6px;
}
.prob-track { width: 100%; height: 10px; background: #e5ece6; border-radius: 999px; overflow: hidden; }
.prob-fill { height: 100%; border-radius: 999px; }

.upload-empty {
    background: #ffffff; border: 2px dashed #b9ceb9; border-radius: 16px;
    padding: 36px 24px; text-align: center; margin-top: 12px;
}
.upload-empty-title { font-size: 1.08rem; font-weight: 700; color: var(--primary); line-height: 1.68; margin-bottom: 6px; }
.upload-empty-sub { font-size: 0.92rem; color: var(--muted); line-height: 1.68; }

.ai-vision-card {
    background: #f0fdf4; border: 1px solid #86efac; border-radius: 14px;
    padding: 18px 22px; margin: 10px 0 18px 0; line-height: 1.75;
}
</style>
""",
    unsafe_allow_html=True,
)


def _altair_theme(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure(
            padding={"top": 14, "left": 14, "right": 18, "bottom": 16},
            font=INDIC_FONT,
        )
        .configure_axis(
            labelFont=INDIC_FONT,
            titleFont=INDIC_FONT,
            labelFontSize=12.5,
            titleFontSize=13,
            labelLimit=320,
            titlePadding=12,
            labelPadding=8,
            gridColor="#e5ebe5",
        )
        .configure_legend(
            labelFont=INDIC_FONT,
            titleFont=INDIC_FONT,
            labelFontSize=12.5,
            labelLimit=280,
        )
        .configure_view(stroke=None)
    )


@st.cache_data
def load_apy_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_crop_model():
    bundle = joblib.load(MODELS_DIR / 
    "gujarat_yield_model.joblib")
    if isinstance(bundle, dict):
        model = bundle.get("model") or bundle.get("pipeline")
        fcols = bundle.get("feature_cols") or bundle.get("features")
    else:
        model = bundle
        fcols = None
    if fcols is None and hasattr(model, "feature_names_in_"):
        fcols = list(model.feature_names_in_)
    return model, fcols


@st.cache_resource

def load_disease_model():
    import tensorflow as tf

    model_path = MODELS_DIR / "plant_disease_model.h5"
    classes_path = MODELS_DIR / "class_names.json"
    if not model_path.exists() or not classes_path.exists():
        return None, None, False
    model = tf.keras.models.load_model(str(model_path), compile=False)
    with open(classes_path, "r", encoding="utf-8") as f:
        raw_classes = json.load(f)
    if isinstance(raw_classes, dict):
        try:
            classes = [k for k, _ in sorted(raw_classes.items(), key=lambda kv: int(kv[1]))]
        except ValueError:
            classes = [v for _, v in sorted(raw_classes.items(), key=lambda kv: int(kv[0]))]
    else:
        classes = list(raw_classes)

    has_internal_rescaling = any(
        "rescaling" in lyr.name.lower() or "normalization" in lyr.name.lower()
        for lyr in model.layers
    )
    return model, classes, has_internal_rescaling



@st.cache_data
def load_ref_csv(filename: str) -> pd.DataFrame:
    path = CSV_DIR / filename
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def compute_gradcam(model, img_batch: np.ndarray, class_idx: int):
    import tensorflow as tf

    last_conv = None
    for layer in reversed(model.layers):
        out_shape = getattr(layer, "output", None)
        if out_shape is not None and len(out_shape.shape) == 4:
            last_conv = layer.name
            break
    if last_conv is None:
        return None
    try:
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv).output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_out, preds = grad_model(tf.cast(img_batch, tf.float32), training=False)
            loss = preds[:, class_idx]
        grads = tape.gradient(loss, conv_out)
        if grads is None:
            return None
        pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = conv_out[0] @ pooled[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0)
        denom = tf.math.reduce_max(heatmap) + 1e-8
        return (heatmap / denom).numpy()
    except Exception:
        return None


def overlay_gradcam(pil_img: Image.Image, heatmap: np.ndarray, alpha: float = 0.42) -> Image.Image:
    import matplotlib.cm as cm

    base = np.array(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    hm_resized = np.array(
        Image.fromarray(np.uint8(np.clip(heatmap, 0, 1) * 255)).resize(pil_img.size, Image.BILINEAR),
        dtype=np.float32,
    ) / 255.0
    colored = cm.jet(hm_resized)[..., :3]
    blended = np.clip((1.0 - alpha) * base + alpha * colored, 0.0, 1.0)
    return Image.fromarray(np.uint8(blended * 255))


def _crop_recommendation_score(row: pd.Series, rain_mm: float, gw_pct: float, soil_ec: float) -> float:
    hist_y = max(float(row["hist_mean_y"]), 0.01)
    pred_y = float(row["pred_yield"])
    ratio = np.clip(pred_y / hist_y, 0.4, 1.5)
    ratio_score = (ratio - 0.4) / 1.1 * 40.0
    area_score = np.clip(np.log1p(max(float(row["hist_area"]), 0.0)) / 12.0, 0.0, 1.0) * 30.0

    high_water_crops = {"Sugarcane", "Rice", "Banana"}
    saline_tolerant = {"Cotton(lint)", "Wheat", "Bajra", "Castor seed", "Guar seed", "Rapeseed & Mustard"}
    water_score = 30.0
    if gw_pct >= 90 and row["crop"] in high_water_crops:
        water_score -= 18.0
    elif gw_pct >= 100 and row["crop"] not in high_water_crops:
        water_score += 2.0
    if soil_ec >= 4.0:
        water_score += 4.0 if row["crop"] in saline_tolerant else -10.0
    if rain_mm < 550 and row["crop"] in high_water_crops:
        water_score -= 8.0
    return float(np.clip(ratio_score + area_score + water_score, 0, 100))


# --- Sidebar ---
with st.sidebar:
    lang = st.selectbox("Language / ભાષા / भाषा", ["ગુજરાતી", "English", "हिंदी"], index=0)
    t = UI_TEXT[lang]
    rag_lang = LANG_TO_RAG[lang]
    st.markdown(f"**{t['sidebar_sub']}**")
    st.markdown("---")
    st.markdown(f"### {t['sidebar_guide_title']}")
    st.markdown(t["sidebar_guide_body"])
    st.markdown("---")
    if os.getenv("GEMINI_API_KEY", "").strip():
        st.caption("Gemini AI: Connected")
    else:
        st.caption("Gemini AI: Add GEMINI_API_KEY in .env")

# --- Hero Header ---
st.markdown(
    f"""
<div class="hero-banner">
  <div class="hero-eyebrow">{html.escape(t['hero_eyebrow'])}</div>
  <div class="hero-title">{html.escape(t['hero_title'])}</div>
  <div class="hero-sub">{html.escape(t['hero_sub'])}</div>
</div>
""",
    unsafe_allow_html=True,
)

tab_yield, tab_disease, tab_chat, tab_insights = st.tabs(
    [t["tab_yield"], t["tab_disease"], t["tab_chat"], t["tab_insights"]]
)

st.session_state.setdefault("chat_history", [])
st.session_state.setdefault("pending_chat_q", None)
st.session_state.setdefault("ai_vision_cache", {})

apy_df = load_apy_data()
yield_model, feature_cols = load_crop_model()

# =========================================================================
# TAB 1: CROP & YIELD PLANNER
# =========================================================================
with tab_yield:
    st.markdown(f'<div class="section-title">{html.escape(t["t1_step1"])}</div>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns([1.4, 1.1, 0.9, 1.4])
    districts = sorted(apy_df["district"].unique().tolist())
    with c1:
        default_dist_idx = districts.index("Banaskantha") if "Banaskantha" in districts else 0
        sel_dist = st.selectbox(
            t["district"],
            districts,
            index=default_dist_idx,
            format_func=lambda d: translate_val(DISTRICT_LABELS, d, lang),
            key="t1_dist",
        )
    seasons_avail = sorted(apy_df[apy_df["district"] == sel_dist]["season"].unique().tolist())
    with c2:
        sel_season = st.selectbox(
            t["season"],
            seasons_avail,
            index=0,
            format_func=lambda s: translate_val(SEASON_LABELS, s, lang),
            key="t1_season",
        )
    with c3:
        sel_year = st.selectbox(t["target_year"], [2024, 2025, 2026, 2027], index=2, key="t1_year")
    with c4:
        rank_mode = st.radio(t["rank_by"], [t["rank_balanced"], t["rank_yield"]], horizontal=False, key="t1_rank")

    with st.expander(t["soil_expander"]):
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            soil_ec = st.number_input(t["soil_ec"], min_value=0.0, max_value=20.0, value=1.2, step=0.2)
        with sc2:
            soil_ph = st.number_input(t["soil_ph"], min_value=4.0, max_value=10.5, value=7.4, step=0.1)
        with sc3:
            include_minor = st.checkbox(t["include_minor"], value=False)

    if sel_dist == "Banaskantha":
        st.markdown(f'<div class="alert-box alert-info">{html.escape(t["banaskantha_note"])}</div>', unsafe_allow_html=True)

    dist_df = apy_df[(apy_df["district"] == sel_dist) & (apy_df["season"] == sel_season)].copy()
    if dist_df.empty:
        st.warning("No records found for this district and season.")
    else:
        meta = dist_df.iloc[-1]
        zone_code_disp = translate_val(ZONE_CODE_LABELS, meta["zone_code"], lang)
        zone_name_disp = translate_val(ZONE_LABELS, meta["zone_name"], lang)
        clim_disp = translate_val(CLIMATE_LABELS, meta["climate_type"], lang)
        gw_status_disp = translate_val(GW_STATUS_LABELS, meta["gw_status"], lang)
        gw_pct = float(meta["gw_extraction_pct"])
        rain_mm = float(meta["rainfall_mid_mm"])
        fn_disp = translate_val(FERT_LABELS, meta["fertility_n"], lang)
        fp_disp = translate_val(FERT_LABELS, meta["fertility_p"], lang)
        fk_disp = translate_val(FERT_LABELS, meta["fertility_k"], lang)
        dist_disp = translate_val(DISTRICT_LABELS, sel_dist, lang)
        season_disp = translate_val(SEASON_LABELS, sel_season, lang)

        cand_rows = []
        for crop_name, g in dist_df.groupby("crop"):
            avg_area = float(g["area_ha"].mean())
            if not include_minor and avg_area < 25:
                continue
            g_sorted = g.sort_values("year_start")
            last_row = g_sorted.iloc[-1]
            pred_input = {col: last_row[col] for col in feature_cols if col in last_row.index}
            if "year_start" in feature_cols:
                pred_input["year_start"] = sel_year
            if "lag_1_yield" in feature_cols:
                pred_input["lag_1_yield"] = float(g_sorted["yield_t_ha"].iloc[-1])
            if "roll_3_yield" in feature_cols:
                pred_input["roll_3_yield"] = float(g_sorted["yield_t_ha"].tail(3).mean())
            cand_rows.append(
                {
                    "crop": crop_name,
                    "crop_disp": translate_val(CROP_LABELS, crop_name, lang),
                    "hist_mean_y": float(g_sorted["yield_t_ha"].mean()),
                    "hist_area": avg_area,
                    "input": pred_input,
                }
            )

        if not cand_rows:
            st.warning("No crops matched the area threshold. Enable 'Include minor crops'.")
        else:
            X_pred = pd.DataFrame([r["input"] for r in cand_rows])[feature_cols]
            preds = yield_model.predict(X_pred)
            res_df = pd.DataFrame(
                [
                    {
                        "crop": r["crop"],
                        "crop_disp": r["crop_disp"],
                        "pred_yield": max(float(p), 0.0),
                        "hist_mean_y": r["hist_mean_y"],
                        "hist_area": r["hist_area"],
                    }
                    for r, p in zip(cand_rows, preds)
                ]
            )
            res_df["delta_pct"] = np.where(
                res_df["hist_mean_y"] > 0,
                (res_df["pred_yield"] - res_df["hist_mean_y"]) / res_df["hist_mean_y"] * 100.0,
                0.0,
            )
            res_df["score"] = res_df.apply(
                lambda r: _crop_recommendation_score(r, rain_mm, gw_pct, soil_ec), axis=1
            )
            sort_col = "score" if rank_mode == t["rank_balanced"] else "pred_yield"
            res_df = res_df.sort_values(sort_col, ascending=False).reset_index(drop=True)

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.markdown(
                    f"""<div class="kpi-card">
                    <div class="kpi-label">{html.escape(t['kpi_zone'])}</div>
                    <div class="kpi-value">{html.escape(zone_code_disp)}</div>
                    <div class="kpi-sub">{html.escape(zone_name_disp)}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f"""<div class="kpi-card">
                    <div class="kpi-label">{html.escape(t['kpi_rain'])}</div>
                    <div class="kpi-value">{rain_mm:,.0f} {html.escape(t['unit_mm'])}</div>
                    <div class="kpi-sub">{html.escape(clim_disp)}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with k3:
                st.markdown(
                    f"""<div class="kpi-card">
                    <div class="kpi-label">{html.escape(t['kpi_gw'])}</div>
                    <div class="kpi-value">{gw_pct:.1f}%</div>
                    <div class="kpi-sub">{html.escape(gw_status_disp)}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with k4:
                st.markdown(
                    f"""<div class="kpi-card">
                    <div class="kpi-label">{html.escape(t['kpi_npk'])}</div>
                    <div class="kpi-value">{html.escape(fn_disp)} / {html.escape(fp_disp)} / {html.escape(fk_disp)}</div>
                    <div class="kpi-sub">{len(res_df)} {html.escape(t['crops_evaluated'])}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            if gw_pct >= 100:
                msg = t["alert_gw_oe"].format(dist=dist_disp, pct=gw_pct)
                st.markdown(f'<div class="alert-box alert-danger">⚠️ {html.escape(msg)}</div>', unsafe_allow_html=True)
            elif gw_pct >= 70:
                msg = t["alert_gw_watch"].format(dist=dist_disp, pct=gw_pct)
                st.markdown(f'<div class="alert-box alert-warn">⚠️ {html.escape(msg)}</div>', unsafe_allow_html=True)
            if soil_ec >= 4.0:
                st.markdown(f'<div class="alert-box alert-warn">🧂 {html.escape(t["alert_salinity"].format(ec=soil_ec))}</div>', unsafe_allow_html=True)
            if soil_ph >= 8.2:
                st.markdown(f'<div class="alert-box alert-warn">🧪 {html.escape(t["alert_alkaline"].format(ph=soil_ph))}</div>', unsafe_allow_html=True)

            st.markdown(
                f'<div class="section-title">{html.escape(t["t1_step2"].format(dist=dist_disp, season=season_disp, year=sel_year))}</div>',
                unsafe_allow_html=True,
            )
            for rank_i, row in res_df.head(5).iterrows():
                pill_cls = "pill-pos" if row["delta_pct"] >= 0 else "pill-neg"
                sign = "+" if row["delta_pct"] >= 0 else ""
                st.markdown(
                    f"""<div class="crop-card">
                    <div class="crop-card-top">
                      <span class="rank-badge">{rank_i + 1}</span>
                      <span class="crop-name">{html.escape(row['crop_disp'])}</span>
                    </div>
                    <div class="crop-metrics">
                      {html.escape(t['pred_yield'])}: <b>{row['pred_yield']:.2f} {html.escape(t['unit_t_ha'])}</b> &nbsp;&nbsp;|&nbsp;&nbsp;
                      {html.escape(t['hist_avg'])}: <b>{row['hist_mean_y']:.2f} {html.escape(t['unit_t_ha'])}</b><br/>
                      {html.escape(t['change'])}: <span class="{pill_cls}">{sign}{row['delta_pct']:.1f}%</span> &nbsp;&nbsp;|&nbsp;&nbsp;
                      {html.escape(t['suitability'])}: <b>{row['score']:.0f}/100</b>
                    </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            top8 = res_df.head(8).copy()
            melt_df = top8.melt(
                id_vars=["crop_disp"],
                value_vars=["pred_yield", "hist_mean_y"],
                var_name="metric",
                value_name="yield_val",
            )
            melt_df["series"] = melt_df["metric"].map({"pred_yield": t["pred_yield"], "hist_mean_y": t["hist_avg"]})
            st.markdown(f'<div class="chart-title">{html.escape(t["chart_top_crops"])}</div>', unsafe_allow_html=True)
            crop_chart = (
                alt.Chart(melt_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("crop_disp:N", title=None, sort=top8["crop_disp"].tolist(), axis=alt.Axis(labelAngle=-20)),
                    xOffset="series:N",
                    y=alt.Y("yield_val:Q", title=t["axis_yield"]),
                    color=alt.Color(
                        "series:N",
                        title=None,
                        scale=alt.Scale(domain=[t["pred_yield"], t["hist_avg"]], range=["#166534", "#9ca3af"]),
                        legend=alt.Legend(orient="top"),
                    ),
                    tooltip=[
                        alt.Tooltip("crop_disp:N", title=t["col_crop"]),
                        alt.Tooltip("series:N", title=""),
                        alt.Tooltip("yield_val:Q", title=t["axis_yield"], format=".2f"),
                    ],
                )
                .properties(height=340)
            )
            st.altair_chart(_altair_theme(crop_chart), use_container_width=True)

            st.markdown(f'<div class="section-title">{html.escape(t["t1_step3"])}</div>', unsafe_allow_html=True)
            sel_crop = st.selectbox(
                t["select_crop_trend"],
                res_df["crop"].tolist(),
                format_func=lambda c: translate_val(CROP_LABELS, c, lang),
                key="t1_trend_crop",
            )
            sel_crop_disp = translate_val(CROP_LABELS, sel_crop, lang)
            hist_crop_df = dist_df[dist_df["crop"] == sel_crop].sort_values("year_start").copy()
            st.markdown(
                f'<div class="chart-title">{html.escape(sel_crop_disp)} — {html.escape(dist_disp)} ({html.escape(season_disp)})</div>',
                unsafe_allow_html=True,
            )
            hist_chart = (
                alt.Chart(hist_crop_df)
                .mark_line(point=True, strokeWidth=3, color="#166534")
                .encode(
                    x=alt.X("year_start:O", title=t["axis_year"]),
                    y=alt.Y("yield_t_ha:Q", title=t["axis_yield"]),
                    tooltip=[
                        alt.Tooltip("year_start:O", title=t["axis_year"]),
                        alt.Tooltip("yield_t_ha:Q", title=t["axis_yield"], format=".2f"),
                        alt.Tooltip("area_ha:Q", title=t["col_area"], format=",.0f"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(_altair_theme(hist_chart), use_container_width=True)

            if st.button(t["ask_crop_btn"].format(crop=sel_crop_disp), key="t1_ask_btn"):
                with st.spinner("..."):
                    try:
                        from rag.query_rag import ask_agri_rag

                        q_text = f"Practical agronomy tips, fertilization, irrigation, and yield improvement advice for {sel_crop} in {sel_dist} district ({sel_season} season), Gujarat."
                        out = ask_agri_rag(q_text, language=rag_lang, district=sel_dist)
                        st.markdown(out["answer"])
                        if out["sources"]:
                            with st.expander(t["view_sources"]):
                                for i, s in enumerate(out["sources"], 1):
                                    st.markdown(f"**[{i}] {s['source']} ({s['location']})** — score {s['score']}")
                                    st.caption(s["text"])
                    except Exception as e:
                        st.error(f"Advisory error: {e}")

            with st.expander(t["view_all_crops"]):
                tbl = res_df[["crop_disp", "pred_yield", "hist_mean_y", "delta_pct", "hist_area", "score"]].copy()
                tbl.columns = [t["col_crop"], t["col_pred"], t["col_hist"], t["col_delta"], t["col_area"], t["col_score"]]
                tbl[t["col_pred"]] = tbl[t["col_pred"]].round(2)
                tbl[t["col_hist"]] = tbl[t["col_hist"]].round(2)
                tbl[t["col_delta"]] = tbl[t["col_delta"]].round(1)
                tbl[t["col_area"]] = tbl[t["col_area"]].round(0).astype(int)
                tbl[t["col_score"]] = tbl[t["col_score"]].round(0).astype(int)
                st.dataframe(tbl, use_container_width=True, hide_index=True)

# =========================================================================
# TAB 2: LEAF DISEASE DOCTOR (DUAL ENGINE: GEMINI VISION + LOCAL CNN)
# =========================================================================
with tab_disease:
    st.markdown(f'<div class="section-title">{html.escape(t["t2_title"])}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="alert-box alert-info">ℹ️ {html.escape(t["supported_note"].format(crops=localize_supported_crops(lang)))}</div>',
        unsafe_allow_html=True,
    )

    u_col, d_col = st.columns([2, 1])
    with u_col:
        uploaded = st.file_uploader(t["upload_label"], type=["jpg", "jpeg", "png"], key="leaf_uploader")
    with d_col:
        dist_options = ["All"] + sorted(apy_df["district"].unique().tolist())
        sel_leaf_dist = st.selectbox(
            t["dist_context"],
            dist_options,
            format_func=lambda d: t["all_gujarat"] if d == "All" else translate_val(DISTRICT_LABELS, d, lang),
            key="leaf_dist",
        )

    d_model, d_classes, has_rescaling = load_disease_model()
    with st.expander(t["adv_vision_opt"]):
        norm_opts = ["Auto (recommended)", "Raw [0..255]", "Rescale [0..1]", "MobileNetV2 [-1..1]"]
        norm_mode = st.selectbox(t["norm_label"], norm_opts, index=0)
        st.caption(f"Local model internal rescaling layer detected: {'Yes' if has_rescaling else 'No'}")

    if uploaded is None:
        st.markdown(
            f"""<div class="upload-empty">
            <div class="upload-empty-title">🍃 {html.escape(t['upload_placeholder_title'])}</div>
            <div class="upload-empty-sub">{html.escape(t['upload_placeholder_sub'])}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    else:
        img_hash = hashlib.md5(uploaded.getvalue()).hexdigest()
        pil_img = Image.open(uploaded).convert("RGB")

        # --- PRIMARY ENGINE: Gemini Multimodal Vision (ALL Crops!) ---
        st.markdown(f'<div class="section-title">{html.escape(t["ai_vision_title"])}</div>', unsafe_allow_html=True)
        cache_key = f"{img_hash}_{lang}_{sel_leaf_dist}"
        if st.button(f"🔍 {t['ai_vision_btn']}", type="primary", key="btn_gemini_vision"):
            with st.spinner(t["ai_vision_spinner"]):
                try:
                    from rag.query_rag import analyze_leaf_with_gemini_vision

                    dist_arg = None if sel_leaf_dist == "All" else sel_leaf_dist
                    st.session_state["ai_vision_cache"][cache_key] = analyze_leaf_with_gemini_vision(
                        pil_img, language=rag_lang, district=dist_arg
                    )
                except Exception as e:
                    st.error(f"AI Vision error: {e}")

        if cache_key in st.session_state["ai_vision_cache"]:
            st.markdown('<div class="ai-vision-card">', unsafe_allow_html=True)
            st.markdown(st.session_state["ai_vision_cache"][cache_key])
            st.markdown("</div>", unsafe_allow_html=True)

        # --- SECONDARY ENGINE: Local PlantVillage CNN + Grad-CAM ---
        st.markdown(f'<div class="section-title">{html.escape(t["local_cnn_heading"])}</div>', unsafe_allow_html=True)
        if d_model is None or not d_classes:
            st.warning("Local model file (models/PLant_disease_model.h5 or models/class_names.json) not found.")


        else:
            in_shape = d_model.input_shape
            img_h, img_w = int(in_shape[1] or 224), int(in_shape[2] or 224)
            arr = np.array(pil_img.resize((img_w, img_h)), dtype=np.float32)

            if norm_mode == "Auto (recommended)":
                x_in = arr if has_rescaling else (arr / 255.0)
            elif norm_mode == "Raw [0..255]":
                x_in = arr
            elif norm_mode == "Rescale [0..1]":
                x_in = arr / 255.0
            else:
                x_in = (arr / 127.5) - 1.0

            x_batch = np.expand_dims(x_in, axis=0)
            preds = d_model.predict(x_batch, verbose=0)[0]
            top_idx = np.argsort(preds)[::-1][:3]

            top1_i = int(top_idx[0])
            top2_i = int(top_idx[1]) if len(top_idx) > 1 else top1_i
            top1_raw = d_classes[top1_i]
            top1_conf = float(preds[top1_i]) * 100.0
            top2_conf = float(preds[top2_i]) * 100.0
            margin = top1_conf - top2_conf
            top1_disp = localize_disease_label(top1_raw, lang)

            ic1, ic2 = st.columns(2)
            with ic1:
                st.image(pil_img, caption=t["orig_leaf"], use_container_width=True)
            with ic2:
                hm = compute_gradcam(d_model, x_batch, top1_i)
                st.image(overlay_gradcam(pil_img, hm) if hm is not None else pil_img, caption=t["gradcam_leaf"], use_container_width=True)
                st.caption(t["gradcam_note"])

            if (top1_conf < 65.0) or (margin < 15.0):
                st.markdown(
                    f'<div class="alert-box alert-danger">⚠️ {html.escape(t["ood_warn"].format(conf=top1_conf, margin=margin))}</div>',
                    unsafe_allow_html=True,
                )
            elif top1_conf < 75.0:
                st.markdown(
                    f'<div class="alert-box alert-warn">⚠️ {html.escape(t["low_conf_warn"].format(conf=top1_conf))}</div>',
                    unsafe_allow_html=True,
                )

            rc1, rc2 = st.columns([2, 1])
            with rc1:
                st.markdown(
                    f"""<div class="kpi-card">
                    <div class="kpi-label">{html.escape(t['detected_issue'])}</div>
                    <div class="kpi-value">{html.escape(top1_disp)}</div>
                    </div>""",
                    unsafe_allow_html=True,
                )
            with rc2:
                st.markdown(
                    f"""<div class="kpi-card">
                    <div class="kpi-label">{html.escape(t['confidence'])}</div>
                    <div class="kpi-value">{top1_conf:.1f}%</div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            st.markdown(f'<div class="chart-title">{html.escape(t["top3_title"])}</div>', unsafe_allow_html=True)
            bar_colors = ["#166534", "#4b7f5e", "#8fa898"]
            for rank_pos, idx in enumerate(top_idx):
                label_disp = localize_disease_label(d_classes[int(idx)], lang)
                pct = float(preds[int(idx)]) * 100.0
                st.markdown(
                    f"""<div class="prob-row">
                    <div class="prob-header">
                      <span>{html.escape(label_disp)}</span>
                      <span>{pct:.1f}%</span>
                    </div>
                    <div class="prob-track">
                      <div class="prob-fill" style="width:{min(max(pct, 1.0), 100.0):.1f}%; background:{bar_colors[rank_pos]};"></div>
                    </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

            if st.button(t["get_treatment_btn"], key="btn_disease_rag"):
                with st.spinner("..."):
                    try:
                        from rag.query_rag import ask_agri_rag

                        dist_arg = None if sel_leaf_dist == "All" else sel_leaf_dist
                        q_dis = f"Crop leaf disease management and prevention advice for {top1_raw.replace('___', ' ').replace('_', ' ')} in Gujarat."
                        out = ask_agri_rag(q_dis, language=rag_lang, district=dist_arg)
                        st.markdown(out["answer"])
                        if out["sources"]:
                            with st.expander(t["view_sources"]):
                                for i, s in enumerate(out["sources"], 1):
                                    st.markdown(f"**[{i}] {s['source']} ({s['location']})** — score {s['score']}")
                                    st.caption(s["text"])
                    except Exception as e:
                        st.error(f"Advisory error: {e}")

# =========================================================================
# TAB 3: KRISHI SAHAYAK CHAT (HYBRID MULTILINGUAL RAG)
# =========================================================================
with tab_chat:
    st.markdown(f'<div class="section-title">{html.escape(t["t3_title"])}</div>', unsafe_allow_html=True)
    st.caption(t["t3_sub"])

    cc1, cc2 = st.columns([2, 1])
    with cc1:
        chat_dist_opts = ["All"] + sorted(apy_df["district"].unique().tolist())
        chat_dist = st.selectbox(
            t["dist_context"],
            chat_dist_opts,
            index=chat_dist_opts.index("Rajkot") if "Rajkot" in chat_dist_opts else 0,
            format_func=lambda d: t["all_gujarat"] if d == "All" else translate_val(DISTRICT_LABELS, d, lang),
            key="chat_dist",
        )
    with cc2:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        if st.button(t["clear_chat"], use_container_width=True):
            st.session_state["chat_history"] = []
            st.session_state["pending_chat_q"] = None
            st.rerun()

    st.markdown(f"**{t['try_asking']}**")
    qc1, qc2 = st.columns(2)
    with qc1:
        if st.button(t["q1"], use_container_width=True, key="btn_q1"):
            st.session_state["pending_chat_q"] = t["q1"]
        if st.button(t["q3"], use_container_width=True, key="btn_q3"):
            st.session_state["pending_chat_q"] = t["q3"]
    with qc2:
        if st.button(t["q2"], use_container_width=True, key="btn_q2"):
            st.session_state["pending_chat_q"] = t["q2"]
        if st.button(t["q4"], use_container_width=True, key="btn_q4"):
            st.session_state["pending_chat_q"] = t["q4"]

    typed_q = st.chat_input(t["chat_placeholder"])
    user_q = typed_q or st.session_state.pop("pending_chat_q", None)

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander(t["view_sources"]):
                    for i, s in enumerate(msg["sources"], 1):
                        st.markdown(f"**[{i}] {s['source']} ({s['location']})** — score {s['score']}")
                        st.caption(s["text"])

    if user_q:
        st.session_state["chat_history"].append({"role": "user", "content": user_q})
        with st.chat_message("user"):
            st.markdown(user_q)
        with st.chat_message("assistant"):
            with st.spinner("..."):
                try:
                    from rag.query_rag import ask_agri_rag

                    dist_arg = None if chat_dist == "All" else chat_dist
                    out = ask_agri_rag(user_q, language=rag_lang, district=dist_arg)
                    st.markdown(out["answer"])
                    if out["sources"]:
                        with st.expander(t["view_sources"]):
                            for i, s in enumerate(out["sources"], 1):
                                st.markdown(f"**[{i}] {s['source']} ({s['location']})** — score {s['score']}")
                                st.caption(s["text"])
                    st.session_state["chat_history"].append(
                        {"role": "assistant", "content": out["answer"], "sources": out["sources"]}
                    )
                except Exception as e:
                    err_txt = f"Chat error: {e}"
                    st.error(err_txt)
                    st.session_state["chat_history"].append({"role": "assistant", "content": err_txt, "sources": []})

# =========================================================================
# TAB 4: GUJARAT INSIGHTS & ABOUT (ZERO CLIPPING + 100% LOCALIZED)
# =========================================================================
with tab_insights:
    st.markdown(f'<div class="section-title">{html.escape(t["t4_title"])}</div>', unsafe_allow_html=True)
    st.caption(t["t4_sub"])

    gw_df = load_ref_csv("09_groundwater_cgwb2025.csv")
    drip_df = load_ref_csv("10_water_interventions.csv")
    soil_df = load_ref_csv("08_soil_nutrients_npk.csv")

    ic1, ic2 = st.columns(2)
    with ic1:
        if not gw_df.empty and "extraction_stage_pct" in gw_df.columns:
            gw_plot = gw_df.dropna(subset=["extraction_stage_pct"]).copy()
            gw_plot["entity_disp"] = gw_plot["entity"].apply(lambda x: translate_val(GW_ENTITY_LABELS, x, lang))
            gw_plot["status_disp"] = gw_plot["status_category"].apply(lambda x: translate_val(GW_STATUS_LABELS, x, lang))
            st.markdown(f'<div class="chart-title">{html.escape(t["chart_gw"])}</div>', unsafe_allow_html=True)
            gw_bars = (
                alt.Chart(gw_plot)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    y=alt.Y("entity_disp:N", sort="-x", title=None),
                    x=alt.X("extraction_stage_pct:Q", title=t["axis_gw"]),
                    color=alt.Color(
                        "extraction_stage_pct:Q",
                        scale=alt.Scale(domain=[50, 100, 160], range=["#16a34a", "#f59e0b", "#dc2626"]),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("entity_disp:N", title=t["district"]),
                        alt.Tooltip("extraction_stage_pct:Q", title=t["axis_gw"], format=".1f"),
                        alt.Tooltip("status_disp:N", title="Status"),
                    ],
                )
            )
            rule = alt.Chart(pd.DataFrame({"x": [100]})).mark_rule(strokeDash=[5, 4], color="#111827", strokeWidth=1.6).encode(x="x:Q")
            st.altair_chart(_altair_theme((gw_bars + rule).properties(height=360)), use_container_width=True)

    with ic2:
        if not drip_df.empty and "intervention_type" in drip_df.columns:
            d_sub = drip_df[drip_df["intervention_type"] == "Micro-Irrigation Yield Gain"].copy()
            if not d_sub.empty:
                d_sub["crop_disp"] = d_sub["crop_or_program"].apply(lambda x: translate_val(DRIP_CROP_LABELS, x, lang))
                d_sub["gain_pct"] = (d_sub["metric_min"].fillna(0) + d_sub["metric_max"].fillna(0)) / 2.0
                st.markdown(f'<div class="chart-title">{html.escape(t["chart_drip"])}</div>', unsafe_allow_html=True)
                drip_chart = (
                    alt.Chart(d_sub)
                    .mark_bar(cornerRadiusEnd=4, color="#166534")
                    .encode(
                        y=alt.Y("crop_disp:N", sort="-x", title=None),
                        x=alt.X("gain_pct:Q", title=t["axis_drip"]),
                        tooltip=[
                            alt.Tooltip("crop_disp:N", title=t["col_crop"]),
                            alt.Tooltip("gain_pct:Q", title=t["axis_drip"], format=".0f"),
                        ],
                    )
                    .properties(height=360)
                )
                st.altair_chart(_altair_theme(drip_chart), use_container_width=True)

    if not soil_df.empty and "category" in soil_df.columns:
        s_sub = soil_df[soil_df["category"] == "Nutrient Deficiency"].copy()
        if not s_sub.empty:
            s_sub["param_disp"] = s_sub["parameter"].apply(lambda x: translate_val(NUTRIENT_LABELS, x, lang))
            s_sub["geo_disp"] = s_sub["geography"].apply(lambda x: translate_val(GEO_LABELS, x, lang))
            st.markdown(f'<div class="chart-title">{html.escape(t["chart_soil"])}</div>', unsafe_allow_html=True)
            soil_chart = (
                alt.Chart(s_sub)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("param_disp:N", sort="-y", title=None, axis=alt.Axis(labelAngle=-20)),
                    xOffset="geo_disp:N",
                    y=alt.Y("value:Q", title=t["axis_soil"]),
                    color=alt.Color(
                        "geo_disp:N",
                        title=None,
                        scale=alt.Scale(
                            domain=[translate_val(GEO_LABELS, "Gujarat", lang), translate_val(GEO_LABELS, "India", lang)],
                            range=["#b45309", "#166534"],
                        ),
                        legend=alt.Legend(orient="top"),
                    ),
                    tooltip=[
                        alt.Tooltip("param_disp:N", title="Nutrient"),
                        alt.Tooltip("geo_disp:N", title="Region"),
                        alt.Tooltip("value:Q", title=t["axis_soil"], format=".1f"),
                    ],
                )
                .properties(height=340)
            )
            st.altair_chart(_altair_theme(soil_chart), use_container_width=True)

    st.markdown(f'<div class="section-title">{html.escape(t["ref_explorer"])}</div>', unsafe_allow_html=True)
    if CSV_DIR.exists():
        csv_files = sorted(f.name for f in CSV_DIR.glob("*.csv"))
        if csv_files:
            chosen = st.selectbox(t["browse_table"], csv_files)
            st.dataframe(load_ref_csv(chosen), use_container_width=True, hide_index=True)

    with st.expander(t["about_expander"]):
        st.markdown(
            """
- **Phase 1 — Crop Yield Regressor**: XGBoost trained on 33 Gujarat districts, 30 crops, and 24 seasons (2000–2023) enriched with agro-climatic soil, rainfall, and CGWB 2025 groundwater data.
- **Phase 2 — Dual-Engine Leaf Disease Doctor**:
  - **AI Expert Visual Diagnosis**: Gemini multimodal vision analyzing leaf shape, margins/edges, spots, and symptoms across **all crops** (Mango, Cotton, Groundnut, Garlic, Wheat, Cumin, etc.).
  - **Local PlantVillage CNN**: TensorFlow/Keras CNN with Grad-CAM covering **14 PlantVillage crops (38 classes)**, with automatic low-confidence / low-margin OOD warnings.
- **Phase 3 — Hybrid Multilingual RAG Chatbot**: Gemini query rewriting + `paraphrase-multilingual-MiniLM-L12-v2` FAISS retrieval + keyword/CSV table boost + strict crop/topic gating.
"""
        )
