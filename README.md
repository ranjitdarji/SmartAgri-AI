<div align="center">

# 🌾 SmartAgri AI

**Multilingual Smart Farming Suite for Gujarat Agriculture**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/) [![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/) [![XGBoost](https://img.shields.io/badge/XGBoost-3.5-189FDD?style=for-the-badge)](https://xgboost.readthedocs.io/) [![Gemini AI](https://img.shields.io/badge/Google_GenAI-3.12-8E75B2?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/) [![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-0467DF?style=for-the-badge)](https://github.com/facebookresearch/faiss)

*An end-to-end AI decision-support system combining Crop Yield Forecasting, Dual-Engine Leaf Disease Diagnosis, and Hybrid Multilingual RAG — built in **Gujarati (ગુજરાતી)**, **Hindi (हिंदी)**, and **English**.*

[Screenshots](#-application-screenshots) • [Features](#-key-features) • [Architecture](#-system-architecture) • [Tech Stack](#-tech-stack) • [Installation](#-quick-start)

</div>

---

## 📌 Overview

**SmartAgri AI** bridges the gap between modern machine learning and grassroots farming in Gujarat. Instead of relying on a single black-box model, it combines localized agricultural datasets (33 Gujarat districts, soil profiles, rainfall, and CGWB 2025 groundwater status) with multimodal AI vision and retrieval-augmented advisory — accessible in farmers' native languages.

---

## 📸 Application Screenshots

All four modules of **SmartAgri AI** in action across **English**, **Gujarati (ગુજરાતી)**, and **Hindi (हिंदी)**:

### 1. 🌱 Crop & Yield Planner (English)

> District-level farm selection, Agro-Climatic Zone & NPK soil overview, CGWB 2025 over-exploited groundwater alerts, and Top 5 recommended crops with expected yield vs. past average.

| Farm Profile & Alerts | Top 5 Recommended Crops |
| :---: | :---: |
| ![Crop Planner Overview](screenshots/01_crop_planner_overview.jpg) | ![Top 5 Crops](screenshots/02_top5_recommended_crops.png) |

### 2. 📈 Historical Yield Trend & KVK Agronomy Advice

> Interactive 2000–2023 district yield trend (e.g., Bajra in Banaskantha) paired with context-aware KVK agronomy best practices.

![Yield Trend and KVK Advice](screenshots/03_yield_trend_and_kvk_advice.png)

---

### 3. 🩺 Dual-Engine Leaf Disease Doctor (English & ગુજરાતી)

> Upload any leaf photo for **Gemini Multimodal Vision** diagnosis (all regional crops) alongside the local **MobileNetV2 CNN** (38 PlantVillage classes) with **Grad-CAM** visual focus heatmaps.

| Leaf Upload & Grad-CAM Heatmap (EN) | Gemini Vision Diagnosis (ગુજરાતી) |
| :---: | :---: |
| ![Leaf Doctor Grad-CAM](screenshots/04_leaf_doctor_gradcam.png) | ![Gemini Vision Gujarati](screenshots/05_gemini_vision_gujarati.png) |

---

### 4. 💬 Krishi Sahayak Chat — Hybrid Multilingual RAG (ગુજરાતી)

> Grounded district-specific agricultural answers in Gujarati using FAISS vector search, query rewriting, and strict crop/topic gating.

![Krishi Sahayak Chat Gujarati](screenshots/06_krishi_rag_chat_gujarati.png)

---

### 5. 📊 Gujarat Agri Insights & Data Explorer (हिंदी)

> Regional groundwater extraction benchmarks, drip irrigation yield boosts, soil nutrient deficiency charts, and interactive CSV dataset explorer.

| Groundwater, Drip & Soil Charts (HI) | Dataset Explorer & Model Info (HI) |
| :---: | :---: |
| ![Agri Insights Charts](screenshots/07_agri_insights_charts_hindi.png) | ![Data Tables Explorer](screenshots/08_data_tables_and_about_models.png) |

---

## ✨ Key Features

### 1. 🌱 Crop Yield Planner & Risk Advisory

* **XGBoost Yield Regressor** trained on historical agricultural data covering **33 Gujarat districts**, **30 crops**, and **24 seasons (2000–2023)**.
* Enriched with agro-climatic soil parameters, seasonal rainfall, and **CGWB 2025 groundwater status** (including Dark Zone & salinity alerts).
* Generates district-specific, AI-assisted **Kheti Plans** powered by **Google Gemini**.

### 2. 🩺 Dual-Engine Leaf Disease Doctor

* **Primary Engine — Gemini Multimodal Vision:** Inspects leaf shape, margins, spots, and symptoms across **all crops** (including regional Gujarat crops like *Mango, Cotton, Groundnut, Garlic, Wheat, and Cumin*).
* **Secondary Engine — Local PlantVillage CNN:** Custom **MobileNetV2** model covering **38 classes across 14 crops**, enhanced with **Grad-CAM heatmaps** and automatic low-confidence warnings.

### 3. 💬 Multilingual Krishi RAG Chatbot

* Answers farming queries in **Gujarati**, **Hindi**, and **English**.
* **Hybrid Retrieval Pipeline:** Combines Gemini query rewriting, `paraphrase-multilingual-MiniLM-L12-v2` embeddings with **FAISS**, keyword/table boosting, and strict crop/topic gating to reduce hallucinations.

### 4. 📊 Agri Insights Dashboard

* Interactive visualizations (Altair & Matplotlib) with Indic font support for comparing regional groundwater levels, drip irrigation suitability, and soil benchmarks.

---

## 🏗 System Architecture

```mermaid
flowchart LR
    A[User / Farmer<br/>GU • HI • EN] --> B[Streamlit Web App]
    
    B --> C[Tab 1: Crop Planner]
    B --> D[Tab 2: Leaf Doctor]
    B --> E[Tab 3: Krishi Chat]
    B --> F[Tab 4: Agri Insights]

    C --> C1[XGBoost Yield Model]
    C --> C2[Live Weather API]
    C --> G[Google GenAI SDK<br/>gemini-3.5-flash-lite]

    D --> D1[Gemini Vision<br/>All Crops]
    D --> D2[MobileNetV2 CNN + Grad-CAM<br/>38 PlantVillage Classes]
    D1 --> G

    E --> E1[Sentence-Transformers<br/>Multilingual Embeddings]
    E1 --> E2[FAISS Vector Store]
    E2 --> G
```

---

## 🛠 Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend & UI** | Streamlit, Custom CSS, Altair, Matplotlib |
| **Tabular ML** | XGBoost, Scikit-learn, Pandas, NumPy, Joblib |
| **Computer Vision** | TensorFlow / Keras (MobileNetV2), Pillow, Grad-CAM |
| **RAG & Embeddings** | FAISS (`faiss-cpu`), Sentence-Transformers, PyPDF |
| **Generative AI** | Google GenAI SDK (`google-genai`), OpenWeatherMap API |
| **Configuration** | Python-dotenv, JSON i18n (`gu` / `hi` / `en`) |

---

## 📂 Project Structure

```text
SmartAgri_AI/
├── app.py                     # Main Streamlit application & UI tabs
├── i18n.py                    # Multilingual translations (Gujarati, Hindi, English)
├── utils.py                   # Weather API & Gemini helper utilities
├── gujarat_zones.py           # Agro-climatic zones & district profiles
├── prepare_apy_data.py        # Data preprocessing script
├── train_crop.py              # Crop recommendation training script
├── train_gujarat_yield.py     # XGBoost yield model training script
├── requirements.txt           # Clean direct Python dependencies
├── screenshots/               # App UI screenshots for README gallery
├── models/
│   ├── gujarat_yield_model.joblib
│   ├── class_names.json
│   └── plant_disease_model.h5 # (Git-ignored; place local trained model here)
└── rag/
    ├── build_kb.py            # Offline knowledge base builder
    ├── query_rag.py           # Hybrid FAISS RAG & Gemini Vision engine
    └── vector_store/
        ├── faiss.index
        ├── chunks.json
        └── config.json
```

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/ranjitdarji/SmartAgri_AI.git
cd SmartAgri_AI
```

### 2. Create & Activate Virtual Environment

```bash
# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory (never commit `.env` to GitHub):

```env
GEMINI_API_KEY=your_gemini_api_key_here
OPENWEATHER_API_KEY=your_openweather_api_key_here
```

*(For **Streamlit Community Cloud**, add these keys under **App Settings → Secrets**.)*

### 5. Run the Application

```bash
python -m streamlit run app.py
```

---

## 📝 Notes on Local Model Assets

* The pre-built **FAISS vector store** (`rag/vector_store/`) and **XGBoost yield model** (`models/gujarat_yield_model.joblib`) are included in the repository for out-of-the-box usage.
* Due to file size conventions, `.h5` weights (`models/plant_disease_model.h5`) are excluded via `.gitignore`. If running locally without the `.h5` file, **Tab 2's Gemini Vision Engine** still diagnoses all crop leaves seamlessly.

---

## 🗺 Roadmap

* \[ \] Fast `tf.data` + T4 GPU fine-tuning for improved real-field leaf accuracy
* \[ \] Expansion of regional Gujarat crop classes (Mango, Cotton, Groundnut, Garlic)
* \[ \] Voice input/output support for Gujarati farmers
* \[ \] Live deployment on Streamlit Community Cloud

---

<div align="center">

Built with ❤️ for sustainable farming in Gujarat.

*If you found this project helpful, consider giving it a ⭐ on GitHub!*

</div>