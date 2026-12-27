import os
import requests
from dotenv import load_dotenv
from google import genai

# .env file se API keys load karo
load_dotenv()

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Gemini AI configure karo (working free-tier model)
GEMINI_MODEL_NAME = "gemini-3.5-flash-lite"
if GEMINI_API_KEY:
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
else:
    gemini_client = None


def get_live_weather(city: str) -> dict:
    """
    OpenWeatherMap API se kisi bhi city ka live temperature (°C) aur humidity (%) laata hai.
    """
    if not OPENWEATHER_API_KEY:
        return {"error": "OPENWEATHER_API_KEY .env file me nahi mili!"}

    city = (city or "").strip()
    if not city:
        return {"error": "Please enter a valid city name."}

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric",
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        data = response.json()

        if response.status_code != 200:
            return {"error": data.get("message", "City not Found..!")}

        return {
            "city": data["name"],
            "temperature": round(data["main"]["temp"], 1),
            "humidity": data["main"]["humidity"],
            "description": data["weather"][0]["description"].title(),
        }
    except Exception as e:
        return {"error": f"Failed to fetch weather data.: {e}"}


def _build_location_block(location_context: dict | None) -> str:
    """Formats optional district/zone/soil context for Gemini prompts."""
    if not location_context:
        return "Location Context: General Indian farming conditions."

    gw = location_context.get("groundwater", {})
    return (
        f"Location Context:\n"
        f"- District: {location_context.get('district', 'Gujarat')}\n"
        f"- Agro-Climatic Zone: {location_context.get('zone_name', 'N/A')}\n"
        f"- Soil Type: {location_context.get('soil_type', 'N/A')}\n"
        f"- Typical Rainfall: {location_context.get('rainfall_range', 'N/A')}\n"
        f"- Groundwater Status: {gw.get('level', 'N/A')} ({gw.get('extraction_pct', 'N/A')})"
    )


def get_ai_advice(
    disease_name: str,
    language: str = "Gujarati",
    user_question: str = "",
    location_context: dict | None = None,
) -> str:
    """
    Gemini AI se fasal ki bimari ka ilaaj, dawai aur bachav ke upay
    district, soil aur groundwater context ke saath Gujarati, Hindi ya English me batata hai.
    """
    if not gemini_client:
        return "Error: GEMINI_API_KEY .env file me nahi mili!"

    clean_disease = disease_name.replace("___", " - ").replace("_", " ")
    location_block = _build_location_block(location_context)

    if user_question.strip():
        prompt = f"""
You are an expert agricultural scientist at a Gujarat Krishi Vigyan Kendra (KVK).
{location_block}
Detected leaf disease/condition: '{clean_disease}'.
Farmer's follow-up question: '{user_question}'

Reply strictly in {language} language using simple, practical bullet points.
Tailor advice to the farmer's district climate, soil, and groundwater status where relevant.
Keep the answer concise and farmer-friendly.
"""
    else:
        prompt = f"""
You are an expert agricultural scientist at a Gujarat Krishi Vigyan Kendra (KVK).
{location_block}
A farmer's plant leaf has been detected with: '{clean_disease}'.

Provide a clear, practical advisory strictly in {language} language covering:
1. Bimari / Condition kya hai (short, simple explanation)
2. Turant kya upay karein (Organic & Chemical treatment with general dosage per litre of water)
3. Is district ki mitti, mausam aur paani ki sthiti ke hisaab se bachav ke tips (Prevention & irrigation method like drip)

Use clean bullet points and headings so any farmer can easily understand.
"""

    try:
        response = gemini_client.models.generate_content(model=GEMINI_MODEL_NAME, contents=prompt)
        return response.text
    except Exception as e:
        return f"Failed to fetch AI-generated advice.: {e}"


def get_crop_advisory(
    district: str,
    profile: dict,
    soil_data: dict,
    ml_crop: str,
    risk_report: dict,
    language: str = "Gujarati",
    user_question: str = "",
) -> str:
    """
    Crop Recommendation module ke liye district, Soil Health Card (N, P, K, pH, EC),
    groundwater Dark Zone status aur regional signature crops ke basis par complete Kheti Plan deta hai.
    """
    if not gemini_client:
        return "Error: GEMINI_API_KEY not found in the .env file!"

    location_block = _build_location_block(profile)
    top_regional = [c[0] for c in risk_report.get("ranked_regional_crops", [])[:4]]
    water_alerts = risk_report.get("water_alerts", [])
    salinity_alerts = risk_report.get("salinity_alerts", [])
    ml_warnings = risk_report.get("ml_warnings", [])
    varieties = risk_report.get("variety_suggestions", [])

    alerts_text = "\n".join(
        f"- {a}" for a in (water_alerts + salinity_alerts + ml_warnings)
    ) or "- No critical mismatch alerts."

    varieties_text = ", ".join(varieties) if varieties else "Standard recommended SAU varieties"

    soil_summary = (
        f"N={soil_data.get('N', 0)}, P={soil_data.get('P', 0)}, K={soil_data.get('K', 0)}, "
        f"pH={soil_data.get('ph', 7.0)}, EC={soil_data.get('ec', 1.0)} dS/m, "
        f"Temp={soil_data.get('temperature', 28.0)}°C, Humidity={soil_data.get('humidity', 50.0)}%, "
        f"Rainfall={soil_data.get('rainfall', 500.0)} mm"
    )

    if user_question.strip():
        prompt = f"""
You are an expert agricultural scientist at a Gujarat Krishi Vigyan Kendra (KVK).
{location_block}
Soil & Weather Inputs: {soil_summary}
Generic ML Model Output: {ml_crop}
Top Zone-Matched Regional Crops: {', '.join(top_regional)}
Active Risk Alerts:
{alerts_text}

Farmer's question: '{user_question}'
Reply strictly in {language} language in simple, practical bullet points tailored to {district}.
"""
    else:
        prompt = f"""
You are an expert agricultural scientist at a Gujarat Krishi Vigyan Kendra (KVK).
{location_block}
Soil & Weather Inputs: {soil_summary}
Generic ML Model Output: {ml_crop}
Top Zone-Matched Regional Crops: {', '.join(top_regional)}
Salt/Stress-Tolerant Varieties: {varieties_text}
Active Risk Alerts:
{alerts_text}

Provide a concise, practical farming plan strictly in {language} language covering:
1. Best Crop Choice: Clearly say which 2-3 crops from the regional matches suit {district} best (and warn clearly if '{ml_crop}' is unsuitable for this zone/water level).
2. Recommended Varieties & Salinity/Heat Handling (if EC > 4 or arid heat).
3. Balanced Soil & Micronutrient Care (address pH, Sulphur/Iron gaps, organic carbon/FYM — avoid over-reliance on urea).
4. Water & Irrigation Strategy (mention drip/micro-irrigation and GGRC subsidy if groundwater is stressed/over-exploited).

Use crisp bullet points so any farmer can easily act on it.
"""

    try:
        response = gemini_client.models.generate_content(model=GEMINI_MODEL_NAME, contents=prompt)
        return response.text
    except Exception as e:
        return f"Failed to fetch AI-powered crop recommendations.: {e}"


# Quick integration test (gujarat_zones.py + utils.py)
if __name__ == "__main__":
    from gujarat_zones import evaluate_soil_and_water_risks

    print("--- 1. Testing Live Weather (Tharad) ---")
    print(get_live_weather("Tharad"))

    print("\n--- 2. Testing Context-Aware Crop Advisory (Vav-Tharad, Gujarati) ---")
    test_soil = {
        "N": 35, "P": 25, "K": 30, "ph": 8.1, "ec": 4.5,
        "temperature": 36, "humidity": 30, "rainfall": 350,
    }
    report = evaluate_soil_and_water_risks(
        "Vav-Tharad", ph=8.1, ec=4.5, rainfall=350, temp=36, ml_crop="coffee"
    )
    print(
        get_crop_advisory(
            district="Vav-Tharad",
            profile=report["profile"],
            soil_data=test_soil,
            ml_crop="coffee",
            risk_report=report,
            language="Gujarati",
        )
    )
