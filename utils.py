import os
import requests
from dotenv import load_dotenv
import google.generativeai as genai

# load API key from .env file
load_dotenv()

OPENWEATHER_API_KEY=os.getenv("OPENWEATHER_API_KEY")
GEMINI_API_KEY=os.getenv("GEMINI_API_KEY")

#configure the Gemini AI
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    gemini_model=genai.GenerativeModel("gemini-3.5-flash")

else:
    gemini_model=None

def get_live_weather(city: str):
    """
    bring the live temperature (degree C) and humidity (%) 
    """
    if not OPENWEATHER_API_KEY:
        return {"error":"OPENWEATHER_API_KEY .env are not in file!"}
    
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={OPENWEATHER_API_KEY}&units=metric"

    try:
        response=requests.get(url, timeout=10)
        data=response.json()

        if response.status_code != 200:
            return {"error": data.get("message","City not found!")}

        return {
            "city": data["name"],
            "temperature": round(data["main"]["temp"], 1),
            "humidity":data["main"]["humidity"],
            "description":data["weather"][0]["description"].title(),
        }

    except Exception as e:
        return {"error": f"Error Occured while fetching the Weather: {e} "}

def get_ai_advice(disease_name: str, language: str = "Gujarati", user_question: str = ""):
    """
    Gemini AI provides treatment recommendations, 
    suitable medicines, and preventive measures for
    crop diseases in Gujarati, Hindi, or English.
    """
    if not gemini_model:
        return "Error: not found GEMINI_API_KEY in .env file!"

    clean_disease = disease_name.replace("___", " - ").replace("_", " ")

    if user_question.strip():
        prompt = f"""
        You are an expert Indian agricultural scientist (Krishi Vigyan Kendra advisor).
        Context: The farmer's crop has been detected with: '{clean_disease}'.
        Farmer's question: '{user_question}'
        Reply strictly in {language} language in simple, practical bullet points.
        Keep the answer concise and farmer-friendly.
        """
    else:
        prompt = f"""
        You are an expert Indian agricultural scientist (Krishi Vigyan Kendra advisor).
        A farmer's plant leaf has been detected with: '{clean_disease}'.
        Provide a clear, practical advisory strictly in {language} language covering:
        1. Disease / Condition: A brief explanation of the identified disease or condition.
        2. Immediate Treatment: Organic and chemical treatment options with recommended general dosages.
        3. Prevention Tips: Effective measures to prevent the disease from occurring again.
        Use simple bullet points so any farmer can easily understand.
        """

    try:
        response = gemini_model.generate_content(prompt)
        return response.text
    except Exception as e:
        return f"Error Occured while fetching from AI advice: {e}"


# Quick test 
if __name__ == "__main__":
    print("--- Testing Live Weather ---")
    print(get_live_weather("Rajkot"))

    print("\n--- Testing Gemini AI Advice (Gujarati) ---")
    print(get_ai_advice("Tomato___Late_blight", language="Gujarati"))