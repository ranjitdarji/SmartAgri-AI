import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
import os
import cv2
from PIL import Image
import tensorflow as tf
from utils import get_live_weather,get_ai_advice

#Page configuration
st.set_page_config(
    page_title="SmartAgri AI",
    page_icon="🌱",
    layout="wide"
)

# LOAD MODELS (for fast processing of App of Cached)
@st.cache_resource
def load_crop_model():
    model=joblib.load(os.path.join("models", "crop_model.pkl"))
    le=joblib.load(os.path.join("models","crop_label_encoder.pkl"))
    return model, le

@st.cache_resource
def load_disease_model():
    
    model_path=os.path.join("models","Plant_disease_model.h5")
    model=tf.keras.models.load_model(model_path)

    with open(os.path.join("models","class_names.json"), "r") as f:
        class_names=json.load(f)

    return model,class_names

# GRAD-CAM HEATHMAP FUNCTION

def make_gradcam_heatmap(img_array, model, last_conv_layer_name="Conv_1", pred_index=None):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


# --Header & Sidebaar
st.title("🌱 SmartAgri AI: Crop & Plant Disease Assistant")
st.markdown("End-to-End AI & Computer Vision platform for Indian Farmers (with **Grad-CAM** & **Vernacular Advisory**)")

with st.sidebar:
    st.header("Navigation")
    app_mode=st.radio(
        "Feature chunein:",
        ["🌾 Crop Recommendation", "🍃 Plant Disease Detection (Grad-CAM)"]

    )
    st.divider()
    language=st.selectbox("Advisor Language (Bhasha) :",["Gujarati","Hindi","English"])
    st.info("Developed as a Final Year BE AI & DS Project. ")



# Module 1: Crop Recommendation

if app_mode == "🌾 Crop Recommendation":
    st.header("🌾 Crop Recommendation System")
    st.write("Discover the best crops based on your soil nutrients and real-time weather conditions.")

    col1,col2=st.columns([1,1])

    with col1:
        st.subheader("1. Fatch the Live Weather")
        city = st.text_input("Put Your City's Name:",value="Rajkot")
        if st.button("Fetch Live Weather"):
            weather = get_live_weather(city)
            if "error" in weather:
                st.error(weather["error"])
            else:
                st.session_state["temp"]=float(weather["temperature"])
                st.session_state["humidity"]=float(weather["humidity"])
                st.success(f"{weather['city']}: {weather['temperature']}°C, {weather['humidity']}% Humidity ({weather['description']})")
    with col2:
        st.subheader("2. Soil & Climate Details")
        n= st.number_input("Nitrogen (N)",min_value=0.0, max_value=200.0, value=90.0)
        p= st.number_input("Phosphorus (P)",min_value=0.0, max_value=200.0, value=42.0)
        k= st.number_input("Potassium (K)",min_value=0.0, max_value=250.0, value=43.0)
        ph= st.number_input("Soil pH",min_value=0.0, max_value=14.0, value=6.5)
        rainfall=st.number_input("Rainfall (mm)",min_value=0.0, max_value=500.0, value=200.0)
        temp=st.number_input("Temperature (°C)",min_value=10.0, max_value=60.0, value=st.session_state.get("temp", 25.0))
        humidity=st.number_input("Humidity (%)",min_value=0.0, max_value=100.0, value=st.session_state.get("humidity", 70.0))

    if st.button("Recommend Best Crop", type="primary"):
        crop_model, le=load_crop_model()
        sample = pd.DataFrame(
            [[n, p, k, temp, humidity, ph, rainfall]],
            columns=['N','P','K','temperature','humidity','ph','rainfall']
    
        )
        # pred_idx=crop_model.predict(sample)[0]
        # pred_crop=le.inverse_transform([pred_idx])[0]
        probs = crop_model.predict_proba(sample)[0]
        top3_idx = np.argsort(probs)[::-1][:3]

        st.success(f"### Recommended Crop:**{le.inverse_transform([top3_idx[0]])[0].upper()}** ({probs[top3_idx[0]]*100:.1f}%)")
        st.write("**Other Suitable Crops (Top 3):**")
        for idx in top3_idx:
            st.write(f"- **{le.inverse_transform([idx])[0].title()}**: `{probs[idx]*100:.1f}%`")

# MODULE 2: PLANT DISEASE DETECTION + GRAD-CAM

elif app_mode == "🍃 Plant Disease Detection (Grad-CAM)":
    st.header("🍃 Plant Disease Detection with Grad-CAM & AI Advisory")
    st.write("Upload a photo of the leaf—the AI model will identify the disease, highlight the infected areas, and provide treatment recommendations in your preferred language.")

    uploaded_file = st.file_uploader("upload the Leaf image in (JPG/PNG):", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        img_resized = image.resize((224, 224))
        img_array = np.array(img_resized) / 255.0
        img_batch = np.expand_dims(img_array, axis=0)

        with st.spinner("Model analyzing...."):
            disease_model, class_names = load_disease_model()
            preds = disease_model.predict(img_batch)
            pred_idx = int(np.argmax(preds[0]))
            pred_label = class_names[pred_idx]
            confidence = float(preds[0][pred_idx] * 100)

            # Grad-CAM Heatmap
            heatmap = make_gradcam_heatmap(img_batch, disease_model, "Conv_1", pred_idx)
            heatmap_resized = cv2.resize(heatmap, (224, 224))
            heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB) / 255.0
            superimposed_img = np.clip(0.6 * img_array + 0.4 * heatmap_colored, 0, 1)

        # Display Images Side-by-Side
        col1, col2 = st.columns(2)
        with col1:
            st.image(img_resized, caption="Original Uploaded Leaf", use_container_width=True)
        with col2:
            st.image(superimposed_img, caption="Grad-CAM Heatmap (Red = High Focus / Infected Area)", use_container_width=True)

        clean_name = pred_label.replace("___", " — ").replace("_", " ")

        if confidence < 60:
            st.warning(f"⚠️ **Low Confidence (`{confidence: .1f}%`):** Please upload a photo of a leaf with a clear subject and a plain background.")

        else:
            st.success(f"### Detected: **{clean_name}** \n**Confidence:** `{confidence:.2f}%`")

        # top 3 predictions 
        top3_d = np.argsort(preds[0])[::-1][:3]
        with st.expander("See Top 3 Model Predictions"):
            for i in top3_d:
                st.write(f"-{class_names[i].replace('___','-').replace('_',' ')}: `{preds[0][i]*100:.2f}%`")
        st.success(f"### 🔍 Detected: **{clean_name}**  \n**Confidence:** `{confidence:.2f}%`")

        # Vernacular AI Advisory
        st.divider()
        st.subheader(f"🤖 AI Krishi Advisory ({language})")

        if st.button(f"Get Treatment & Advice in {language}", type="primary"):
            with st.spinner(f"Gemini AI is preparing recommendations in {language} language ..."):
                advice = get_ai_advice(pred_label, language=language)
                st.markdown(advice)

        # Optional Follow-up Question
        st.markdown("#### Ask Any Question:")
        user_q = st.text_input("Example: 'Which organic treatment would be the most effective?'")
        if st.button("Ask AI Expert"):
            if user_q.strip():
                with st.spinner("Generating response..."):
                    reply = get_ai_advice(pred_label, language=language, user_question=user_q)
                    st.markdown(reply)
            else:
                st.warning("Please enter your question first.")