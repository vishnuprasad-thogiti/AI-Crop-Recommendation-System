# Imports
import streamlit as st
import pickle
import numpy as np

# Load model
with open("crop_recommendation_model.sav", "rb") as file:
    loaded_model = pickle.load(file)

# Prediction function
def crop_prediction(input_data):
    input_array = np.array(input_data).reshape(1, -1)
    prediction = loaded_model.predict(input_array)
    return prediction[0]

# UI
st.title("🌱 Crop Recommendation System")

N = st.number_input("Nitrogen", 0.0, 100.0)
P = st.number_input("Phosphorus", 0.0, 100.0)
K = st.number_input("Potassium", 0.0, 100.0)
temperature = st.number_input("Temperature", 0.0, 100.0)
humidity = st.number_input("Humidity", 0.0, 100.0)
ph = st.number_input("pH", 0.0, 14.0)
rainfall = st.number_input("Rainfall", 0.0, 1000.0)

if st.button("Predict Crop"):
    input_data = [N, P, K, temperature, humidity, ph, rainfall]
    result = crop_prediction(input_data)
    st.success(f"✅ Recommended Crop: {result}")