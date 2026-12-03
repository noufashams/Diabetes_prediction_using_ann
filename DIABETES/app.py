
import streamlit as st
import numpy as np
import tensorflow as tf
import joblib

# Load trained ANN model and scaler
ann = tf.keras.models.load_model("diabetes_ann.keras")
scaler = joblib.load("diabetes_scaler.pkl")

# Page configuration
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

# Title
st.title("🩺 Diabetes Prediction System")
st.write("An Artificial Neural Network-based prediction application")

st.markdown("---")

st.subheader("Enter Patient Details")

# Input fields
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
    glucose = st.number_input("Glucose", min_value=0, max_value=300, value=120)
    blood_pressure = st.number_input("Blood Pressure", min_value=0, max_value=200, value=70)
    skin_thickness = st.number_input("Skin Thickness", min_value=0, max_value=100, value=20)

with col2:
    insulin = st.number_input("Insulin", min_value=0, max_value=900, value=80)
    bmi = st.number_input("BMI", min_value=0.0, max_value=80.0, value=25.0)
    diabetes_pedigree = st.number_input(
        "Diabetes Pedigree Function",
        min_value=0.0,
        max_value=3.0,
        value=0.5
    )
    age = st.number_input("Age", min_value=1, max_value=120, value=30)

st.markdown("---")

# Prediction
if st.button("Predict", type="primary", use_container_width=True):

    input_data = np.array([[
        pregnancies,
        glucose,
        blood_pressure,
        skin_thickness,
        insulin,
        bmi,
        diabetes_pedigree,
        age
    ]])

    scaled_data = scaler.transform(input_data)

    prediction = ann.predict(scaled_data, verbose=0)[0][0]

    if prediction >= 0.5:
        st.error("The model predicts: Diabetic")
    else:
        st.success("The model predicts: Not Diabetic")

st.markdown("---")

st.caption(
    "Disclaimer: This application is for educational purposes only. "
    "It is not a substitute for professional medical diagnosis."
)
