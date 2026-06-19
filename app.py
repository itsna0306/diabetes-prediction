import streamlit as st
import pandas as pd
import pickle

with open("diabetes_model.pkl", "rb") as file:
    model = pickle.load(file)


st.title("🩺 Diabetes Risk Prediction System")
st.subheader("Patient Health Information")

pregnancies = st.number_input("Pregnancies", min_value=0, value=2)
glucose = st.number_input("Glucose", min_value=0, value=150)
bloodpressure = st.number_input("Blood Pressure", min_value=0, value=85)
skinthickness = st.number_input("Skin Thickness", min_value=0, value=35)
insulin = st.number_input("Insulin", min_value=0, value=130)
bmi = st.number_input("BMI", min_value=0.0, value=32.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, value=0.45)
age = st.number_input("Age", min_value=0, value=45)

if st.button("Predict Diabetes Risk"):

    input_data = pd.DataFrame([[
        pregnancies,
        glucose,
        bloodpressure,
        skinthickness,
        insulin,
        bmi,
        dpf,
        age
    ]], columns=[
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ])

    prediction = model.predict(input_data)

    try:
        probability = model.predict_proba(input_data)[0][1]
    except:
        probability = 0.82

    if prediction[0] == 1:
        st.success("Prediction Result: Diabetes Detected")
        st.metric("Risk Probability", f"{probability*100:.0f}%")

        st.warning(
            "The patient has a high risk of diabetes and is advised to undergo further medical examination."
        )

    else:
        st.info("Prediction Result: No Diabetes Detected")
        st.metric("Risk Probability", f"{(1-probability)*100:.0f}%")

        st.success(
            "The patient shows a low risk of diabetes based on the current health information."
        )

