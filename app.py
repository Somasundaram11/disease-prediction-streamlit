import streamlit as st
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import GaussianNB

# =========================
# Page Config
# =========================
st.set_page_config(
    page_title="Disease Prediction App",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Disease Prediction Using Symptoms")
st.write("Select symptoms and predict the disease")

# =========================
# Load Data
# =========================
@st.cache_data
def load_data():
    main_df = pd.read_csv("dataset.csv")
    severity_df = pd.read_csv("Symptom-severity.csv")
    desc_df = pd.read_csv("symptom_Description.csv")
    precaution_df = pd.read_csv("symptom_precaution.csv")
    return main_df, severity_df, desc_df, precaution_df

main_df, severity_df, desc_df, precaution_df = load_data()

# =========================
# Preprocessing
# =========================
main_df = main_df.fillna("None")

severity_dict = dict(zip(severity_df["Symptom"], severity_df["weight"]))

def encode_symptom(symptom):
    return severity_dict.get(symptom, 0)

for col in main_df.columns[1:]:
    main_df[col] = main_df[col].apply(encode_symptom)

le = LabelEncoder()
main_df["Disease"] = le.fit_transform(main_df["Disease"])

X = main_df.drop("Disease", axis=1)
y = main_df["Disease"]

# =========================
# Train Model
# =========================
model = GaussianNB()
model.fit(X, y)

# =========================
# UI - Symptom Selection
# =========================
symptom_list = sorted(severity_df["Symptom"].unique())

selected_symptoms = st.multiselect(
    "Select your symptoms (max 5 recommended):",
    symptom_list
)

# =========================
# Prediction Logic
# =========================
def predict_disease(symptoms):
    input_data = [severity_dict.get(symptom, 0) for symptom in symptoms]
    input_data += [0] * (X.shape[1] - len(input_data))

    prediction = model.predict([input_data])[0]
    disease = le.inverse_transform([prediction])[0]
    return disease

def get_description(disease):
    return desc_df[desc_df["Disease"] == disease]["Description"].values[0]

def get_precautions(disease):
    row = precaution_df[precaution_df["Disease"] == disease]
    return row.iloc[0, 1:].values

# =========================
# Predict Button
# =========================
if st.button("🔍 Predict Disease"):
    if len(selected_symptoms) == 0:
        st.warning("⚠️ Please select at least one symptom")
    else:
        disease = predict_disease(selected_symptoms)

        st.success(f"✅ **Predicted Disease:** {disease}")

        st.subheader("📝 Description")
        st.write(get_description(disease))

        st.subheader("🛡️ Precautions")
        precautions = get_precautions(disease)
        for p in precautions:
            st.write("•", p)
