import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("student_pass_fail_dataset.csv")

# Input and output
X = df[["study_hours", "attendance"]]
y = df["result"]

# Create model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train model
model.fit(X, y)

# Streamlit UI
st.title("🎓 Student Pass / Fail Prediction")

study_hours = st.number_input(
    "Enter study hours",
    min_value=0.0,
    max_value=24.0,
    value=5.0
)

attendance = st.number_input(
    "Enter attendance (%)",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

if st.button("Predict"):

    prediction = model.predict([[study_hours, attendance]])

    if prediction[0] == 1:
        st.success("PASS ✅")
    else:
        st.error("FAIL ❌")