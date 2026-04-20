import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("students.csv")

# Convert result to numeric
df["result"] = df["result"].map({"Fail": 0, "Pass": 1})

# Features and target
X = df[["marks", "attendance"]]
y = df["result"]

# Train model
model = LogisticRegression()
model.fit(X, y)

st.title("Student Pass/Fail Prediction")

# User input
marks = st.slider("Enter Marks", 0, 100, 50)
attendance = st.slider("Enter Attendance", 0, 100, 75)

# Prediction
prediction = model.predict([[marks, attendance]])

if prediction[0] == 1:
    st.success("Student will PASS ✅")
else:
    st.error("Student will FAIL ❌")