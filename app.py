import streamlit as st
import pandas as pd
import numpy as np
import joblib
model = joblib.load("student_performance_model.pkl")
st.set_page_config(page_title = "Student Performance Predictor", layout = "wide")
st.title("Student Performance Prediction System")
st.markdown("Predict student performance using Machine Learning")
st.sidebar.header("Navigation")
option = st.sidebar.radio("Select Prediction Type", ["Single Prediction", "Batch Prediction"])
# SINGLE STUDENT PREDICTION
if option == "Single Prediction":

    st.subheader("Single Student Prediction")

    col1, col2 = st.columns(2)

    with col1:
        hours = st.number_input("Study Hours", 1.0, 10.0, 5.0)
        attendance = st.number_input("Attendance (%)", 0.0, 100.0, 75.0)
        assignments = st.number_input("Assignments Completed", 0, 10, 5)
        prev_score = st.number_input("Previous Score", 0.0, 100.0, 60.0)

    with col2:
        internet = st.selectbox("Internet Access", ["Yes", "No"])
        family_support = st.slider("Family Support (1-4)", 1, 4, 2)
        extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"])
        sleep = st.number_input("Sleep Hours", 1.0, 10.0, 6.0)

    # Encode categorical values
    internet = 1 if internet == "Yes" else 0
    extracurricular = 1 if extracurricular == "Yes" else 0

    if st.button("Predict Performance"):
        input_data = np.array([[hours, attendance, assignments,
                                 prev_score, internet,
                                 family_support, extracurricular,
                                 sleep]])

        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.success("Prediction: PASS")
        else:
            st.error("Prediction: FAIL")
# BATCH PREDICTION
elif option == "Batch Prediction":

    st.subheader("Batch Prediction")

    uploaded_file = st.file_uploader("Upload CSV or Excel File", type=["csv", "xlsx"])

    if uploaded_file is not None:
        if uploaded_file.name.endswith(".csv"):
            data = pd.read_csv(uploaded_file)
        else:
            data = pd.read_excel(uploaded_file)

        st.write("Uploaded Data Preview")
        st.dataframe(data.head())

        required_columns = [
            "hours", "attendance", "assignments", "prev_score",
            "internet", "family_support", "extracurricular", "sleep"
        ]

        if all(col in data.columns for col in required_columns):

            # Encode categorical columns
            data["internet"] = data["internet"].map({"Yes": 1, "No": 0})
            data["extracurricular"] = data["extracurricular"].map({"Yes": 1, "No": 0})

            # Prediction
            predictions = model.predict(data)

            data["Prediction"] = np.where(predictions == 1, "Pass", "Fail")

            st.success("Prediction Completed")
            st.dataframe(data)

            # Download button
            csv = data.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="⬇ Download Result",
                data=csv,
                file_name="student_predictions.csv",
                mime="text/csv"
            )

        else:
            st.error("Uploaded file does not contain required columns")
