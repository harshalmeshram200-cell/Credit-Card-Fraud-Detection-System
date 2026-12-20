
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# STEP 1: PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)



# STEP 2: LOAD TRAINED MODEL
# ==========================================

PROJECT_FOLDER = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_FOLDER / "fraud_detection_model.pkl"

if not MODEL_PATH.exists():
    st.error("Model file not found! Run model_training.py first.")
    st.stop()

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
threshold = saved_data["threshold"]
scaler = saved_data["scaler"]



# STEP 3: FEATURE NAMES
# ==========================================

FEATURES = [
    "Time",
    "V1", "V2", "V3", "V4", "V5", "V6", "V7",
    "V8", "V9", "V10", "V11", "V12", "V13", "V14",
    "V15", "V16", "V17", "V18", "V19", "V20",
    "V21", "V22", "V23", "V24", "V25", "V26",
    "V27", "V28",
    "Amount"
]



# STEP 4: PREPROCESS INPUT DATA
# ==========================================

def preprocess_data(input_df):

    input_df = input_df[FEATURES].copy()

    input_df = input_df.astype(float)

    if input_df.isnull().values.any():
        raise ValueError("Input contains missing values.")

    if not np.isfinite(input_df.to_numpy()).all():
        raise ValueError("Input contains invalid numeric values.")

    input_df[["Time", "Amount"]] = scaler.transform(
        input_df[["Time", "Amount"]]
    )

    return input_df



# STEP 5: PREDICTION FUNCTION
# ==========================================

def predict_transactions(input_df):

    processed_df = preprocess_data(input_df)

    probabilities = model.predict_proba(processed_df)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    return predictions, probabilities



# STEP 6: APPLICATION HEADER
# ==========================================

st.title("💳 Credit Card Fraud Detection System")

st.write(
    "A Machine Learning application that detects "
    "potential fraudulent credit card transactions."
)

st.info(
    f"Model: Logistic Regression | "
    f"Decision Threshold: {threshold:.6f}"
)

st.divider()



# STEP 7: APPLICATION TABS
# ==========================================

single_tab, batch_tab = st.tabs(
    ["Single Transaction", "Multiple Transactions (CSV)"]
)



# STEP 8: SINGLE TRANSACTION PREDICTION
# ==========================================

with single_tab:

    st.subheader("Check a Single Transaction")

    st.write(
        "Enter the transaction details below. "
        "V1 to V28 are anonymized PCA features."
    )

    with st.form("single_transaction_form"):

        st.markdown("### Basic Transaction Details")

        col1, col2 = st.columns(2)

        with col1:
            time_value = st.number_input(
                "Transaction Time",
                min_value=0.0,
                value=0.0
            )

        with col2:
            amount_value = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=100.0
            )

        st.markdown("### PCA Features")

        feature_values = {}

        for start in range(1, 29, 4):

            columns = st.columns(4)

            for index, column in enumerate(columns):

                feature_number = start + index

                if feature_number <= 28:

                    feature_name = f"V{feature_number}"

                    with column:

                        feature_values[feature_name] = st.number_input(
                            feature_name,
                            value=0.0,
                            format="%.6f",
                            key=f"single_{feature_name}"
                        )

        submit_single = st.form_submit_button(
            "Predict Transaction",
            use_container_width=True
        )

    if submit_single:

        transaction = {
            "Time": time_value,
            **feature_values,
            "Amount": amount_value
        }

        input_df = pd.DataFrame(
            [transaction],
            columns=FEATURES
        )

        try:

            predictions, probabilities = predict_transactions(
                input_df
            )

            prediction = predictions[0]

            fraud_probability = float(probabilities[0]) * 100

            st.divider()

            st.subheader("Prediction Result")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Fraud Probability",
                    f"{fraud_probability:.6f}%"
                )

            with col2:
                st.metric(
                    "Decision Threshold",
                    f"{threshold:.6f}"
                )

            if prediction == 1:

                st.error(
                    "⚠️ Potential Fraudulent Transaction Detected!"
                )

            else:

                st.success(
                    "✅ Transaction Classified as Genuine."
                )

        except Exception as error:

            st.error(f"Prediction Error: {error}")



# STEP 9: MULTIPLE TRANSACTIONS CSV PREDICTION
# ==========================================

with batch_tab:

    st.subheader("Upload Transaction CSV")

    st.write(
        "Upload a CSV containing Time, V1 to V28, and Amount columns."
    )

    st.caption(
        "The Class column is optional and will not be used for prediction."
    )

    uploaded_file = st.file_uploader(
        "Choose CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(uploaded_file)

            # Remove target column if present
            if "Class" in uploaded_df.columns:

                uploaded_df = uploaded_df.drop(
                    columns=["Class"]
                )

            missing_columns = [
                column for column in FEATURES
                if column not in uploaded_df.columns
            ]

            if missing_columns:

                st.error(
                    f"Missing columns: {missing_columns}"
                )

            elif uploaded_df.empty:

                st.error("Uploaded CSV is empty.")

            else:

                st.write("Uploaded Data Preview")

                st.dataframe(
                    uploaded_df.head(),
                    use_container_width=True
                )

                if st.button(
                    "Predict All Transactions",
                    use_container_width=True
                ):

                
                    # PREDICT ALL TRANSACTIONS
                    # ==========================================

                    predictions, probabilities = predict_transactions(
                        uploaded_df
                    )

                    results_df = uploaded_df.copy()

                    results_df["Fraud_Probability"] = (
                        probabilities * 100
                    ).round(6)

                    results_df["Prediction"] = np.where(
                        predictions == 1,
                        "Fraud",
                        "Genuine"
                    )

                    st.success("Predictions completed!")

                    # ==========================================
                    # PREDICTION RESULTS TABLE
                    # ==========================================

                    st.subheader("Prediction Results")

                    st.dataframe(
                        results_df,
                        use_container_width=True
                    )

                    # ==========================================
                    # TRANSACTION COUNT CALCULATION
                    # ==========================================

                    fraud_count = int(
                        np.sum(predictions == 1)
                    )

                    genuine_count = int(
                        np.sum(predictions == 0)
                    )

                    # ==========================================
                    # TRANSACTION SUMMARY METRICS
                    # ==========================================

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total Transactions",
                        len(results_df)
                    )

                    col2.metric(
                        "Fraud Transactions",
                        fraud_count
                    )

                    col3.metric(
                        "Genuine Transactions",
                        genuine_count
                    )

                    # ==========================================
                    # DASHBOARD: TRANSACTION DISTRIBUTION
                    # ==========================================

                    st.divider()

                    st.subheader(
                        "📊 Transaction Analysis Dashboard"
                    )

                    # Create chart data
                    distribution_df = pd.DataFrame(
                        {
                            "Number of Transactions": [
                                genuine_count,
                                fraud_count
                            ]
                        },
                        index=["Genuine", "Fraud"]
                    )

                    # Display bar chart
                    st.markdown(
                        "### Genuine vs Fraud Transactions"
                    )

                    st.bar_chart(distribution_df)

                    # Calculate fraud percentage
                    fraud_percentage = (
                        fraud_count / len(results_df)
                    ) * 100

                    st.metric(
                        "Fraud Detection Rate",
                        f"{fraud_percentage:.4f}%"
                    )

                    # ==========================================
                    # HIGH RISK TRANSACTION ANALYSIS
                    # ==========================================

                    st.divider()

                    st.subheader(
                        "⚠️ High Risk Transaction Analysis"
                    )

                    high_risk_df = results_df[
                        results_df["Prediction"] == "Fraud"
                    ].copy()

                    if not high_risk_df.empty:

                        st.write(
                            "Transactions classified as potential fraud:"
                        )

                        st.dataframe(
                            high_risk_df[
                                [
                                    "Amount",
                                    "Fraud_Probability",
                                    "Prediction"
                                ]
                            ].head(100),
                            use_container_width=True
                        )

                    else:

                        st.info(
                            "No potentially fraudulent transactions detected."
                        )

                    # ==========================================
                    # DOWNLOAD PREDICTION RESULTS
                    # ==========================================

                    st.divider()

                    st.subheader(
                        "📥 Download Prediction Report"
                    )

                    csv_data = results_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        "Download Prediction Results",
                        data=csv_data,
                        file_name="fraud_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as error:

            st.error(f"Error: {error}")


# ==========================================
# STEP 10: APPLICATION FOOTER
# ==========================================

st.divider()

st.caption(
    "Credit Card Fraud Detection System | "
    "Machine Learning Project | Logistic Regression"
)





# Command to run the project app
# python -m streamlit run fraud_detection_app.py
