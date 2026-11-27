import streamlit as st
import pandas as pd
import joblib


st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

@st.cache_resource
def load_files():

    model = joblib.load("optimized_random_forest.pkl")

    amount_scaler = joblib.load("amount_scaler.pkl")

    time_scaler = joblib.load("time_scaler.pkl")

    feature_columns = joblib.load("feature_columns.pkl")

    return model, amount_scaler, time_scaler, feature_columns


model, amount_scaler, time_scaler, feature_columns = load_files()

st.title("💳 Credit Card Fraud Detection System")

st.write(
    "An intelligent Machine Learning application "
    "to identify fraudulent credit card transactions."
)

st.divider()

st.sidebar.title("About Project")

st.sidebar.info(
    """
    **Project:** Credit Card Fraud Detection

    **Algorithm:** Optimized Random Forest

    **Technique:** SMOTE

    **Framework:** Streamlit

    **Language:** Python
    """
)

st.subheader("Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)


if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    if "Class" in df.columns:
        df = df.drop("Class", axis=1)

    missing_columns = [
        col for col in feature_columns
        if col not in df.columns
    ]

    if missing_columns:

        st.error(
            f"Missing required columns: {missing_columns}"
        )

    else:

        X = df[feature_columns].copy()

        X = X.apply(pd.to_numeric, errors="coerce")

        if X.isnull().values.any():

            st.error(
                "Dataset contains missing or non-numeric values. "
                "Please clean your dataset first."
            )

        else:

            st.divider()

            st.subheader("Fraud Detection Settings")

            threshold = st.slider(
                "Fraud probability threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05
            )

            if st.button("Analyze Transactions"):

                X["Amount"] = amount_scaler.transform(
                    X[["Amount"]]
                )

                X["Time"] = time_scaler.transform(
                    X[["Time"]]
                )

                probabilities = model.predict_proba(X)

                fraud_index = list(model.classes_).index(1)

                fraud_probability = probabilities[:, fraud_index]

                predictions = (
                    fraud_probability >= threshold
                ).astype(int)

                results = df.copy()

                results["Fraud Probability (%)"] = (
                    fraud_probability * 100
                ).round(2)

                results["Prediction"] = predictions

                results["Transaction Status"] = results[
                    "Prediction"
                ].map({
                    0: "Genuine",
                    1: "Fraud"
                })

                st.success("Transaction analysis completed!")

                total = len(results)

                fraud_count = int(predictions.sum())

                genuine_count = total - fraud_count

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Transactions",
                    total
                )

                col2.metric(
                    "Fraudulent Transactions",
                    fraud_count
                )

                col3.metric(
                    "Genuine Transactions",
                    genuine_count
                )

                st.divider()

                st.subheader("Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                csv = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="Download Prediction Results",
                    data=csv,
                    file_name="fraud_detection_results.csv",
                    mime="text/csv"
                )

else:

    st.info(
        "Please upload a CSV file to begin fraud detection."
    )

    st.subheader("How to use this application")

    st.write("1. Upload your transaction dataset.")

    st.write("2. Click Analyze Transactions.")

    st.write("3. View fraud detection results.")

    st.write("4. Download the prediction report.")