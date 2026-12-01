import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    layout="wide"
)

# Simple styling
st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
h1 {
    color: #243b53;
}
h2, h3 {
    color: #334e68;
}
div[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #e5eaf0;
}
.stButton>button {
    background-color: #2463a6;
    color: white;
    border-radius: 8px;
    height: 45px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)


# Load models
@st.cache_resource
def load_models():
    failure = joblib.load("models/failure_model.pkl")
    anomaly = joblib.load("models/anomaly_model.pkl")
    return failure, anomaly


@st.cache_data
def load_data():
    return pd.read_csv("data/ai4i2020.csv")


@st.cache_data
def load_evaluation():
    return joblib.load("models/evaluation.pkl")


failure_model, anomaly_model = load_models()
df = load_data()
evaluation = load_evaluation()


# Input function
def machine_inputs():

    st.subheader("Machine Parameters")
    st.write("Enter machine sensor readings.")

    col1, col2 = st.columns(2)

    with col1:
        air_temp = st.number_input(
            "Air Temperature (K)", value=298.1
        )

        process_temp = st.number_input(
            "Process Temperature (K)", value=308.6
        )

        rotational_speed = st.number_input(
            "Rotational Speed (rpm)", value=1500
        )

    with col2:
        torque = st.number_input(
            "Torque (Nm)", value=40.0
        )

        tool_wear = st.number_input(
            "Tool Wear (minutes)", value=100
        )

        machine_type = st.selectbox(
            "Machine Type", ["L", "M", "H"]
        )

    return pd.DataFrame([{
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Type": machine_type
    }])


# Dashboard title
st.title("Predictive Maintenance Dashboard")

st.caption(
    "Machine Performance Monitoring, "
    "Failure Prediction and Explainable AI"
)

st.divider()


# Navigation
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dashboard",
        "Explainable AI",
        "Model Evaluation",
        "Machine Dataset"
    ]
)


# --------------------------------
# 1. DASHBOARD
# --------------------------------

if page == "Dashboard":

    input_data = machine_inputs()

    st.divider()

    if st.button("Predict Machine Condition"):

        probability = failure_model.predict_proba(
            input_data
        )[0][1]

        numeric_data = input_data[[
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]]

        anomaly_result = anomaly_model.predict(
            numeric_data
        )[0]

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Failure Probability",
                f"{probability * 100:.2f}%"
            )

        with col2:
            status = (
                "Anomaly Detected"
                if anomaly_result == -1
                else "Normal"
            )

            st.metric("Anomaly Status", status)

        if probability >= 0.5:
            st.error(
                "Potential machine failure detected. "
                "Inspection is recommended."
            )
        else:
            st.success(
                "No machine failure predicted."
            )

        if anomaly_result == -1:
            st.warning(
                "Unusual sensor behaviour detected."
            )

        st.caption(
            "Predictions are estimates and should be "
            "verified through equipment inspection."
        )


# --------------------------------
# 2. EXPLAINABLE AI - SHAP
# --------------------------------

elif page == "Explainable AI":

    st.subheader("Explainable AI - SHAP")

    st.write(
        "Understand which machine parameters "
        "influence the failure prediction."
    )

    input_data = machine_inputs()

    st.divider()

    if st.button("Explain Prediction"):

        # Transform input data
        preprocessor = failure_model.named_steps[
            "preprocessor"
        ]

        classifier = failure_model.named_steps[
            "classifier"
        ]

        transformed_data = preprocessor.transform(
            input_data
        )

        # SHAP explanation
        explainer = shap.TreeExplainer(classifier)

        shap_values = explainer.shap_values(
            transformed_data
        )

        # Get SHAP values for failure class
        if isinstance(shap_values, list):
            values = np.array(shap_values[1])[0]

        else:
            values = np.array(shap_values)

            if values.ndim == 3:
                if values.shape[-1] == 2:
                    values = values[0, :, 1]
                else:
                    values = values[0, :, 0]

            elif values.ndim == 2:
                values = values[0]

        # Feature names
        feature_names = preprocessor.get_feature_names_out()

        feature_names = [
            name.split("__", 1)[-1]
            for name in feature_names
        ]

        # Feature contribution table
        explanation_df = pd.DataFrame({
            "Feature": feature_names,
            "SHAP Value": values
        })

        explanation_df["Impact"] = explanation_df[
            "SHAP Value"
        ].apply(
            lambda x: (
                "Increases failure prediction"
                if x > 0
                else "Decreases failure prediction"
            )
        )

        explanation_df["Importance"] = abs(
            explanation_df["SHAP Value"]
        )

        explanation_df = explanation_df.sort_values(
            "Importance",
            ascending=False
        )

        # Prediction probability
        probability = failure_model.predict_proba(
            input_data
        )[0][1]

        st.subheader("Prediction Explanation")

        st.metric(
            "Failure Probability",
            f"{probability * 100:.2f}%"
        )

        st.write(
            "The following chart shows how each feature "
            "contributes to the model's prediction."
        )

        # SHAP chart
        fig, ax = plt.subplots(figsize=(10, 5))

        chart_data = explanation_df.sort_values(
            "SHAP Value"
        )

        ax.barh(
            chart_data["Feature"],
            chart_data["SHAP Value"]
        )

        ax.axvline(0, color="black", linewidth=0.8)

        ax.set_xlabel("SHAP Value")
        ax.set_ylabel("Machine Parameters")
        ax.set_title("Feature Contribution to Failure Prediction")

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Feature Explanation")

        st.dataframe(
            explanation_df[
                ["Feature", "SHAP Value", "Impact"]
            ].round(4),
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Positive SHAP values push the model's "
            "prediction towards machine failure. "
            "Negative values push it away from failure."
        )


# --------------------------------
# 3. MODEL EVALUATION
# --------------------------------

elif page == "Model Evaluation":

    st.subheader("Machine Failure Model Evaluation")

    st.write(
        "Performance evaluation of the trained "
        "Random Forest model."
    )

    # Metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Accuracy",
        f"{evaluation['Accuracy'] * 100:.2f}%"
    )

    col2.metric(
        "Precision",
        f"{evaluation['Precision'] * 100:.2f}%"
    )

    col3.metric(
        "Recall",
        f"{evaluation['Recall'] * 100:.2f}%"
    )

    col4.metric(
        "F1 Score",
        f"{evaluation['F1 Score'] * 100:.2f}%"
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Average Precision",
            f"{evaluation['Average Precision'] * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Model",
            "Random Forest"
        )

    st.divider()

    # Confusion Matrix
    st.subheader("Confusion Matrix")

    cm = evaluation["Confusion Matrix"]

    fig, ax = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Failure"],
        yticklabels=["Normal", "Failure"],
        ax=ax
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    st.pyplot(fig)
    plt.close(fig)

    st.divider()

    # Classification Report
    st.subheader("Classification Report")

    report = pd.DataFrame(
        evaluation["Classification Report"]
    ).transpose()

    st.dataframe(
        report.round(3),
        use_container_width=True
    )


# --------------------------------
# 4. MACHINE DATASET
# --------------------------------

elif page == "Machine Dataset":

    st.subheader("Machine Dataset")

    st.write(
        "Overview of machine sensor readings."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Records",
        len(df)
    )

    col2.metric(
        "Total Features",
        len(df.columns)
    )

    col3.metric(
        "Machine Failures",
        int(df["Machine failure"].sum())
    )

    st.divider()

    st.dataframe(
        df.head(50),
        use_container_width=True,
        hide_index=True
    )