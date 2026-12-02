import os
import joblib
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR, "heart_disease_binary.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "best_model.joblib"
)

RESULTS_PATH = os.path.join(
    BASE_DIR, "model_evaluation_results.csv"
)

# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

@st.cache_data
def load_dataset():
    if os.path.exists(DATASET_PATH):
        return pd.read_csv(DATASET_PATH)

    return None


df = load_dataset()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("❤️ Heart Disease Prediction")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Dataset Explorer",
        "Model Evaluation",
        "Visualizations",
        "Heart Disease Prediction",
        "About"
    ]
)

# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.title("❤️ Heart Disease Prediction Using Machine Learning")

    st.write(
        """
        This project uses machine learning algorithms to analyze
        health-related data and estimate whether heart disease
        is indicated by the input data.
        """
    )

    st.info(
        "This application is for educational purposes only. "
        "It does not provide a medical diagnosis."
    )

    st.subheader("Project Objectives")

    st.markdown(
        """
        - Analyze the UCI Heart Disease dataset.
        - Clean and prepare the dataset.
        - Train three machine learning algorithms.
        - Evaluate model performance using standard metrics.
        - Compare the performance of the algorithms.
        - Visualize the evaluation results.
        - Provide an interactive prediction interface.
        """
    )

    if df is not None:

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Dataset Records",
                len(df)
            )

        with col2:
            st.metric(
                "Total Features",
                len(df.columns)
            )

        with col3:
            st.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

    else:

        st.warning(
            "Dataset file not found. "
            "Run prepare_dataset.py to create "
            "heart_disease_binary.csv."
        )

# --------------------------------------------------
# DATASET EXPLORER
# --------------------------------------------------

elif page == "Dataset Explorer":

    st.title("📊 Dataset Explorer")

    if df is not None:

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(20),
            use_container_width=True
        )

        st.subheader("Dataset Information")

        col1, col2 = st.columns(2)

        with col1:
            st.write("Number of rows:", df.shape[0])

        with col2:
            st.write("Number of columns:", df.shape[1])

        st.subheader("Statistical Summary")

        st.dataframe(
            df.describe(include="all").transpose(),
            use_container_width=True
        )

        st.subheader("Missing Values")

        missing_values = df.isnull().sum()

        st.dataframe(
            missing_values.rename("Missing Count"),
            use_container_width=True
        )

        st.subheader("Download Dataset")

        csv_data = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download CSV",
            data=csv_data,
            file_name="heart_disease_dataset.csv",
            mime="text/csv"
        )

    else:

        st.error(
            "Dataset not found. "
            "Please run prepare_dataset.py first."
        )

# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

elif page == "Model Evaluation":

    st.title("📈 Model Evaluation")

    if os.path.exists(RESULTS_PATH):

        results = pd.read_csv(RESULTS_PATH)

        st.subheader("Performance Comparison")

        st.dataframe(
            results,
            use_container_width=True
        )

        st.subheader("Model Performance Metrics")

        numeric_columns = results.select_dtypes(
            include="number"
        ).columns.tolist()

        if len(numeric_columns) > 0:

            st.bar_chart(
                results.set_index(results.columns[0])[
                    numeric_columns
                ]
            )

        else:

            st.info(
                "No numeric evaluation metrics were found "
                "in the results file."
            )

    else:

        st.warning(
            "Evaluation results were not found. "
            "Run train_models.py first."
        )

# --------------------------------------------------
# VISUALIZATIONS
# --------------------------------------------------

elif page == "Visualizations":

    st.title("📉 Model Visualizations")

    st.write(
        "Explore the performance graphs for the machine learning algorithms."
    )
    graph_files = {
        "Model Comparison": "model_comparison.png",
        "Confusion Matrix": "confusion_matrix.png",
        "Feature Importance": "feature_importance.png"
    }

    available_graphs = []

    for graph_title, graph_filename in graph_files.items():

        graph_path = os.path.join(
            BASE_DIR,
            graph_filename
        )

        if os.path.exists(graph_path):
            available_graphs.append(
                (graph_title, graph_path)
            )

    if available_graphs:

        for graph_title, graph_path in available_graphs:

            st.subheader(graph_title)

            st.image(
                graph_path,
                use_container_width=True
            )

    else:

        st.warning(
            "No graph files were found. "
            "Run train_models.py and check the output filenames."
        )

    st.subheader("Algorithm Performance Comparison")

    graph_files = {
        "Accuracy Comparison": "accuracy_comparison.png",
        "Precision Comparison": "precision_comparison.png",
        "Recall Comparison": "recall_comparison.png",
        "F1-Score Comparison": "f1_score_comparison.png",
        "ROC-AUC Comparison": "roc_auc_comparison.png"
    }

    for title, filename in graph_files.items():
        graph_path = os.path.join(BASE_DIR, filename)

        if os.path.exists(graph_path):
            st.subheader(title)
            st.image(graph_path, use_container_width=True)
        else:
            st.warning(f"{filename} not found. Run draw_graphs.py.")

# --------------------------------------------------
# HEART DISEASE PREDICTION
# --------------------------------------------------

elif page == "Heart Disease Prediction":

    st.title("🩺 Heart Disease Prediction")

    st.write(
        "Enter the required health measurements to obtain "
        "a prediction from the trained machine learning model."
    )

    st.warning(
        "This tool is for educational use only. "
        "It cannot diagnose or rule out heart disease."
    )

    if not os.path.exists(MODEL_PATH):

        st.error(
            "Trained model not found. "
            "Run train_models.py first."
        )

        st.stop()

    try:

        model = joblib.load(MODEL_PATH)

    except Exception as error:

        st.error(
            f"Could not load the trained model: {error}"
        )

        st.stop()

    # Check whether the model supports named input features.

    if not hasattr(model, "feature_names_in_"):

        st.error(
            "The saved model does not expose its input feature names. "
            "Please check train_models.py and save the complete "
            "preprocessing and model pipeline."
        )

        st.stop()

    feature_names = list(model.feature_names_in_)

    # Common input values for the UCI Heart Disease dataset.
    # These are starting values for demonstration, not medical advice.

    default_values = {
        "age": 50,
        "sex": 1,
        "cp": 0,
        "trestbps": 120,
        "chol": 200,
        "fbs": 0,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 0.0,
        "slope": 1,
        "ca": 0,
        "thal": 2
    }

    descriptions = {
        "age": "Age in years",
        "sex": "Sex (0 or 1 as encoded in the dataset)",
        "cp": "Chest pain type (dataset code)",
        "trestbps": "Resting blood pressure (mm Hg)",
        "chol": "Serum cholesterol (mg/dl)",
        "fbs": "Fasting blood sugar indicator (0 or 1)",
        "restecg": "Resting ECG result (dataset code)",
        "thalach": "Maximum heart rate achieved",
        "exang": "Exercise-induced angina (0 or 1)",
        "oldpeak": "ST depression value",
        "slope": "Slope of the ST segment (dataset code)",
        "ca": "Number of major vessels (dataset code)",
        "thal": "Thalassemia-related dataset code"
    }

    st.subheader("Enter Health Measurements")

    input_values = {}

    col1, col2 = st.columns(2)

    for index, feature in enumerate(feature_names):

        normalized_feature = feature.lower().strip()

        default_value = default_values.get(
            normalized_feature,
            0
        )

        description = descriptions.get(
            normalized_feature,
            f"Enter the value for {feature}"
        )

        target_column = col1 if index % 2 == 0 else col2

        with target_column:

            if normalized_feature in [
                "sex",
                "fbs",
                "exang"
            ]:

                input_values[feature] = st.selectbox(
                    f"{feature}",
                    options=[0, 1],
                    index=int(default_value),
                    help=description
                )

            elif normalized_feature in [
                "cp",
                "restecg",
                "slope",
                "ca",
                "thal"
            ]:

                input_values[feature] = st.number_input(
                    feature,
                    value=int(default_value),
                    step=1,
                    help=description
                )

            elif normalized_feature == "age":

                input_values[feature] = st.number_input(
                    feature,
                    min_value=1,
                    max_value=120,
                    value=int(default_value),
                    step=1,
                    help=description
                )

            elif normalized_feature in [
                "trestbps",
                "chol",
                "thalach"
            ]:

                input_values[feature] = st.number_input(
                    feature,
                    min_value=0,
                    value=int(default_value),
                    step=1,
                    help=description
                )

            else:

                input_values[feature] = st.number_input(
                    feature,
                    value=float(default_value),
                    help=description
                )

    st.caption(
        "Input fields must follow the feature definitions and "
        "encoding used by the original dataset."
    )

    if st.button(
        "Predict",
        type="primary",
        use_container_width=True
    ):

        input_df = pd.DataFrame(
            [input_values],
            columns=feature_names
        )

        try:

            prediction = model.predict(input_df)[0]

            st.subheader("Prediction Result")

            if int(prediction) == 1:

                st.error(
                    "The model indicates that heart disease "
                    "may be present in the supplied data."
                )

            else:

                st.success(
                    "The model does not indicate heart disease "
                    "in the supplied data."
                )

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_df
                )[0]

                st.subheader("Model Output Probabilities")

                probability_df = pd.DataFrame(
                    {
                        "Class": [
                            str(label)
                            for label in model.classes_
                        ],
                        "Probability (%)": [
                            round(float(value) * 100, 2)
                            for value in probabilities
                        ]
                    }
                )

                st.dataframe(
                    probability_df,
                    use_container_width=True
                )

            st.caption(
                "These results are model estimates, not a diagnosis. "
                "Model probabilities are not necessarily calibrated "
                "to represent an individual's actual medical risk."
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

            st.info(
                "Check that the input features, their order, and "
                "their data types match the trained model."
            )

# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------

elif page == "About":

    st.title("ℹ️ About This Project")

    st.subheader("Project Title")

    st.write(
        "Heart Disease Prediction Using Machine Learning"
    )

    st.subheader("Dataset")

    st.write(
        "The project uses the UCI Heart Disease dataset."
    )

    st.subheader("Algorithms")

    st.markdown(
        """
        1. Logistic Regression
        2. Decision Tree Classifier
        3. Random Forest Classifier
        """
    )

    st.subheader("Technologies Used")

    st.markdown(
        """
        - Python
        - Pandas and NumPy
        - Scikit-learn
        - Matplotlib
        - Streamlit
        - Joblib
        """
    )

    st.subheader("Limitations")

    st.write(
        """
        This application is an educational demonstration of
        machine learning. Its predictions depend on the quality
        and limitations of the dataset and training process.
        It has not been established as a clinically validated
        diagnostic tool.
        """
    )

    st.subheader("Future Scope")

    st.markdown(
        """
        - Evaluate additional machine learning algorithms.
        - Improve validation and probability calibration.
        - Test performance on independent datasets.
        - Improve accessibility and interface design.
        - Conduct appropriate clinical validation before any
          real-world medical use.
        """
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.sidebar.markdown("---")

st.sidebar.caption(
    "Heart Disease Prediction Project"
)

st.sidebar.caption(
    "Educational use only — not a medical diagnosis."
)
