import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.title {
    font-size: 40px;
    font-weight: bold;
}

.subtitle {
    font-size: 18px;
    margin-bottom: 20px;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="title">📊 Customer Churn Prediction Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Analyze customer behavior, identify churn patterns, '
    'and predict customers who are likely to churn.'
    '</div>',
    unsafe_allow_html=True
)

# ============================================================
# LOAD DATASET
# ============================================================

FILE_NAME = "WA_Fn-UseC_-Telco-Customer-Churn.csv"

try:
    df = pd.read_csv(FILE_NAME)

except FileNotFoundError:

    st.error(
        f"Dataset '{FILE_NAME}' was not found."
    )

    uploaded_file = st.file_uploader(
        "Upload your Telco Customer Churn CSV",
        type=["csv"]
    )

    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        st.stop()

# ============================================================
# DATA CLEANING
# ============================================================

# Remove spaces from column names
df.columns = df.columns.str.strip()

# Count duplicates
duplicate_count = df.duplicated().sum()

# Remove duplicates
df = df.drop_duplicates()

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Fill missing TotalCharges with median
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# IMPORTANT:
# Keep SeniorCitizen as 0/1.
# DO NOT convert it to Yes/No because it is used
# as a numerical feature in machine learning.

# ============================================================
# BASIC INFORMATION
# ============================================================

total_customers = len(df)

churned_customers = (
    df["Churn"] == "Yes"
).sum()

non_churned_customers = (
    df["Churn"] == "No"
).sum()

churn_rate = (
    churned_customers / total_customers
) * 100

average_monthly_charges = df[
    "MonthlyCharges"
].mean()

average_tenure = df[
    "tenure"
].mean()

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dashboard",
        "Data Analysis",
        "Churn Analysis",
        "Machine Learning",
        "Customer Prediction"
    ]
)

# ============================================================
# DASHBOARD
# ============================================================

if page == "Dashboard":

    st.header("📊 Business Dashboard")

    # --------------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Customers",
            f"{total_customers:,}"
        )

    with col2:
        st.metric(
            "Churned Customers",
            f"{churned_customers:,}"
        )

    with col3:
        st.metric(
            "Churn Rate",
            f"{churn_rate:.2f}%"
        )

    with col4:
        st.metric(
            "Avg Monthly Charges",
            f"${average_monthly_charges:.2f}"
        )

    st.markdown("---")

    # --------------------------------------------------------
    # CHURN DISTRIBUTION
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        st.subheader(
            "Customer Churn Distribution"
        )

        churn_counts = df[
            "Churn"
        ].value_counts()

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        ax.pie(
            churn_counts.values,
            labels=churn_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        ax.set_title(
            "Churn vs Non-Churn Customers"
        )

        st.pyplot(fig)

        plt.close(fig)

    with col2:

        st.subheader(
            "Monthly Charges Distribution"
        )

        fig, ax = plt.subplots(
            figsize=(7, 5)
        )

        sns.histplot(
            df["MonthlyCharges"],
            kde=True,
            ax=ax
        )

        ax.set_xlabel(
            "Monthly Charges"
        )

        ax.set_ylabel(
            "Number of Customers"
        )

        st.pyplot(fig)

        plt.close(fig)

    # --------------------------------------------------------
    # CONTRACT CHURN
    # --------------------------------------------------------

    st.subheader(
        "Churn Rate by Contract Type"
    )

    contract_churn = pd.crosstab(
        df["Contract"],
        df["Churn"],
        normalize="index"
    ) * 100

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    contract_churn.plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylabel(
        "Percentage of Customers"
    )

    ax.set_xlabel(
        "Contract Type"
    )

    ax.set_title(
        "Churn Distribution by Contract"
    )

    plt.xticks(rotation=0)

    st.pyplot(fig)

    plt.close(fig)

# ============================================================
# DATA ANALYSIS
# ============================================================

elif page == "Data Analysis":

    st.header(
        "🧹 Data Cleaning & Exploratory Analysis"
    )

    # --------------------------------------------------------
    # DATASET SUMMARY
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Rows",
            df.shape[0]
        )

    with col2:
        st.metric(
            "Columns",
            df.shape[1]
        )

    with col3:
        st.metric(
            "Duplicates Removed",
            duplicate_count
        )

    with col4:
        st.metric(
            "Missing Values",
            df.isnull().sum().sum()
        )

    # --------------------------------------------------------
    # DATA PREVIEW
    # --------------------------------------------------------

    st.subheader(
        "Dataset Preview"
    )

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    # --------------------------------------------------------
    # MISSING VALUES
    # --------------------------------------------------------

    st.subheader(
        "Missing Values by Column"
    )

    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Values": [
            df[column].isnull().sum()
            for column in df.columns
        ]
    })

    st.dataframe(
        missing_df,
        use_container_width=True
    )

    # --------------------------------------------------------
    # DATA TYPES
    # --------------------------------------------------------

    st.subheader(
        "Data Types"
    )

    dtype_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": [
            str(df[column].dtype)
            for column in df.columns
        ],
        "Unique Values": [
            df[column].nunique()
            for column in df.columns
        ]
    })

    st.dataframe(
        dtype_df,
        use_container_width=True
    )

    # --------------------------------------------------------
    # STATISTICAL SUMMARY
    # --------------------------------------------------------

    st.subheader(
        "Statistical Summary"
    )

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    # --------------------------------------------------------
    # NUMERICAL FEATURE ANALYSIS
    # --------------------------------------------------------

    st.subheader(
        "Numerical Feature Analysis"
    )

    numerical_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    selected_column = st.selectbox(
        "Select Numerical Feature",
        numerical_columns
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    sns.histplot(
        df[selected_column],
        kde=True,
        ax=ax
    )

    ax.set_title(
        f"Distribution of {selected_column}"
    )

    ax.set_xlabel(
        selected_column
    )

    ax.set_ylabel(
        "Number of Customers"
    )

    st.pyplot(fig)

    plt.close(fig)

# ============================================================
# CHURN ANALYSIS
# ============================================================

elif page == "Churn Analysis":

    st.header(
        "🔎 Customer Churn Analysis"
    )

    # --------------------------------------------------------
    # GENDER
    # --------------------------------------------------------

    st.subheader(
        "Churn by Gender"
    )

    gender_churn = pd.crosstab(
        df["gender"],
        df["Churn"],
        normalize="index"
    ) * 100

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    gender_churn.plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylabel(
        "Percentage"
    )

    ax.set_xlabel(
        "Gender"
    )

    ax.set_title(
        "Churn Percentage by Gender"
    )

    plt.xticks(rotation=0)

    st.pyplot(fig)

    plt.close(fig)

    # --------------------------------------------------------
    # INTERNET SERVICE
    # --------------------------------------------------------

    st.subheader(
        "Churn by Internet Service"
    )

    internet_churn = pd.crosstab(
        df["InternetService"],
        df["Churn"],
        normalize="index"
    ) * 100

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    internet_churn.plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylabel(
        "Percentage"
    )

    ax.set_xlabel(
        "Internet Service"
    )

    ax.set_title(
        "Churn Percentage by Internet Service"
    )

    plt.xticks(rotation=0)

    st.pyplot(fig)

    plt.close(fig)

    # --------------------------------------------------------
    # PAYMENT METHOD
    # --------------------------------------------------------

    st.subheader(
        "Churn by Payment Method"
    )

    payment_churn = pd.crosstab(
        df["PaymentMethod"],
        df["Churn"],
        normalize="index"
    ) * 100

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    payment_churn.plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylabel(
        "Percentage"
    )

    ax.set_xlabel(
        "Payment Method"
    )

    ax.set_title(
        "Churn Percentage by Payment Method"
    )

    plt.xticks(
        rotation=30,
        ha="right"
    )

    st.pyplot(fig)

    plt.close(fig)

    # --------------------------------------------------------
    # TENURE
    # --------------------------------------------------------

    st.subheader(
        "Customer Tenure vs Churn"
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    sns.boxplot(
        data=df,
        x="Churn",
        y="tenure",
        ax=ax
    )

    ax.set_title(
        "Tenure Distribution by Churn Status"
    )

    st.pyplot(fig)

    plt.close(fig)

    # --------------------------------------------------------
    # CONTRACT
    # --------------------------------------------------------

    st.subheader(
        "Contract Type vs Churn"
    )

    contract_data = pd.crosstab(
        df["Contract"],
        df["Churn"]
    )

    st.dataframe(
        contract_data,
        use_container_width=True
    )

    # --------------------------------------------------------
    # TECH SUPPORT
    # --------------------------------------------------------

    st.subheader(
        "Churn by Tech Support"
    )

    tech_support_churn = pd.crosstab(
        df["TechSupport"],
        df["Churn"],
        normalize="index"
    ) * 100

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    tech_support_churn.plot(
        kind="bar",
        ax=ax
    )

    ax.set_ylabel(
        "Percentage"
    )

    ax.set_title(
        "Churn Percentage by Tech Support"
    )

    plt.xticks(rotation=0)

    st.pyplot(fig)

    plt.close(fig)

# ============================================================
# MACHINE LEARNING
# ============================================================

elif page == "Machine Learning":

    st.header(
        "🤖 Customer Churn Prediction Model"
    )

    st.write(
        "A Logistic Regression model is used to predict "
        "whether a customer is likely to churn."
    )

    # --------------------------------------------------------
    # PREPARE DATA
    # --------------------------------------------------------

    ml_df = df.copy()

    # Remove customer ID
    ml_df = ml_df.drop(
        columns=["customerID"],
        errors="ignore"
    )

    # Convert target
    ml_df["Churn"] = ml_df[
        "Churn"
    ].map({
        "No": 0,
        "Yes": 1
    })

    # Remove rows with missing target
    ml_df = ml_df.dropna(
        subset=["Churn"]
    )

    # Features
    X = ml_df.drop(
        columns=["Churn"]
    )

    # Target
    y = ml_df["Churn"]

    # --------------------------------------------------------
    # FEATURE TYPES
    # --------------------------------------------------------

    numerical_features = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    categorical_features = [
        column
        for column in X.columns
        if column not in numerical_features
    ]

    # --------------------------------------------------------
    # NUMERICAL PIPELINE
    # --------------------------------------------------------

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # --------------------------------------------------------
    # CATEGORICAL PIPELINE
    # --------------------------------------------------------

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    # --------------------------------------------------------
    # PREPROCESSOR
    # --------------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numerical_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ]
    )

    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    random_state=42
                )
            )
        ]
    )

    # --------------------------------------------------------
    # TRAIN TEST SPLIT
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    with st.spinner(
        "Training Logistic Regression model..."
    ):

        model.fit(
            X_train,
            y_train
        )

    st.success(
        "Model trained successfully!"
    )

    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    y_pred = model.predict(
        X_test
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    # --------------------------------------------------------
    # METRIC DISPLAY
    # --------------------------------------------------------

    st.subheader(
        "📈 Model Performance"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Precision",
            f"{precision * 100:.2f}%"
        )

    with col3:
        st.metric(
            "Recall",
            f"{recall * 100:.2f}%"
        )

    with col4:
        st.metric(
            "F1 Score",
            f"{f1 * 100:.2f}%"
        )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    st.subheader(
        "🔲 Confusion Matrix"
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[
            "No Churn",
            "Churn"
        ],
        yticklabels=[
            "No Churn",
            "Churn"
        ],
        ax=ax
    )

    ax.set_xlabel(
        "Predicted"
    )

    ax.set_ylabel(
        "Actual"
    )

    ax.set_title(
        "Customer Churn Confusion Matrix"
    )

    st.pyplot(fig)

    plt.close(fig)

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    st.subheader(
        "📋 Classification Report"
    )

    report = classification_report(
        y_test,
        y_pred,
        target_names=[
            "No Churn",
            "Churn"
        ],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(
        report
    ).transpose()

    st.dataframe(
        report_df.round(3),
        use_container_width=True
    )

# ============================================================
# CUSTOMER PREDICTION
# ============================================================

elif page == "Customer Prediction":

    st.header(
        "🔮 Predict Customer Churn"
    )

    st.write(
        "Enter customer information below to predict "
        "whether the customer is likely to churn."
    )

    # --------------------------------------------------------
    # PREPARE DATA
    # --------------------------------------------------------

    ml_df = df.copy()

    ml_df = ml_df.drop(
        columns=["customerID"],
        errors="ignore"
    )

    ml_df["Churn"] = ml_df[
        "Churn"
    ].map({
        "No": 0,
        "Yes": 1
    })

    ml_df = ml_df.dropna(
        subset=["Churn"]
    )

    X = ml_df.drop(
        columns=["Churn"]
    )

    y = ml_df["Churn"]

    # --------------------------------------------------------
    # FEATURE TYPES
    # --------------------------------------------------------

    numerical_features = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    categorical_features = [
        column
        for column in X.columns
        if column not in numerical_features
    ]

    # --------------------------------------------------------
    # PIPELINES
    # --------------------------------------------------------

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                )
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numerical_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ]
    )

    model = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    random_state=42
                )
            )
        ]
    )

    # Train using complete dataset
    model.fit(
        X,
        y
    )

    # --------------------------------------------------------
    # CUSTOMER INPUT
    # --------------------------------------------------------

    st.subheader(
        "👤 Customer Information"
    )

    col1, col2 = st.columns(2)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1]
        )

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=100,
            value=12
        )

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            [
                "Yes",
                "No",
                "No phone service"
            ]
        )

        internet_service = st.selectbox(
            "Internet Service",
            [
                "DSL",
                "Fiber optic",
                "No"
            ]
        )

        online_security = st.selectbox(
            "Online Security",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        online_backup = st.selectbox(
            "Online Backup",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

    with col2:

        device_protection = st.selectbox(
            "Device Protection",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        tech_support = st.selectbox(
            "Tech Support",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            [
                "Yes",
                "No",
                "No internet service"
            ]
        )

        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            [
                "Yes",
                "No"
            ]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=1000.0
        )

    # --------------------------------------------------------
    # CREATE CUSTOMER DATAFRAME
    # --------------------------------------------------------

    customer_data = pd.DataFrame({

        "gender": [gender],

        "SeniorCitizen": [
            senior_citizen
        ],

        "Partner": [
            partner
        ],

        "Dependents": [
            dependents
        ],

        "tenure": [
            tenure
        ],

        "PhoneService": [
            phone_service
        ],

        "MultipleLines": [
            multiple_lines
        ],

        "InternetService": [
            internet_service
        ],

        "OnlineSecurity": [
            online_security
        ],

        "OnlineBackup": [
            online_backup
        ],

        "DeviceProtection": [
            device_protection
        ],

        "TechSupport": [
            tech_support
        ],

        "StreamingTV": [
            streaming_tv
        ],

        "StreamingMovies": [
            streaming_movies
        ],

        "Contract": [
            contract
        ],

        "PaperlessBilling": [
            paperless_billing
        ],

        "PaymentMethod": [
            payment_method
        ],

        "MonthlyCharges": [
            monthly_charges
        ],

        "TotalCharges": [
            total_charges
        ]
    })

    # --------------------------------------------------------
    # PREDICT BUTTON
    # --------------------------------------------------------

    st.markdown("---")

    if st.button(
        "🔮 Predict Customer Churn",
        type="primary",
        use_container_width=True
    ):

        prediction = model.predict(
            customer_data
        )[0]

        probability = model.predict_proba(
            customer_data
        )[0][1]

        churn_probability = (
            probability * 100
        )

        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        st.subheader(
            "🎯 Prediction Result"
        )

        if prediction == 1:

            st.error(
                "⚠️ HIGH RISK: Customer is likely to CHURN."
            )

            st.metric(
                "Churn Probability",
                f"{churn_probability:.2f}%"
            )

            st.warning(
                "Recommended Action: Consider offering "
                "retention benefits, discounts, improved "
                "support, or a better service plan."
            )

        else:

            st.success(
                "✅ LOW RISK: Customer is unlikely to CHURN."
            )

            st.metric(
                "Churn Probability",
                f"{churn_probability:.2f}%"
            )

            st.info(
                "Recommended Action: Continue good service "
                "and maintain customer engagement."
            )

        # ----------------------------------------------------
        # PROBABILITY BAR
        # ----------------------------------------------------

        st.subheader(
            "Churn Probability"
        )

        st.progress(
            int(churn_probability)
        )

        st.write(
            f"**{churn_probability:.2f}% probability of churn**"
        )

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Customer Churn Prediction | "
    "Python • Pandas • NumPy • Scikit-learn • Streamlit"
)