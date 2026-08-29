import streamlit as st
import pandas as pd
import joblib
import json

from risk_engine import assess_risk


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Risk Manager",
    page_icon="🛡️",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #777777;
        margin-bottom: 25px;
    }

    .risk-card {
        padding: 18px;
        border-radius: 14px;
        text-align: center;
        margin-bottom: 10px;
        min-height: 125px;
    }

    .risk-card h3 {
        margin-bottom: 8px;
    }

    .risk-card h2 {
        margin: 5px 0;
        font-size: 28px;
    }

    .risk-card p {
        margin: 0;
        font-size: 14px;
    }

    .low-card {
        background-color: #e8f5e9;
        border: 1px solid #a5d6a7;
    }

    .medium-card {
        background-color: #fff8e1;
        border: 1px solid #ffe082;
    }

    .high-card {
        background-color: #fff3e0;
        border: 1px solid #ffcc80;
    }

    .very-high-card {
        background-color: #ffebee;
        border: 1px solid #ef9a9a;
    }

    .footer {
        text-align: center;
        color: #777777;
        padding: 30px;
        font-size: 14px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# TITLE
# ============================================================

st.markdown(
    '<div class="main-title">🛡️ AI Risk Manager</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered fraud risk assessment using Machine Learning'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# LOAD DATASET
# ============================================================

@st.cache_data
def load_dataset():

    # Use the full dataset when running locally.
    full_dataset_path = "data/ieee_cis/creditcard.csv"

    # Use the smaller deployment dataset on Streamlit Cloud.
    sample_dataset_path = "data/sample_transactions.csv"

    try:
        return pd.read_csv(full_dataset_path)

    except FileNotFoundError:
        return pd.read_csv(sample_dataset_path)


try:

    df = load_dataset()

except Exception as error:

    st.error(
        f"Unable to load dataset: {error}"
    )

    st.stop()


st.success(
    "AI Risk Manager loaded successfully!"
)

st.info(
    f"Dataset contains {len(df):,} transactions."
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    return joblib.load(
        "models/fraud_model.pkl"
    )


try:

    model = load_model()

except Exception as error:

    st.error(
        f"Unable to load fraud model: {error}"
    )

    st.stop()


# ============================================================
# LOAD TEST METRICS
# ============================================================

metrics = None

try:

    with open(
        "models/test_metrics.json",
        "r"
    ) as file:

        metrics = json.load(file)

except Exception:

    metrics = None


# ============================================================
# LOAD CONFUSION MATRIX
# ============================================================

confusion_data = None

try:

    with open(
        "models/confusion_matrix.json",
        "r"
    ) as file:

        confusion_data = json.load(file)

except Exception:

    confusion_data = None


# ============================================================
# PREPARE FEATURES
# ============================================================

X_all = df.drop(
    "Class",
    axis=1
)


# ============================================================
# MODEL PREDICTIONS
# ============================================================

@st.cache_data
def generate_predictions(
    feature_data
):

    return model.predict_proba(
        feature_data
    )[:, 1]


all_probabilities = generate_predictions(
    X_all
)


# ============================================================
# RISK LEVEL FUNCTION
# ============================================================

def get_risk_level(
    probability
):

    if probability < 0.20:

        return "LOW"

    elif probability < 0.50:

        return "MEDIUM"

    elif probability < 0.80:

        return "HIGH"

    else:

        return "VERY HIGH"


# ============================================================
# RISK DISTRIBUTION
# ============================================================

risk_categories = [
    get_risk_level(
        probability
    )
    for probability in all_probabilities
]


risk_distribution = pd.Series(
    risk_categories
).value_counts()


risk_order = [
    "LOW",
    "MEDIUM",
    "HIGH",
    "VERY HIGH"
]


risk_distribution = risk_distribution.reindex(
    risk_order,
    fill_value=0
)


# ============================================================
# BASIC STATISTICS
# ============================================================

total_transactions = len(df)

fraud_transactions = int(
    df["Class"].sum()
)

high_risk_transactions = int(
    (all_probabilities >= 0.50).sum()
)

very_high_risk_transactions = int(
    (all_probabilities >= 0.80).sum()
)


# ============================================================
# RISK OVERVIEW
# ============================================================

st.header(
    "📌 Risk Overview"
)


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Total Transactions",
        f"{total_transactions:,}"
    )


with col2:

    st.metric(
        "Fraud Transactions",
        f"{fraud_transactions:,}"
    )


with col3:

    st.metric(
        "High Risk",
        f"{high_risk_transactions:,}"
    )


with col4:

    st.metric(
        "Very High Risk",
        f"{very_high_risk_transactions:,}"
    )


# ============================================================
# TRANSACTION ANALYSIS
# ============================================================

st.header(
    "🔍 Transaction Analysis"
)


transaction_index = st.number_input(
    "Enter Transaction Index",
    min_value=0,
    max_value=len(df) - 1,
    value=6108,
    step=1
)


analyze_button = st.button(
    "🔎 Analyze Transaction",
    type="primary",
    use_container_width=True
)


# ============================================================
# TRANSACTION ANALYSIS RESULT
# ============================================================

if analyze_button:

    transaction = df.iloc[
        [transaction_index]
    ].copy()


    transaction_features = transaction.drop(
        "Class",
        axis=1
    )


    # --------------------------------------------------------
    # Risk Engine
    # --------------------------------------------------------

    try:

        result = assess_risk(
            transaction_features
        )

    except Exception as error:

        st.error(
            f"Risk assessment failed: {error}"
        )

        st.stop()


    probability = float(
        result["fraud_probability"]
    )


    risk_score = float(
        result["risk_score"]
    )


    risk_level = result[
        "risk_level"
    ]


    recommendation = result[
        "recommendation"
    ]


    # ========================================================
    # RISK ASSESSMENT
    # ========================================================

    st.header(
        "📊 Risk Assessment"
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Fraud Probability",
            f"{probability * 100:.2f}%"
        )


    with col2:

        st.metric(
            "Risk Score",
            f"{risk_score:.2f} / 100"
        )


    with col3:

        st.metric(
            "Risk Level",
            risk_level
        )


    # ========================================================
    # RISK SCORE
    # ========================================================

    st.subheader(
        "🎯 Risk Score"
    )


    st.progress(
        min(
            max(
                risk_score / 100,
                0.0
            ),
            1.0
        )
    )


    st.markdown(
        f"### {risk_score:.2f} / 100"
    )


    # ========================================================
    # RECOMMENDATION
    # ========================================================

    if risk_level == "LOW":

        st.success(
            f"✅ Recommendation: {recommendation}"
        )

    elif risk_level == "MEDIUM":

        st.warning(
            f"⚠️ Recommendation: {recommendation}"
        )

    else:

        st.error(
            f"🚨 Recommendation: {recommendation}"
        )


    # ========================================================
    # DATASET VERIFICATION
    # ========================================================

    st.subheader(
        "🔎 Dataset Verification"
    )


    actual_status = int(
        transaction["Class"].iloc[0]
    )


    if actual_status == 1:

        st.error(
            "Actual Dataset Status: FRAUD"
        )

    else:

        st.success(
            "Actual Dataset Status: LEGITIMATE"
        )


    # ========================================================
    # TRANSACTION DATA
    # ========================================================

    with st.expander(
        "📋 View Transaction Data"
    ):

        st.dataframe(
            transaction_features,
            use_container_width=True,
            hide_index=True
        )


    # ========================================================
    # MODEL FEATURE IMPORTANCE
    # ========================================================

    st.header(
        "🔬 Model Feature Importance"
    )


    st.caption(
        "These are model-level feature importances. "
        "They do not prove that a feature caused this "
        "individual transaction to be classified as fraud."
    )


    feature_importance = pd.DataFrame(
        {
            "Feature": X_all.columns,
            "Importance": model.feature_importances_
        }
    )


    feature_importance = (
        feature_importance
        .sort_values(
            by="Importance",
            ascending=False
        )
        .head(10)
    )


    st.bar_chart(
        feature_importance.set_index(
            "Feature"
        ),
        use_container_width=True
    )


    # ========================================================
    # INDIVIDUAL TRANSACTION ANOMALY ANALYSIS
    # ========================================================

    st.header(
        "📊 Transaction Anomaly Analysis"
    )


    st.caption(
        "Features whose values differ most from the "
        "median values of legitimate transactions."
    )


    legitimate_df = df[
        df["Class"] == 0
    ]


    legitimate_features = legitimate_df.drop(
        "Class",
        axis=1
    )


    selected_values = (
        transaction_features.iloc[0]
    )


    legitimate_medians = (
        legitimate_features.median()
    )


    anomaly_df = pd.DataFrame(
        {
            "Feature":
                transaction_features.columns,

            "Transaction Value": [
                selected_values[feature]
                for feature
                in transaction_features.columns
            ],

            "Legitimate Median": [
                legitimate_medians[feature]
                for feature
                in transaction_features.columns
            ]
        }
    )


    anomaly_df["Difference"] = (
        anomaly_df["Transaction Value"]
        - anomaly_df["Legitimate Median"]
    )


    anomaly_df["Absolute Difference"] = (
        anomaly_df["Difference"].abs()
    )


    anomaly_df = (
        anomaly_df
        .sort_values(
            by="Absolute Difference",
            ascending=False
        )
        .head(10)
    )


    anomaly_display = anomaly_df[
        [
            "Feature",
            "Transaction Value",
            "Legitimate Median",
            "Difference"
        ]
    ].copy()


    anomaly_display[
        [
            "Transaction Value",
            "Legitimate Median",
            "Difference"
        ]
    ] = anomaly_display[
        [
            "Transaction Value",
            "Legitimate Median",
            "Difference"
        ]
    ].round(4)


    st.dataframe(
        anomaly_display,
        use_container_width=True,
        hide_index=True
    )


    # ========================================================
    # SHAP EXPLANATION
    # ========================================================

    st.header(
        "🧠 AI Decision Explanation"
    )


    st.caption(
        "SHAP explains how individual features influence "
        "the Random Forest model's prediction for this "
        "specific transaction."
    )


    try:

        import shap


        explainer = shap.TreeExplainer(
            model
        )


        shap_values = explainer.shap_values(
            transaction_features
        )


        # ----------------------------------------------------
        # Handle different SHAP versions
        # ----------------------------------------------------

        if isinstance(
            shap_values,
            list
        ):

            if len(shap_values) == 2:

                transaction_shap = (
                    shap_values[1][0]
                )

            else:

                transaction_shap = (
                    shap_values[0][0]
                )

        else:

            shap_array = shap_values


            if len(
                shap_array.shape
            ) == 3:

                transaction_shap = (
                    shap_array[0, :, 1]
                )

            else:

                transaction_shap = (
                    shap_array[0]
                )


        # ----------------------------------------------------
        # SHAP DataFrame
        # ----------------------------------------------------

        shap_df = pd.DataFrame(
            {
                "Feature":
                    transaction_features.columns,

                "SHAP Value":
                    transaction_shap,

                "Feature Value":
                    transaction_features.iloc[0].values
            }
        )


        shap_df["Absolute SHAP"] = (
            shap_df["SHAP Value"].abs()
        )


        shap_df = shap_df.sort_values(
            by="Absolute SHAP",
            ascending=False
        )


        # ----------------------------------------------------
        # Top SHAP features
        # ----------------------------------------------------

        top_shap = shap_df.head(
            10
        ).copy()


        top_shap["Direction"] = (
            top_shap["SHAP Value"]
            .apply(
                lambda value:
                "🔴 Increases fraud risk"
                if value > 0
                else
                "🟢 Decreases fraud risk"
            )
        )


        shap_display = top_shap[
            [
                "Feature",
                "Feature Value",
                "SHAP Value",
                "Direction"
            ]
        ].copy()


        shap_display[
            [
                "Feature Value",
                "SHAP Value"
            ]
        ] = shap_display[
            [
                "Feature Value",
                "SHAP Value"
            ]
        ].round(4)


        st.dataframe(
            shap_display,
            use_container_width=True,
            hide_index=True
        )


        # ----------------------------------------------------
        # Increasing risk
        # ----------------------------------------------------

        st.subheader(
            "🔴 Features Increasing Fraud Risk"
        )


        risk_increasing = (
            shap_df[
                shap_df["SHAP Value"] > 0
            ]
            .sort_values(
                by="SHAP Value",
                ascending=False
            )
            .head(5)
        )


        if not risk_increasing.empty:

            increasing_chart = (
                risk_increasing[
                    [
                        "Feature",
                        "SHAP Value"
                    ]
                ]
                .sort_values(
                    by="SHAP Value"
                )
                .set_index(
                    "Feature"
                )
            )


            st.bar_chart(
                increasing_chart,
                use_container_width=True
            )

        else:

            st.success(
                "No positive SHAP values were found."
            )


        # ----------------------------------------------------
        # Decreasing risk
        # ----------------------------------------------------

        st.subheader(
            "🟢 Features Decreasing Fraud Risk"
        )


        risk_decreasing = (
            shap_df[
                shap_df["SHAP Value"] < 0
            ]
            .copy()
        )


        if not risk_decreasing.empty:

            risk_decreasing = (
                risk_decreasing
                .sort_values(
                    by="Absolute SHAP",
                    ascending=False
                )
                .head(5)
            )


            decrease_chart = (
                risk_decreasing[
                    [
                        "Feature",
                        "SHAP Value"
                    ]
                ]
                .sort_values(
                    by="SHAP Value"
                )
                .set_index(
                    "Feature"
                )
            )


            st.bar_chart(
                decrease_chart,
                use_container_width=True
            )

        else:

            st.info(
                "No negative SHAP values were found."
            )


        st.info(
            "Positive SHAP values push the model toward "
            "the fraud class. Negative SHAP values push "
            "the model toward the legitimate class."
        )


    except Exception as error:

        st.warning(
            "SHAP explanation could not be generated."
        )

        st.caption(
            f"Technical details: {error}"
        )


# ============================================================
# RISK DISTRIBUTION
# ============================================================

st.header(
    "📊 Risk Distribution"
)


st.caption(
    "Distribution of all transactions based on "
    "predicted fraud probability."
)


low_count = int(
    risk_distribution["LOW"]
)

medium_count = int(
    risk_distribution["MEDIUM"]
)

high_count = int(
    risk_distribution["HIGH"]
)

very_high_count = int(
    risk_distribution["VERY HIGH"]
)


low_percentage = (
    low_count / total_transactions
) * 100

medium_percentage = (
    medium_count / total_transactions
) * 100

high_percentage = (
    high_count / total_transactions
) * 100

very_high_percentage = (
    very_high_count / total_transactions
) * 100


# ============================================================
# RISK CARDS
# ============================================================

st.subheader(
    "Risk Categories"
)

col1, col2, col3, col4 = st.columns(4)


with col1:

    st.markdown(
        "### 🟢 LOW"
    )

    st.metric(
        "Transactions",
        f"{low_count:,}"
    )

    st.caption(
        f"{low_percentage:.2f}% of all transactions"
    )


with col2:

    st.markdown(
        "### 🟡 MEDIUM"
    )

    st.metric(
        "Transactions",
        f"{medium_count:,}"
    )

    st.caption(
        f"{medium_percentage:.2f}% of all transactions"
    )


with col3:

    st.markdown(
        "### 🟠 HIGH"
    )

    st.metric(
        "Transactions",
        f"{high_count:,}"
    )

    st.caption(
        f"{high_percentage:.2f}% of all transactions"
    )


with col4:

    st.markdown(
        "### 🔴 VERY HIGH"
    )

    st.metric(
        "Transactions",
        f"{very_high_count:,}"
    )

    st.caption(
        f"{very_high_percentage:.2f}% of all transactions"
    )


# ============================================================
# RISK DISTRIBUTION TABLE
# ============================================================

st.subheader(
    "Risk Distribution Details"
)


risk_details_df = pd.DataFrame(
    {
        "Risk Level": [
            "🟢 LOW",
            "🟡 MEDIUM",
            "🟠 HIGH",
            "🔴 VERY HIGH"
        ],

        "Transactions": [
            low_count,
            medium_count,
            high_count,
            very_high_count
        ],

        "Percentage": [
            f"{low_percentage:.2f}%",
            f"{medium_percentage:.2f}%",
            f"{high_percentage:.2f}%",
            f"{very_high_percentage:.2f}%"
        ],

        "Probability Range": [
            "< 20%",
            "20% – < 50%",
            "50% – < 80%",
            "≥ 80%"
        ]
    }
)


st.dataframe(
    risk_details_df,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# RISK LEVEL COMPARISON
# ============================================================

st.subheader(
    "Risk Level Comparison"
)


risk_chart_df = pd.DataFrame(
    {
        "Risk Level": [
            "LOW",
            "MEDIUM",
            "HIGH",
            "VERY HIGH"
        ],

        "Transactions": [
            low_count,
            medium_count,
            high_count,
            very_high_count
        ]
    }
)


st.bar_chart(
    risk_chart_df.set_index(
        "Risk Level"
    ),
    use_container_width=True
)


# ============================================================
# MODEL PERFORMANCE
# ============================================================

st.header(
    "📈 Model Performance"
)


if metrics is not None:

    precision = float(
        metrics["precision"]
    )

    recall = float(
        metrics["recall"]
    )

    f1_value = float(
        metrics["f1_score"]
    )

    pr_auc = float(
        metrics["pr_auc"]
    )


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "Precision",
            f"{precision * 100:.2f}%"
        )


    with col2:

        st.metric(
            "Recall",
            f"{recall * 100:.2f}%"
        )


    with col3:

        st.metric(
            "F1 Score",
            f"{f1_value * 100:.2f}%"
        )


    with col4:

        st.metric(
            "PR-AUC",
            f"{pr_auc * 100:.2f}%"
        )

else:

    st.warning(
        "Model performance metrics were not found."
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

st.header(
    "📊 Confusion Matrix"
)


if confusion_data is not None:

    true_negative = int(
        confusion_data["true_negative"]
    )

    false_positive = int(
        confusion_data["false_positive"]
    )

    false_negative = int(
        confusion_data["false_negative"]
    )

    true_positive = int(
        confusion_data["true_positive"]
    )


    confusion_df = pd.DataFrame(
        [
            [
                true_negative,
                false_positive
            ],

            [
                false_negative,
                true_positive
            ]
        ],

        index=[
            "Actual Legitimate",
            "Actual Fraud"
        ],

        columns=[
            "Predicted Legitimate",
            "Predicted Fraud"
        ]
    )


    st.dataframe(
        confusion_df,
        use_container_width=True
    )


    col1, col2, col3, col4 = st.columns(4)


    with col1:

        st.metric(
            "True Negatives",
            f"{true_negative:,}"
        )


    with col2:

        st.metric(
            "False Positives",
            f"{false_positive:,}"
        )


    with col3:

        st.metric(
            "False Negatives",
            f"{false_negative:,}"
        )


    with col4:

        st.metric(
            "True Positives",
            f"{true_positive:,}"
        )


    # ========================================================
    # ILLUSTRATIVE FALSE-POSITIVE COST
    # ========================================================

    st.subheader(
        "💰 False-Positive Cost Analysis"
    )


    st.caption(
        "Illustrative estimate for operational impact. "
        "This is not an actual Razorpay cost."
    )


    cost_per_false_positive = 100


    estimated_false_positive_cost = (
        false_positive
        * cost_per_false_positive
    )


    col1, col2 = st.columns(2)


    with col1:

        st.metric(
            "False Positives",
            f"{false_positive:,}"
        )


    with col2:

        st.metric(
            "Estimated Cost",
            f"₹{estimated_false_positive_cost:,}"
        )


    st.info(
        f"Assumption: ₹{cost_per_false_positive} "
        f"per false positive. "
        f"With {false_positive:,} false positives, "
        f"the illustrative cost is "
        f"₹{estimated_false_positive_cost:,}."
    )

else:

    st.warning(
        "Confusion matrix data was not found."
    )


# ============================================================
# TOP HIGH-RISK TRANSACTIONS
# ============================================================

st.header(
    "🚨 Top High-Risk Transactions"
)


top_risk_df = pd.DataFrame(
    {
        "Transaction Index":
            df.index,

        "Fraud Probability":
            all_probabilities,

        "Actual Status":
            df["Class"].map(
                {
                    0: "LEGITIMATE",
                    1: "FRAUD"
                }
            )
    }
)


top_risk_df["Risk Score"] = (
    top_risk_df["Fraud Probability"]
    * 100
)


top_risk_df["Risk Level"] = (
    top_risk_df["Fraud Probability"]
    .apply(get_risk_level)
)


top_risk_df = top_risk_df.sort_values(
    by="Fraud Probability",
    ascending=False
)


top_10 = top_risk_df.head(
    10
).copy()


top_10["Fraud Probability"] = (
    top_10["Fraud Probability"]
    * 100
).round(2)


top_10["Risk Score"] = (
    top_10["Risk Score"]
    .round(2)
)


top_10 = top_10.rename(
    columns={
        "Fraud Probability":
            "Fraud Probability (%)"
    }
)


st.dataframe(
    top_10[
        [
            "Transaction Index",
            "Fraud Probability (%)",
            "Risk Score",
            "Risk Level",
            "Actual Status"
        ]
    ],
    use_container_width=True,
    hide_index=True
)


# ============================================================
# RISK TRANSACTION EXPLORER
# ============================================================

st.header(
    "🔎 Risk Transaction Explorer"
)


st.caption(
    "Filter and investigate transactions using "
    "the model's predicted risk level."
)


# ------------------------------------------------------------
# Filter controls
# ------------------------------------------------------------

filter_col1, filter_col2 = st.columns(
    2
)


with filter_col1:

    selected_risk = st.selectbox(
        "Select Risk Level",
        [
            "ALL",
            "LOW",
            "MEDIUM",
            "HIGH",
            "VERY HIGH"
        ]
    )


with filter_col2:

    search_transaction = st.text_input(
        "🔍 Search Transaction Index",
        placeholder="Example: 6108"
    )


# ------------------------------------------------------------
# Create explorer dataframe
# ------------------------------------------------------------

explorer_df = pd.DataFrame(
    {
        "Transaction Index":
            df.index,

        "Fraud Probability":
            all_probabilities,

        "Risk Score":
            all_probabilities * 100,

        "Risk Level":
            risk_categories,

        "Actual Status":
            df["Class"].map(
                {
                    0: "LEGITIMATE",
                    1: "FRAUD"
                }
            )
    }
)


# ------------------------------------------------------------
# Apply risk filter
# ------------------------------------------------------------

if selected_risk != "ALL":

    explorer_df = explorer_df[
        explorer_df["Risk Level"]
        == selected_risk
    ]


# ------------------------------------------------------------
# Apply transaction search
# ------------------------------------------------------------

if search_transaction.strip():

    try:

        search_index = int(
            search_transaction.strip()
        )


        explorer_df = explorer_df[
            explorer_df["Transaction Index"]
            == search_index
        ]

    except ValueError:

        st.warning(
            "Please enter a valid transaction index."
        )


# ------------------------------------------------------------
# Format probability and score
# ------------------------------------------------------------

explorer_df["Fraud Probability"] = (
    explorer_df["Fraud Probability"]
    * 100
)


explorer_df["Fraud Probability"] = (
    explorer_df["Fraud Probability"]
    .round(2)
)


explorer_df["Risk Score"] = (
    explorer_df["Risk Score"]
    .round(2)
)


explorer_df = explorer_df.rename(
    columns={
        "Fraud Probability":
            "Fraud Probability (%)"
    }
)


# ------------------------------------------------------------
# Results summary
# ------------------------------------------------------------

st.subheader(
    "Explorer Results"
)


result_col1, result_col2, result_col3 = st.columns(
    3
)


with result_col1:

    st.metric(
        "Matching Transactions",
        f"{len(explorer_df):,}"
    )


with result_col2:

    fraud_matches = int(
        (
            explorer_df["Actual Status"]
            == "FRAUD"
        ).sum()
    )


    st.metric(
        "Actual Fraud",
        f"{fraud_matches:,}"
    )


with result_col3:

    if len(explorer_df) > 0:

        highest_probability = (
            explorer_df[
                "Fraud Probability (%)"
            ].max()
        )

    else:

        highest_probability = 0


    st.metric(
        "Highest Probability",
        f"{highest_probability:.2f}%"
    )


# ------------------------------------------------------------
# Pagination
# ------------------------------------------------------------

rows_per_page = 10


if len(explorer_df) > 0:

    total_pages = (
        len(explorer_df)
        + rows_per_page
        - 1
    ) // rows_per_page


    page_col1, page_col2 = st.columns(
        [3, 1]
    )


    with page_col1:

        page_number = st.number_input(
            "Page",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1
        )


    with page_col2:

        st.write(
            f"of {total_pages} pages"
        )


    start_index = (
        page_number - 1
    ) * rows_per_page


    end_index = (
        start_index
        + rows_per_page
    )


    page_data = explorer_df.iloc[
        start_index:end_index
    ]


    st.dataframe(
        page_data[
            [
                "Transaction Index",
                "Fraud Probability (%)",
                "Risk Score",
                "Risk Level",
                "Actual Status"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

else:

    st.info(
        "No transactions match the selected filters."
    )


# ============================================================
# DOWNLOAD FILTERED REPORT
# ============================================================

st.subheader(
    "📥 Download Filtered Risk Report"
)


download_data = explorer_df[
    [
        "Transaction Index",
        "Fraud Probability (%)",
        "Risk Score",
        "Risk Level",
        "Actual Status"
    ]
].to_csv(
    index=False
)


st.download_button(
    label="📥 Download Filtered CSV",
    data=download_data,
    file_name="filtered_risk_report.csv",
    mime="text/csv",
    use_container_width=True
)


# ============================================================
# ANALYTICS DASHBOARD
# ============================================================

st.header(
    "📊 Analytics Dashboard"
)


st.caption(
    "Statistical overview of transactions in the dataset."
)


# ============================================================
# TRANSACTION STATUS
# ============================================================

legitimate_count = int(
    (
        df["Class"] == 0
    ).sum()
)


fraud_count = int(
    (
        df["Class"] == 1
    ).sum()
)


status_df = pd.DataFrame(
    {
        "Status": [
            "Legitimate",
            "Fraud"
        ],

        "Transactions": [
            legitimate_count,
            fraud_count
        ]
    }
)


st.subheader(
    "Transaction Status"
)


st.bar_chart(
    status_df.set_index(
        "Status"
    ),
    use_container_width=True
)


# ============================================================
# TRANSACTION PERCENTAGE
# ============================================================

legitimate_percentage = (
    legitimate_count
    / total_transactions
) * 100


fraud_percentage = (
    fraud_count
    / total_transactions
) * 100


percentage_df = pd.DataFrame(
    {
        "Status": [
            "Legitimate",
            "Fraud"
        ],

        "Percentage": [
            legitimate_percentage,
            fraud_percentage
        ]
    }
)


st.subheader(
    "Transaction Percentage"
)


st.dataframe(
    percentage_df,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# TRANSACTION AMOUNT ANALYSIS
# ============================================================

st.subheader(
    "💰 Transaction Amount Analysis"
)


average_amount = df[
    "Amount"
].mean()


median_amount = df[
    "Amount"
].median()


maximum_amount = df[
    "Amount"
].max()


minimum_amount = df[
    "Amount"
].min()


col1, col2, col3, col4 = st.columns(4)


with col1:

    st.metric(
        "Average Amount",
        f"{average_amount:,.2f}"
    )


with col2:

    st.metric(
        "Median Amount",
        f"{median_amount:,.2f}"
    )


with col3:

    st.metric(
        "Maximum Amount",
        f"{maximum_amount:,.2f}"
    )


with col4:

    st.metric(
        "Minimum Amount",
        f"{minimum_amount:,.2f}"
    )


# ============================================================
# AVERAGE AMOUNT BY TYPE
# ============================================================

st.subheader(
    "💳 Average Amount by Transaction Type"
)


legitimate_average = df.loc[
    df["Class"] == 0,
    "Amount"
].mean()


fraud_average = df.loc[
    df["Class"] == 1,
    "Amount"
].mean()


amount_comparison_df = pd.DataFrame(
    {
        "Transaction Type": [
            "Legitimate",
            "Fraud"
        ],

        "Average Amount": [
            legitimate_average,
            fraud_average
        ]
    }
)


st.bar_chart(
    amount_comparison_df.set_index(
        "Transaction Type"
    ),
    use_container_width=True
)


# ============================================================
# HIGH-RISK STATISTICS
# ============================================================

st.subheader(
    "🚨 High-Risk Statistics"
)


col1, col2, col3 = st.columns(3)


with col1:

    st.metric(
        "Medium Risk",
        f"{medium_count:,}"
    )


with col2:

    st.metric(
        "High Risk",
        f"{high_count:,}"
    )


with col3:

    st.metric(
        "Very High Risk",
        f"{very_high_count:,}"
    )


# ============================================================
# FRAUD TRANSACTION STATISTICS
# ============================================================

st.subheader(
    "🔴 Fraud Transaction Statistics"
)


fraud_transactions_df = df[
    df["Class"] == 1
]


fraud_total_amount = (
    fraud_transactions_df["Amount"]
    .sum()
)


fraud_average_amount = (
    fraud_transactions_df["Amount"]
    .mean()
)


col1, col2 = st.columns(2)


with col1:

    st.metric(
        "Total Fraud Amount",
        f"{fraud_total_amount:,.2f}"
    )


with col2:

    st.metric(
        "Average Fraud Amount",
        f"{fraud_average_amount:,.2f}"
    )


# ============================================================
# DATASET SUMMARY
# ============================================================

st.subheader(
    "📋 Dataset Summary"
)


summary_df = pd.DataFrame(
    {
        "Metric": [
            "Total Transactions",
            "Legitimate Transactions",
            "Fraud Transactions",
            "Fraud Percentage",
            "Average Transaction Amount",
            "Average Fraud Amount",
            "High Risk Transactions",
            "Very High Risk Transactions"
        ],

        "Value": [
            f"{total_transactions:,}",
            f"{legitimate_count:,}",
            f"{fraud_count:,}",
            f"{fraud_percentage:.2f}%",
            f"{average_amount:,.2f}",
            f"{fraud_average_amount:,.2f}",
            f"{high_risk_transactions:,}",
            f"{very_high_risk_transactions:,}"
        ]
    }
)


st.dataframe(
    summary_df,
    use_container_width=True,
    hide_index=True
)


# ============================================================
# UNDERSTANDING THE RESULTS
# ============================================================

st.header(
    "💡 Understanding the Results"
)


with st.expander(
    "What do these metrics mean?"
):

    st.markdown(
        """
        **Precision**

        Precision tells us how many transactions predicted
        as fraud were actually fraud.

        **Recall**

        Recall tells us how many actual fraud transactions
        were successfully detected.

        **F1 Score**

        F1 Score combines precision and recall into one
        balanced metric.

        **PR-AUC**

        PR-AUC measures the model's precision-recall
        performance and is especially useful for highly
        imbalanced fraud datasets.

        **Risk Score**

        The risk score converts fraud probability into a
        score from 0 to 100.

        **Risk Levels**

        🟢 LOW — probability below 20%

        🟡 MEDIUM — probability from 20% to below 50%

        🟠 HIGH — probability from 50% to below 80%

        🔴 VERY HIGH — probability of 80% or above

        **SHAP**

        SHAP values explain how individual features influence
        the Random Forest prediction for a particular
        transaction.

        Positive SHAP values push the prediction toward fraud.

        Negative SHAP values push the prediction toward
        legitimate.
        """
    )


st.markdown(
    """
    <div class="footer">

        🛡️ <b>AI Risk Manager</b>

        <br>

        Random Forest Fraud Detection

        <br><br>

        Machine-learning prototype for fraud risk assessment
        and portfolio use.

    </div>
    """,
    unsafe_allow_html=True
)