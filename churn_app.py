import streamlit as st
import pandas as pd
import joblib


# Load the trained XGBoost model
model = joblib.load("xgboost_churn_model.pkl")

# Load the training column names
model_columns = joblib.load("model_columns.pkl")


# App title
st.title("Customer Churn Prediction")

st.write(
    "Predict whether a bank customer is likely to churn "
    "using an XGBoost machine learning model."
)


# Customer information
st.subheader("Customer Information")


credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=850,
    value=650
)


geography = st.selectbox(
    "Geography",
    ["France", "Germany", "Spain"]
)


gender = st.selectbox(
    "Gender",
    ["Male", "Female"]
)


age = st.number_input(
    "Age",
    min_value=18,
    max_value=100,
    value=40
)


tenure = st.number_input(
    "Tenure",
    min_value=0,
    max_value=10,
    value=5
)


balance = st.number_input(
    "Balance",
    min_value=0.0,
    value=75000.0
)


num_products = st.number_input(
    "Number of Products",
    min_value=1,
    max_value=4,
    value=1
)


has_cr_card = st.selectbox(
    "Has Credit Card?",
    [0, 1]
)


is_active = st.selectbox(
    "Is Active Member?",
    [0, 1]
)


estimated_salary = st.number_input(
    "Estimated Salary",
    min_value=0.0,
    value=100000.0
)


# Prediction button
if st.button("Predict Churn"):

    # Create a DataFrame from user inputs
    customer = pd.DataFrame({
        "CreditScore": [credit_score],
        "Geography": [geography],
        "Gender": [gender],
        "Age": [age],
        "Tenure": [tenure],
        "Balance": [balance],
        "NumOfProducts": [num_products],
        "HasCrCard": [has_cr_card],
        "IsActiveMember": [is_active],
        "EstimatedSalary": [estimated_salary]
    })


    # Convert categorical features into numerical values
    customer = pd.get_dummies(
        customer,
        columns=["Geography", "Gender"],
        dtype=int
    )


    # Match the columns used during model training
    customer = customer.reindex(
        columns=model_columns,
        fill_value=0
    )


    # Predict churn probability
    probability = model.predict_proba(customer)[0][1]


    # Predict churn class
    prediction = model.predict(customer)[0]


    # Display prediction result
    st.subheader("Prediction Result")


    st.write(
        f"Churn Probability: **{probability * 100:.2f}%**"
    )


    # Display final prediction
    if prediction == 1:

        st.error(
            "⚠️ Customer is likely to churn"
        )

    else:

        st.success(
            "✅ Customer is likely to stay"
        )