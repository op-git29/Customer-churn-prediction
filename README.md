# 🏦 Bank Customer Churn Prediction

An end-to-end machine learning project that predicts whether a bank customer is likely to churn (leave the bank), using exploratory data analysis, model comparison, explainability (SHAP), and a deployed **Streamlit** web app for real-time predictions.

---

## 📌 Project Overview

Customer churn is one of the most critical problems for banks — acquiring a new customer costs far more than retaining an existing one. This project builds a complete ML pipeline that:

- Explores and visualizes churn patterns across geography, age, product usage, and activity level
- Trains and compares **4 machine learning models**: Logistic Regression, Random Forest, XGBoost, and an Artificial Neural Network (ANN)
- Selects the best model based on **Recall, F1 Score, and ROC-AUC** (since catching churners matters more than raw accuracy)
- Explains model predictions using **SHAP** for feature importance and interpretability
- Deploys the final model as an **interactive Streamlit web app**

---

## 📊 Dataset

- **Source:** `churn_modelling.csv`
- **Size:** 10,000 customer records, 14 columns
- **Target variable:** `Exited` (1 = churned, 0 = retained)
- **Key features:** Credit Score, Geography, Gender, Age, Tenure, Balance, Number of Products, Has Credit Card, Is Active Member, Estimated Salary

---

## 🔍 Exploratory Data Analysis

- Checked for missing values and duplicates
- Analyzed churn rate across geography, gender, age, active membership, product count, and credit card ownership
- Visualized correlations between numerical features using a heatmap
- Compared balance and age distributions between churned and retained customers

---

## 🤖 Model Building & Comparison

Four models were trained and evaluated on Accuracy, Precision, Recall, F1 Score, and ROC-AUC:

| Model                | Highlights |
|-----------------------|------------|
| Logistic Regression   | Baseline linear model |
| Random Forest          | Highest accuracy |
| **XGBoost (Final Model)** | Best Recall, F1 Score & ROC-AUC |
| ANN (Keras)            | Deep learning benchmark |

### ✅ Why XGBoost was chosen
Since the goal is to correctly **identify customers likely to churn**, Recall and F1 Score matter more than raw accuracy:

- **Recall:** 48.16%
- **F1 Score:** 59.39%
- **ROC-AUC:** 0.8624

XGBoost outperformed all other models on these metrics, making it the most suitable choice for a churn-focused business objective.

---

## 🧠 Model Explainability (SHAP)

SHAP (SHapley Additive exPlanations) was used to interpret the XGBoost model's predictions and identify which features drive churn the most — improving trust and transparency for business stakeholders.

---

## 🗂️ Project Structure

```
bank-customer-churn-prediction/
├── churn_modelling.csv          # Dataset
├── Churn_Prediction.ipynb       # Full EDA + model training notebook
├── churn_app.py                 # Streamlit prediction app
├── xgboost_churn_model.pkl      # Trained XGBoost model
├── model_columns.pkl            # Feature columns used during training
├── requirements.txt             # Project dependencies
└── README.md
```

---

## 🛠️ Tech Stack

- **Language:** Python
- **Data Handling:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost, TensorFlow/Keras
- **Explainability:** SHAP
- **Deployment:** Streamlit
- **Model Persistence:** Joblib
