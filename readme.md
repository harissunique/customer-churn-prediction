# 📊 Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.9-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-ML-green)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)

A Machine Learning web app that predicts whether a telecom customer
will churn using XGBoost, SMOTE, and SHAP explainability.

## 🔗 Live Demo
[👉 Click here to try the app](https://customer-churn-prediction-eadk6ipbqgprkuj698vmyj.streamlit.app/)

## 🛠️ Tech Stack
| Tool | Purpose |
|------|---------|
| Python | Core language |
| Pandas and NumPy | Data processing |
| XGBoost | ML model |
| SMOTE | Handle imbalanced data |
| SHAP | Model explainability |
| Streamlit | Web app deployment |

## 📊 Model Performance
| Metric | Score |
|--------|-------|
| Accuracy | 77% |
| F1 Score | 0.58 |
| Recall | 0.59 |
| ROC-AUC | 0.71 |

## 🔍 Key Insights
- Fiber optic internet users churn the most
- Month-to-month contract = highest churn risk
- High monthly charges increase churn probability
- New customers with low tenure leave more often

## 📁 Project Structure
churn_project/
├── data/
│   ├── telco_churn.csv
│   └── telco_churn_cleaned.csv
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_Cleaning.ipynb
│   ├── 03_Models.ipynb
│   ├── 04_SMOTE.ipynb
│   └── 05_SHAP.ipynb
├── app.py
├── requirements.txt
└── README.md

## 🚀 Run Locally
git clone https://github.com/harissunique/customer-churn-prediction
cd customer-churn-prediction
pip install -r requirements.txt
streamlit run app.py

## 👨‍💻 Built By
HARISHKUMAR R — Data Science Enthusiast

⭐ If you found this helpful, give it a star!