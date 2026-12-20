# Credit Card Fraud Detection System

## Project Overview
A Machine Learning-based application that identifies potentially fraudulent credit card transactions using Logistic Regression.

The project handles highly imbalanced transaction data and provides both single-transaction and multiple-transaction predictions through an interactive Streamlit dashboard.

## Features
- Credit card transaction data analysis
- Data cleaning and preprocessing
- Handling imbalanced data using SMOTE
- Logistic Regression classification model
- Validation-based decision threshold selection
- Fraud probability prediction
- Single transaction prediction
- Multiple transactions prediction using CSV upload
- Transaction distribution dashboard
- Fraud detection statistics
- Confusion matrix and Precision-Recall curve

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Matplotlib
- Streamlit
- Joblib

## Project Structure

```text
Fraud_Detection_System/
│
├── data_understanding.py
├── data_preprocessing.py
├── model_training.py
├── fraud_detection_app.py
├── fraud_detection_model.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Model Performance

Final test results:

| Metric | Score |
|---|---:|
| Accuracy | 99.94% |
| Precision | 85.48% |
| Recall | 74.65% |
| F1 Score | 79.70% |
| ROC-AUC | 96.26% |
| Average Precision | 63.06% |

Note: Accuracy alone is not sufficient for evaluating fraud detection because the dataset is highly imbalanced.

## Installation

1. Clone this repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Open the project folder.

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

## Running the Application

Run the Streamlit application:

```bash
streamlit run fraud_detection_app.py
```

The application will open in your browser.

## Prediction Modes

**1. Single Transaction:** Enter transaction details and classify the transaction as Genuine or Fraud.

**2. Multiple Transactions:** Upload a CSV file and receive predictions for multiple transactions, including fraud probabilities and transaction statistics.

## Important Note

The original dataset and processed training data are not included in this repository because of their large file sizes. The trained model file is included.

## Project Objective

The objective of this project is to demonstrate how Machine Learning can help identify potentially fraudulent credit card transactions and support financial transaction monitoring.

---

**Developed as a Machine Learning Project.**



## 👨‍💻 Author

Harshal P. Meshram

B.Tech – Artificial Intelligence & Data Science | PCE Nagpur

