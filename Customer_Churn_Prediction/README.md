 <div align="center">

# 📊 CUSTOMER CHURN PREDICTION SYSTEM

### AI-Powered Customer Retention & Risk Analysis Dashboard

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Project-Completed-success?style=for-the-badge)

<br/>

> *"Understanding why customers leave is the first step toward building stronger customer relationships."*

</div>

---

## 📋 Table of Contents

- 📌 Overview
- 🎯 Problem Statement
- ✨ Key Features
- 🏗️ Project Structure
- 🔄 Project Workflow
- 📊 Exploratory Data Analysis
- 🤖 Machine Learning Models
- 📈 Model Performance
- 🖥️ Web Application
- 🛠️ Tech Stack
- ▶️ Installation & Usage
- 🏆 Business Insights
- ⚠️ Limitations
- 👤 Author
- 🙏 Acknowledgements

---

## 📌 Overview

The **Customer Churn Prediction System** is an end-to-end Machine Learning project designed to predict whether a telecom customer is likely to leave a company.

The project uses customer information, service subscriptions, contract details, and billing information to identify potential customer churn.

It combines data analysis, data preprocessing, machine learning, and an interactive Streamlit web application to make customer churn prediction easier and more accessible.

### Project Objectives

- Analyze customer behavior and subscription patterns.
- Identify factors associated with customer churn.
- Build and evaluate Machine Learning classification models.
- Predict customer churn probability.
- Develop an interactive web application for real-time predictions.
- Help businesses understand customer retention risks.

---

## 🎯 Problem Statement

> **Objective:** Develop a Machine Learning system that identifies customers who are likely to discontinue telecom services.

Customer churn is a major challenge for subscription-based businesses. Losing existing customers can increase business costs and reduce revenue.

Traditional analysis may not identify potential churn risks early enough.

This project addresses the problem by analyzing historical telecom customer data and building a predictive model that estimates the likelihood of customer churn.

| 📂 Component | 📄 Type | 🔍 Description |
|---|---|---|
| Customer Dataset | Data | Telecom customer information |
| Data Cleaning | Preprocessing | Handling missing values and duplicates |
| Exploratory Analysis | Analytics | Understanding customer behavior |
| Classification | Machine Learning | Predicting customer churn |
| Probability Analysis | Prediction | Estimating churn probability |
| Streamlit Dashboard | Web Application | Interactive customer prediction |

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 📊 Data Analysis | Explores customer demographics, services, and billing |
| 🧹 Data Cleaning | Handles missing values and duplicate records |
| 📈 Exploratory Data Analysis | Identifies patterns and churn trends |
| 🤖 Machine Learning | Uses Logistic Regression and Random Forest |
| ⚖️ Class Balancing | Uses class-weight balancing to improve churn detection |
| 🔍 Customer Prediction | Predicts whether a customer may churn |
| 📉 Probability Calculation | Displays churn and no-churn probabilities |
| 🌐 Interactive Web App | Built using Streamlit |
| 🎨 Professional UI | Custom dark theme and dashboard styling |
| 📋 Customer Input | Accepts customer details through interactive controls |

---

## 🏗️ Project Structure

```text
📦 Customer-Churn-Prediction/
│
├── 📄 app.py
│   └── Streamlit Web Application
│
├── 📄 Customer_Churn_Analysis.ipynb
│   └── Data Analysis and Model Training
│
├── 📄 final_churn_model.pkl
│   └── Trained Balanced Logistic Regression Model
│
├── 📄 scaler.pkl
│   └── StandardScaler Object
│
├── 📄 feature_columns.pkl
│   └── Encoded Feature Column Names
│
├── 📄 requirements.txt
│   └── Required Python Libraries
│
└── 📄 README.md
    └── Project Documentation
```

---

## 🔄 Project Workflow

```text
        Project Start
              │
              ▼
     Dataset Collection
              │
              ▼
       Data Exploration
              │
              ▼
        Data Cleaning
              │
              ▼
 Exploratory Data Analysis
              │
              ▼
      Feature Encoding
              │
              ▼
       Train-Test Split
              │
              ▼
     Feature Scaling
              │
              ▼
    Machine Learning Models
              │
              ▼
       Model Evaluation
              │
              ▼
      Model Selection
              │
              ▼
       Model Saving
              │
              ▼
     Streamlit Web App
              │
              ▼
   Customer Details Input
              │
              ▼
      Churn Prediction
              │
              ▼
     Probability Analysis
              │
              ▼
       Final Results
```

---

## 📊 Exploratory Data Analysis (EDA)

The project uses the IBM Telco Customer Churn dataset containing **7,043 customer records and 21 columns**.

### 🔍 Analysis Performed

- Dataset shape and structure analysis.
- Missing value identification and treatment.
- Duplicate record detection.
- Customer gender distribution.
- Contract type analysis.
- Internet service analysis.
- Payment method analysis.
- Monthly charges and tenure analysis.
- Churn distribution analysis.
- Correlation analysis.

### 📈 Important Findings

| Analysis | Key Finding |
|---|---:|
| Total Customers | 7,043 |
| Customers Who Churned | 1,869 |
| Customers Who Stayed | 5,174 |
| Overall Churn Rate | 26.54% |
| Month-to-Month Contract Churn | 42.71% |
| One-Year Contract Churn | 11.27% |
| Two-Year Contract Churn | 2.83% |
| Fiber Optic Churn | 41.89% |
| Electronic Check Churn | 45.29% |

### 💡 Key Insight

Customers with month-to-month contracts showed a much higher churn rate than customers with longer-term contracts.

---

## 🤖 Machine Learning Models

Two primary classification algorithms were implemented and evaluated.

### 1️⃣ Logistic Regression

- Used for binary classification.
- Predicts customer churn based on input features.
- Evaluated using accuracy, precision, recall, and F1-score.

### 2️⃣ Random Forest Classifier

- Uses multiple decision trees.
- Captures complex relationships in customer data.
- Compared against Logistic Regression.

### 3️⃣ Balanced Logistic Regression

- Uses `class_weight='balanced'`.
- Gives additional importance to the minority churn class.
- Improves the model's ability to identify customers who may churn.

---

## 📈 Model Performance

The models were evaluated using accuracy and churn recall.

| Model | Accuracy | Churn Recall |
|---|---:|---:|
| Logistic Regression | 80.7% | 56.7% |
| Random Forest | 78.64% | 49.2% |
| Balanced Logistic Regression | 73.9% | 78.1% |

### 🏆 Selected Model: Balanced Logistic Regression

The Balanced Logistic Regression model was selected as the final model because it achieved higher churn recall.

**Why was it selected?**

- Better identification of potential churn customers.
- Higher recall for the minority churn class.
- Useful when missing a potentially churning customer is an important business concern.

**Important:** Higher recall comes with a trade-off in accuracy and precision. The model may also flag customers who would not actually churn.

---

## 🖥️ Web Application

The project includes an interactive web application developed using Streamlit.

### 🌟 Application Capabilities

- Enter customer information.
- Select service and subscription details.
- Enter billing and payment information.
- Analyze customer churn risk.
- Display churn probability.
- Display no-churn probability.
- View prediction results instantly.

### 📊 Prediction Example

| Prediction Metric | Example Result |
|---|---:|
| Churn Probability | 89.42% |
| No Churn Probability | 10.58% |
| Prediction | Customer May Churn |

*Example output from a sample test customer. Probabilities are model estimates, not guarantees.*

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| 🐍 Python | Core Programming Language |
| 📊 Pandas | Data Manipulation |
| 🔢 NumPy | Numerical Operations |
| 📈 Matplotlib | Data Visualization |
| 🎨 Seaborn | Statistical Visualization |
| 🤖 Scikit-learn | Machine Learning |
| ⚖️ StandardScaler | Feature Scaling |
| 💾 Joblib | Model Serialization |
| 🌐 Streamlit | Interactive Web Application |
| 📓 Google Colab | Model Development |
| 🐙 GitHub | Project Version Control |

---

## ▶️ Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/krinaldholakiya/Customer-Churn-Prediction.git
```

### 2. Navigate to Project Folder

```bash
cd Customer-Churn-Prediction
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

### 5. Open the Application

Open the local URL displayed in your terminal:

```text
http://localhost:8501
```

---

## 🏆 Business Insights & Applications

This project demonstrates how Machine Learning can support customer retention strategies.

Potential business applications include:

- Identifying customers with higher churn risk.
- Understanding customer subscription patterns.
- Supporting customer retention campaigns.
- Prioritizing customer engagement efforts.
- Helping businesses make data-driven decisions.

---

## ⚠️ Limitations

- Predictions depend on the quality of historical data.
- Model performance may vary on new customer data.
- Probability scores are estimates, not guarantees.
- Balanced Logistic Regression can produce false positive predictions.
- Further validation on unseen real-world data is recommended.

---

## 👤 Author

<div align="center">

### KRINAL DHOLAKIYA

![Python](https://img.shields.io/badge/Python-Learner-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Data Science](https://img.shields.io/badge/AI%20%26%20ML-Student-8A2BE2?style=for-the-badge)
![GitHub](https://img.shields.io/badge/GitHub-krinaldholakiya-181717?style=for-the-badge&logo=github&logoColor=white)

**AI/ML & Data Science Student | Data Analytics Enthusiast**

📍 India

🛠️ Skills: Python · SQL · Excel · Power BI · Pandas · Machine Learning

[GitHub Profile](https://github.com/krinaldholakiya)

</div>

---

## 🙏 Acknowledgements

Special thanks to the following platforms and resources:

- 📊 Kaggle – IBM Telco Customer Churn Dataset
- 🐍 Python Official Documentation
- 📚 Pandas Documentation
- 🤖 Scikit-learn Documentation
- 🌐 Streamlit Documentation
- 📓 Google Colab
- 🐙 GitHub

---

<div align="center">

**⭐ If you find this project interesting, feel free to explore the repository!**

Made with ❤️ and Python

*Learning, Building, and Growing in AI & Machine Learning.*

</div>
