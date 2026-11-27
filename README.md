# 💳 Credit Card Fraud Detection Using Machine Learning

## 📌 Project Overview

Credit Card Fraud Detection is an end-to-end Machine Learning project designed to identify fraudulent credit card transactions using supervised learning algorithms.

The project focuses on analyzing transaction patterns, handling highly imbalanced datasets, developing classification models, and optimizing model performance to improve fraud detection.

An interactive web application is also developed using Streamlit, allowing users to upload transaction datasets, detect potentially fraudulent transactions, view prediction probabilities, and download analysis results.

The primary objective is to build an intelligent fraud detection system that can distinguish between legitimate and fraudulent transactions with reliable predictive performance.

---

## 🎯 Project Objectives

- Analyze credit card transaction data using Exploratory Data Analysis (EDA).
- Identify patterns and characteristics of fraudulent transactions.
- Handle class imbalance using SMOTE.
- Perform data cleaning and preprocessing.
- Build multiple Machine Learning classification models.
- Evaluate models using appropriate classification metrics.
- Optimize the Random Forest model using hyperparameter tuning.
- Develop an interactive fraud detection dashboard using Streamlit.

---

## 🛠️ Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| Pandas | Data Manipulation |
| NumPy | Numerical Computing |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| Scikit-learn | Machine Learning |
| Imbalanced-learn | Handling Imbalanced Data |
| XGBoost | Gradient Boosting Algorithm |
| Joblib | Model Serialization |
| Streamlit | Web Application Development |
| VS Code | Development Environment |
| Git & GitHub | Version Control |

---

## 📂 Dataset Description

The project uses the Credit Card Fraud Detection dataset containing anonymized credit card transactions.

The dataset includes:

- **Time:** Number of seconds elapsed between a transaction and the first transaction in the dataset.
- **V1–V28:** Anonymized numerical features obtained through PCA transformation.
- **Amount:** Transaction amount.
- **Class:** Target variable indicating whether a transaction is fraudulent or genuine.

### Target Variable

| Class | Description |
|---|---|
| 0 | Genuine Transaction |
| 1 | Fraudulent Transaction |

The dataset is highly imbalanced, with fraudulent transactions representing a very small proportion of all transactions.

**Note:** The original and cleaned CSV datasets are not included in this repository because they exceed GitHub's standard 100 MB individual file limit. Download the dataset separately and place the required CSV files in the project directory.

---

## 🔄 Project Workflow

### 1. Data Loading and Understanding
- Loaded the credit card transaction dataset using Pandas.
- Examined dataset dimensions, data types, and statistical information.
- Identified class distribution and missing values.

### 2. Data Cleaning
- Identified and removed duplicate records.
- Checked missing values.
- Prepared the cleaned dataset for further analysis.

### 3. Exploratory Data Analysis (EDA)
- Analyzed fraudulent and genuine transaction distributions.
- Examined transaction amount distributions.
- Investigated transaction time patterns.
- Performed correlation analysis.
- Visualized relationships between important features.

### 4. Data Preprocessing
- Separated independent and dependent variables.
- Performed stratified train-test splitting.
- Applied StandardScaler to the Time and Amount features.
- Used SMOTE to handle class imbalance in the training data.

### 5. Model Building

Implemented the following Machine Learning classification algorithms:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. XGBoost Classifier

### 6. Model Evaluation

Evaluated the models using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report
- ROC-AUC
- Average Precision

### 7. Hyperparameter Optimization

Applied RandomizedSearchCV to optimize the Random Forest classifier.

The optimization process focused on finding suitable model parameters to improve fraud detection performance.

### 8. Web Application Development

Developed an interactive Streamlit application with the following capabilities:

- CSV dataset upload.
- Transaction preprocessing.
- Fraud and genuine transaction prediction.
- Fraud probability calculation.
- Adjustable prediction threshold.
- Transaction result visualization through a data table.
- Downloadable prediction results.

---

## 🤖 Machine Learning Models

The following algorithms were trained and evaluated:

| Model | Description |
|---|---|
| Logistic Regression | Linear classification algorithm |
| Decision Tree | Tree-based classification algorithm |
| Random Forest | Ensemble learning algorithm |
| XGBoost | Gradient boosting algorithm |

**Selected Model:** Optimized Random Forest Classifier.

---

## 📊 Optimized Model Performance

The optimized Random Forest model achieved the following results on the test dataset:

| Evaluation Metric | Performance |
|---|---:|
| Accuracy | 99.95% |
| Precision | 91.14% |
| Recall | 75.79% |
| F1-Score | 82.76% |
| Average Precision | 82.04% |

### Performance Interpretation

- **Accuracy:** Measures the overall proportion of correctly classified transactions.
- **Precision:** Indicates how many transactions predicted as fraudulent were actually fraudulent.
- **Recall:** Measures how many actual fraudulent transactions were successfully detected.
- **F1-Score:** Represents the balance between precision and recall.
- **Average Precision:** Summarizes precision-recall performance across different classification thresholds.

The optimized model achieved strong precision and F1-score performance while maintaining useful fraud detection capability.

---

## 🌐 Streamlit Web Application

The project includes an interactive web application developed using Streamlit.

### Application Features

1. Upload transaction datasets in CSV format.
2. Automatically arrange transaction features in the correct order.
3. Apply the saved preprocessing transformations.
4. Predict fraudulent and genuine transactions.
5. Calculate fraud probability for each transaction.
6. Adjust the fraud probability threshold.
7. Display total, fraudulent, and genuine transaction counts.
8. Download prediction results as a CSV file.

### Run the Application

```bash
streamlit run app.py
```

---

## 📁 Project Structure

```text
Credit-Card-Fraud-Detection/
│
├── app.py
├── fraud_detection.py
├── model_optimization.py
├── save_preprocessing.py
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── logistic_regression.pkl
├── decision_tree.pkl
├── random_forest.pkl
├── xgboost_model.pkl
├── optimized_random_forest.pkl
│
├── amount_scaler.pkl
├── time_scaler.pkl
├── scaler.pkl
├── feature_columns.pkl
│
├── model_comparison.csv
│
└── Dataset files (download separately)
    ├── creditcard.csv
    └── cleaned_creditcard.csv
```

---

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/RiswanCK/Credit-Card-Fraud-Detection.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Credit-Card-Fraud-Detection
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```bash
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 6: Add the Dataset

Download the Credit Card Fraud Detection dataset and place `creditcard.csv` in the project directory.

If you want to run the training and preprocessing scripts, make sure the expected dataset files are available.

### Step 7: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

---

## 🔮 Future Improvements

- Improve fraud detection recall.
- Experiment with advanced ensemble learning techniques.
- Implement real-time transaction monitoring.
- Add interactive data visualization dashboards.
- Deploy the application to a cloud platform.
- Explore deep learning approaches for fraud detection.

---

## 🏁 Conclusion

This project demonstrates a complete Machine Learning workflow for credit card fraud detection, covering data cleaning, exploratory data analysis, preprocessing, handling imbalanced datasets, model development, evaluation, and hyperparameter optimization.

The optimized Random Forest classifier achieved 99.95% accuracy and an 82.76% F1-score on the test dataset.

The integration of Streamlit provides an interactive interface that makes fraud prediction accessible and easy to use.

Overall, this project highlights the practical application of Machine Learning in financial fraud detection and demonstrates the development of an end-to-end predictive system.

---

## 👨‍💻 Author

**Riswan CK**

GitHub: [RiswanCK](https://github.com/RiswanCK)

---
