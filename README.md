# LoanWise AI – Intelligent Loan Prediction & Explanation System

LoanWise AI is a machine learning-based web application that predicts loan approval outcomes and helps users understand the factors influencing those predictions. It combines predictive analytics, Explainable AI (XAI), and a Gemini-powered conversational assistant to provide an interactive loan assessment experience.

## Key Features

- **Loan Prediction:** Predicts loan approval status using a trained Logistic Regression model.
- **Approval Probability:** Displays the estimated probability of loan approval.
- **Explainable AI:** Uses SHAP to identify factors supporting or reducing the predicted approval likelihood.
- **Interactive Visualizations:** Displays SHAP explanations through a waterfall plot.
- **AI Chatbot:** Integrates Google Gemini to explain predictions and answer loan-related questions.
- **EMI Calculator:** Calculates monthly EMI, total interest, and total repayment amount.
- **Floating Chat Interface:** Provides an accessible chatbot interface within the application.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Visualization | Matplotlib |
| Generative AI | Google Gemini API |
| Web Application | Streamlit |
| Model Serialization | Joblib |

## Machine Learning Workflow

1. Load and explore the loan prediction dataset.
2. Perform data cleaning and missing-value analysis.
3. Separate input features and target variable.
4. Split the dataset into training and testing sets using stratified sampling.
5. Apply preprocessing:
   - Median imputation and standardization for numerical features.
   - Most-frequent imputation and one-hot encoding for categorical features.
6. Train and compare multiple classification algorithms.
7. Perform hyperparameter tuning using cross-validation.
8. Select the Logistic Regression model and evaluate it on the test dataset.
9. Save the trained preprocessing and prediction pipeline using Joblib.

## Model Evaluation

Multiple classification algorithms were evaluated, including:

- Logistic Regression
- Random Forest
- K-Nearest Neighbors (KNN)
- XGBoost

Logistic Regression was selected based on its cross-validation Macro F1 performance and simplicity.

### Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 85.37% |
| Macro Precision | 0.89 |
| Macro Recall | 0.77 |
| Macro F1-Score | 0.80 |
| Weighted F1-Score | 0.84 |

The model was evaluated using a held-out test dataset.

## Explainable AI with SHAP

SHAP (SHapley Additive exPlanations) is used to interpret individual model predictions.

It helps identify:
- Features contributing positively to the prediction.
- Features contributing negatively to the prediction.
- The relative contribution of individual features.

A SHAP waterfall plot provides a visual explanation of how feature contributions influence the model output.

## Gemini-Powered AI Assistant

LoanWise AI integrates Google's Gemini API to provide conversational explanations.

The assistant can:
- Explain why an application received a particular prediction.
- Interpret supporting and reducing SHAP factors.
- Answer general loan-related questions.
- Discuss hypothetical changes without inventing new prediction probabilities.

The chatbot acts as an explanation layer and does not independently make loan approval decisions.

## EMI Calculator

The application includes an EMI calculator that computes:

- Monthly Equated Monthly Instalment (EMI).
- Total interest payable.
- Total repayment amount.

It uses the standard reducing-balance EMI formula.

## Project Structure

```text
LoanWise-AI/
│
├── .streamlit/
│   └── secrets.toml
│
├── data/
│   └── Loan Status Prediction.csv
│
├── models/
│   └── loanwise_logistic_model.pkl
│
├── utils/
│
├── app.py
├── requirements.txt
├── shap_explanation.png
├── test_gemini.py
├── test_model.py
├── test_shap.py
└── .gitignore
