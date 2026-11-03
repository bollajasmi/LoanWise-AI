
import joblib
import shap
import pandas as pd

from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/Loan Status Prediction.csv")

# Separate features and target
X = df.drop(columns=["Loan_ID", "Loan_Status"])
y = df["Loan_Status"]

# Recreate the original training split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained model
model = joblib.load("models/loanwise_logistic_model.pkl")

# Extract preprocessing pipeline
preprocessor = model.named_steps["preprocessor"]

# Select 100 representative training records
background_data = X_train.sample(
    n=100,
    random_state=42
)

# Transform background data
background_transformed = preprocessor.transform(background_data)

print("Training records:", X_train.shape)
print("Background data:", background_data.shape)
print("Transformed background:", background_transformed.shape)
print("SHAP version:", shap.__version__)
# Extract Logistic Regression classifier
classifier = model.named_steps["classifier"]

# Create SHAP Linear Explainer
explainer = shap.LinearExplainer(
    classifier,
    background_transformed
)

# Explain one applicant
sample = X_train.iloc[[0]]
sample_transformed = preprocessor.transform(sample)

shap_values = explainer(sample_transformed)

print("SHAP explainer created successfully!")
print("SHAP values shape:", shap_values.values.shape)
print("Base value:", shap_values.base_values)
import matplotlib.pyplot as plt

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Create SHAP waterfall plot
shap.plots.waterfall(
    shap.Explanation(
        values=shap_values.values[0],
        base_values=shap_values.base_values[0],
        data=sample_transformed.toarray()[0]
            if hasattr(sample_transformed, "toarray")
            else sample_transformed[0],
        feature_names=feature_names
    ),
    show=False
)

plt.tight_layout()
plt.savefig("shap_explanation.png", bbox_inches="tight")
plt.show()