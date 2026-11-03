import joblib

model = joblib.load("models/loanwise_logistic_model.pkl")

print("Model loaded successfully!")
print("Model type:", type(model))
print("Expected input features:", model.feature_names_in_)