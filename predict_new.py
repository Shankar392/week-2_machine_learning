
import pandas as pd
import joblib

# Load saved model
model = joblib.load("churn_model.pkl")

# Load threshold
with open("threshold.txt", "r") as file:
    threshold = float(file.read())

# Load new customer CSV
new_data = pd.read_csv("new_customers.csv")

# Predict churn probabilities
probabilities = model.predict_proba(new_data)[:, 1]

# Predict churn
predictions = (probabilities >= threshold).astype(int)

# Save results
results = new_data.copy()
results["Churn_Probability"] = probabilities
results["Churn_Prediction"] = predictions

results.to_csv("predictions.csv", index=False)

print("Predictions completed successfully!")
print(results.head())
print("predictions.csv saved successfully!")
