
import pandas as pd
import joblib
import json

print("=" * 55)
print("AI ROOM OCCUPANCY - MODEL TESTING")
print("=" * 55)

# Load dataset
df = pd.read_csv("Occupancy_Estimation.csv")

# Load trained model
model = joblib.load("Final_Soft_Voting_Model.joblib")

# Load metadata
with open("Model_Metadata.json", "r") as f:
    metadata = json.load(f)

features = metadata["feature_names"]
class_names = metadata["class_names"]

target = "Room_Occupancy_Count"

# Verify features
missing = [f for f in features if f not in df.columns]

if missing:
    raise ValueError(f"Missing features: {missing}")

print("\nModel Loaded Successfully!")
print("Total Features:", len(features))

# Select 5 records from each class
samples = []

for cls in sorted(df[target].unique()):
    group = df[df[target] == cls]

    selected = group.sample(
        n=min(5, len(group)),
        random_state=42
    )

    samples.append(selected)

test_df = pd.concat(samples)

# Prepare sensor data
X_test = test_df[features]
y_actual = test_df[target].astype(int).to_numpy()

# Predict
y_pred = model.predict(X_test).astype(int)
probabilities = model.predict_proba(X_test)

classes = model.named_steps["classifier"].classes_

# Get confidence
confidence = []

for i, prediction in enumerate(y_pred):
    class_index = list(classes).index(prediction)
    confidence.append(
        probabilities[i, class_index] * 100
    )

# Create results
results = pd.DataFrame({
    "Actual_Class": y_actual,
    "Actual_Occupancy": [
        class_names[int(x)] for x in y_actual
    ],
    "Predicted_Class": y_pred,
    "Predicted_Occupancy": [
        class_names[int(x)] for x in y_pred
    ],
    "Confidence_%": confidence,
    "Match": y_actual == y_pred
})

print("\nINDIVIDUAL PREDICTION RESULTS")
print("-" * 55)

print(results.round(2).to_string(index=False))

print("\nCLASS-WISE TEST SUMMARY")
print("-" * 55)

summary = results.groupby(
    "Actual_Occupancy"
).agg(
    Total_Tests=("Match", "count"),
    Correct_Predictions=("Match", "sum"),
    Accuracy=("Match", "mean")
)

summary["Accuracy"] *= 100

print(summary.round(2).to_string())

print("\nOVERALL TEST ACCURACY:",
      round(results["Match"].mean() * 100, 2), "%")

print("\nMODEL TESTING COMPLETED!")
