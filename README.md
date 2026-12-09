<<<<<<< HEAD

# AI Room Occupancy Prediction

## Project Overview

Machine Learning based Room Occupancy Prediction
using a Soft Voting Ensemble.

## Final Model

Soft Voting Ensemble

## Prediction Classes

0 - Empty
1 - One Person
2 - Two Persons
3 - Three Persons

## Model Files

- Final_Soft_Voting_Model.joblib
- Model_Metadata.json
- requirements.txt

## Installation

pip install -r requirements.txt

## Important

The saved model includes StandardScaler.

Always provide raw sensor values.
Do not scale the input data separately.

Use the exact feature names and order
provided in Model_Metadata.json.

## Prediction Example

import joblib
import json
import pandas as pd

model = joblib.load(
    "Final_Soft_Voting_Model.joblib"
)

with open("Model_Metadata.json") as f:
    metadata = json.load(f)

feature_names = metadata["feature_names"]

values = [
    float(input(f"Enter {name}: "))
    for name in feature_names
]

sample = pd.DataFrame(
    [values],
    columns=feature_names
)

prediction = model.predict(sample)[0]

probabilities = model.predict_proba(sample)[0]

print("Predicted Occupancy:",
      metadata["class_names"][prediction])

print("Class Probabilities:", probabilities)
=======
# AI-Room-Occupancy-Prediction
Machine Learning-Based Multi-Class Room Occupancy Prediction Using Environmental Sensors
>>>>>>> 011d360613d807488506b162a3bee58af31e748f
