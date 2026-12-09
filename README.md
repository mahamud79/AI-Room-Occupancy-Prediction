# Multi-Class Room Occupancy Estimation Using Environmental Sensor Data

A machine-learning project for estimating the number of people in a room from non-intrusive environmental sensor measurements.

> **Project status:** The academic course project and report have been submitted. This repository preserves the implementation and local prediction application for reproducibility, portfolio presentation, and future development.

## Overview

The project treats room occupancy estimation as a **four-class classification** problem. It uses environmental measurements such as temperature, light, sound, carbon dioxide (CO₂), and passive infrared (PIR) sensor readings to estimate the occupancy count.

The target variable is `Room_Occupancy_Count`:

| Class | Occupancy |
|---:|---|
| 0 | Empty |
| 1 | One person |
| 2 | Two people |
| 3 | Three people |

The project compares three traditional machine-learning classifiers and a Soft Voting ensemble:

- Logistic Regression
- Decision Tree
- K-Nearest Neighbors (KNN)
- Soft Voting ensemble

The implementation also includes a local Streamlit interface for entering sensor readings and viewing a prediction.

## Dataset

The project uses the **Room Occupancy Estimation** dataset from the UCI Machine Learning Repository.

- Dataset page: <https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation>
- DOI: <https://doi.org/10.24432/C5P605>
- Dataset characteristics: multivariate time-series classification
- Observations: 10,129
- Sensor feature groups: temperature, light, sound, CO₂, CO₂ slope, and PIR
- Target: `Room_Occupancy_Count`

The UCI dataset page identifies the dataset licence as **Creative Commons Attribution 4.0 International (CC BY 4.0)**. If the original CSV is redistributed with this repository, retain the attribution below and do not remove the dataset's provenance.

**Dataset attribution**

Singh, A. & Chaudhari, S. (2018). *Room Occupancy Estimation* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5P605.

## Repository contents

The deployment folder currently contains the following files:

| File | Purpose |
|---|---|
| `app.py` | Streamlit application for interactive occupancy prediction |
| `Final_Soft_Voting_Model.joblib` | Serialized trained Soft Voting model/pipeline |
| `Model_Metadata.json` | Model metadata and expected input information |
| `Final_Model_Performance_Report.csv` | Exported model performance summary |
| `test_model.py` | Model validation/test script |
| `requirements.txt` | Python package dependencies |
| `Occupancy_Estimation.csv` | Source dataset, if included in the repository |
| `README.md` | Project documentation |

The `.venv/`, cache folders, local secrets, and backup files are intentionally excluded from version control.

## Model and evaluation

The project compares Logistic Regression, Decision Tree, and KNN individually, then evaluates a Soft Voting ensemble.

The project discussion and submitted report describe:
- sensor-data preprocessing;
- feature scaling;
- an independent train/test evaluation;
- group-aware cross-validation using time-based groups;
- class-sensitive evaluation metrics, including Macro Precision, Macro Recall, and Macro F1;
- confusion-matrix analysis.

Detailed reported performance values are recorded in `Final_Model_Performance_Report.csv`. Check that file and the submitted report when quoting exact scores.

## Run the application locally

### 1. Requirements

- Python compatible with the versions listed in `requirements.txt`
- pip

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use the Python executable inside `.venv` directly or follow your organization's approved PowerShell policy. Do not change system security settings just to run this project.

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the Streamlit application

Run this command from the repository root (the folder containing `app.py`):

```powershell
streamlit run app.py
```

Streamlit should open the application in your browser. If it does not, use the local URL printed in the terminal.

### 5. Run the model test script

```powershell
python test_model.py
```

The test script's actual checks depend on its implementation. Review its output to confirm whether the model loads and predictions behave as expected.

## Application capabilities

The local application was designed to support manual entry of environmental sensor values and display the predicted occupancy class and class probabilities. The project discussion also records prediction-history and CSV-export functionality.

**Important:** This is a local software demonstration using manually entered sensor readings. It is not evidence of a deployed building system, live sensor-network integration, or real-time physical occupancy monitoring.

## Limitations

- The model is based on the UCI Room Occupancy Estimation dataset and its controlled experimental setting.
- The application uses manual sensor inputs; physical sensors are not connected.
- Performance on other buildings, rooms, sensor placements, or populations has not been established by this repository alone.
- A high score on this dataset should not be interpreted as proof of generalization to every real-world environment.
- The model artifact is a serialized Python object. Only load it from a source you trust.

## Reproducibility notes

- Use the dependency versions recorded in `requirements.txt`.
- Keep the model file and `Model_Metadata.json` together with the application.
- Preserve the expected sensor feature order when supplying input values.
- Do not scale inputs a second time if the saved model artifact already contains the preprocessing pipeline.
- For full research reproducibility, add the final verified Jupyter Notebook and any figures or supplementary materials in a clearly named `notebooks/` or `reports/` folder.

## Future development

Possible future extensions include:
- connecting the application to a real sensor data stream;
- evaluating the model on data from additional rooms or buildings;
- using chronological validation with a suitable time gap;
- improving monitoring, logging, and deployment documentation.

These are future directions, not features claimed as already implemented.

## Acknowledgements

Dataset: UCI Machine Learning Repository.

Citation: Singh, A. & Chaudhari, S. (2018). *Room Occupancy Estimation* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5P605.

---

If you use or adapt this repository, retain the dataset attribution and review the UCI dataset page for the current dataset metadata and licence.
