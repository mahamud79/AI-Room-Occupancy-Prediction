# AI-Based Room Occupancy Prediction
### Multi-Class Occupancy Estimation from Environmental Sensor Data

An applied machine-learning project that estimates the number of people in a room from non-intrusive environmental sensor measurements. The project compares traditional classification algorithms, evaluates a Soft Voting ensemble, and provides a local prediction interface.

**Repository:** [mahamud79/AI-Room-Occupancy-Prediction](https://github.com/mahamud79/AI-Room-Occupancy-Prediction)  
**Project area:** Applied AI · Machine Learning · Sensor Data Analytics · Smart Buildings

---

## 1. Executive Summary

Buildings do not need the same level of heating, cooling, ventilation, or lighting at every moment. The number of people using a room changes throughout the day, but many building systems operate with limited awareness of actual occupancy.

This project explores how machine learning can estimate room occupancy from environmental signals such as temperature, illumination, sound-level measurements, carbon dioxide (CO₂), and passive infrared (PIR) motion readings.

The task is formulated as a **four-class classification problem**, with the model estimating one of four occupancy levels represented in the dataset: 0, 1, 2, or 3 people.

Three traditional machine-learning classifiers are evaluated:

- Logistic Regression
- Decision Tree
- K-Nearest Neighbors (KNN)

Their predictions are also combined through a **Soft Voting ensemble**. A saved model artifact and a local application are included so that the prediction workflow can be explored beyond the model-training stage.

The broader objective is to demonstrate how sensor-driven machine learning could contribute to more responsive, data-informed building operations. The current repository is a research and software prototype—not a live building-control system.

## 2. The Problem: Buildings Need Better Occupancy Awareness

Room occupancy is an important input for the operation of modern buildings. A room may be empty for part of the day, lightly occupied at another time, and fully used later. If building services cannot respond to these changes, energy and indoor-environment resources may not be aligned with actual use.

Reliable occupancy information can support decisions such as:

- When a room is likely to need heating or cooling.
- When ventilation demand may change.
- Whether lighting is needed in a particular space.
- How frequently rooms, classrooms, meeting spaces, or offices are being used.
- How building operators can make better-informed operational decisions.

A simple occupied/unoccupied signal can be useful, but estimating an approximate **occupant count** can provide richer information for systems that need to respond to different levels of demand.

### Why use environmental sensors?

The dataset used in this project contains measurements from multiple environmental sensor types rather than camera images. Such measurements provide a route to occupancy estimation without depending on visual identification.

This approach is relevant to research into non-visual and less intrusive sensing. However, environmental data can still reveal patterns about how a space is used. Any real deployment should therefore include appropriate privacy, security, transparency, and data-minimisation safeguards.

## 3. Project Objectives

The project has the following objectives:

1. Formulate room occupancy estimation as a supervised multi-class classification task.
2. Use environmental sensor measurements as model inputs.
3. Implement and evaluate three traditional machine-learning algorithms.
4. combine the individual classifiers through a Soft Voting ensemble.
5. Compare model performance using the evaluation results documented in the project.
6. Preserve the trained model and supporting metadata for reuse.
7. Provide a local application through which the prediction workflow can be explored.

The project is also intended as a practical demonstration of an applied AI workflow: from structured sensor data and model development to evaluation, saved-model use, and an application interface.

## 4. Dataset and Input Signals

This project uses the **Room Occupancy Estimation** dataset from the UCI Machine Learning Repository.

| Dataset information | Description |
|---|---|
| Dataset | Room Occupancy Estimation |
| Source | UCI Machine Learning Repository |
| Observations | 10,129 |
| Task | Classification |
| Target variable | `Room_Occupancy_Count` |
| Occupancy labels | 0, 1, 2, and 3 people |
| Data characteristics | Multivariate sensor measurements with time information |

The environmental measurements include:

- **Temperature:** readings from multiple sensor locations.
- **Light:** illumination measurements.
- **Sound level:** sensor output representing measured sound levels.
- **CO₂:** carbon dioxide concentration.
- **CO₂ slope:** a derived measure describing the change in CO₂ over a time window.
- **PIR:** passive infrared motion readings.

The dataset was collected in a controlled room-based test environment. Its original documentation describes a four-day data-collection period and occupancy levels ranging from zero to three people. These characteristics are important when interpreting the model's scope: performance on this dataset does not, by itself, establish generalisation to other buildings or occupancy ranges.

**Original dataset:** [UCI Room Occupancy Estimation](https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation)  
**Dataset DOI:** [10.24432/C5P605](https://doi.org/10.24432/C5P605)

## 5. Machine-Learning Approach

### Individual classifiers

| Model | Role in the project |
|---|---|
| Logistic Regression | A linear classification baseline for learning relationships between sensor measurements and occupancy classes. |
| Decision Tree | A rule-based classifier that learns decision paths from sensor features. |
| K-Nearest Neighbors (KNN) | A distance-based classifier that predicts a class using nearby observations in feature space. |

### Soft Voting ensemble

The project also uses a Soft Voting ensemble. In this approach, the class-probability outputs of the participating classifiers are combined, and the class with the strongest combined probability is selected.

The purpose of comparing individual models with an ensemble is to examine whether combining different learning approaches offers a useful balance of predictive performance.

### Evaluation

Model evaluation and comparison are documented in the project performance report:

- `Final_Model_Performance_Report.csv`

The submitted report and the exported performance file should be treated as the sources of truth for exact metric values. This README intentionally avoids reproducing numerical scores that have not been independently checked against those files.

## 6. What Is Included in This Repository?

```text
AI-Room-Occupancy-Prediction/
│
├── app.py
├── test_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── Final_Soft_Voting_Model.joblib
├── Model_Metadata.json
├── Final_Model_Performance_Report.csv
└── Occupancy_Estimation.csv
```

| File | Purpose |
|---|---|
| `app.py` | Entry point for the local room-occupancy prediction application. |
| `test_model.py` | Script for checking the saved model and prediction workflow. |
| `requirements.txt` | Python dependencies required by the project. |
| `Final_Soft_Voting_Model.joblib` | Saved Soft Voting model artifact. |
| `Model_Metadata.json` | Metadata associated with the saved model. |
| `Final_Model_Performance_Report.csv` | Exported model-performance summary. |
| `Occupancy_Estimation.csv` | Dataset used for the project. |
| `.gitignore` | Excludes local environments, caches, and local-only files from Git. |

## 7. Potential Applications and Future Impact

The current model estimates occupancy classes from sensor measurements. With additional engineering, validation, and integration, occupancy estimates could become one input to intelligent building-management workflows.

The following are **potential future applications**, not capabilities claimed to be implemented in the current repository.

### 7.1 Occupancy-aware HVAC operation

An occupancy estimate could be supplied to a building-management system to help inform heating, ventilation, and air-conditioning (HVAC) schedules.

For example, a validated system could use room-level occupancy information alongside temperature, indoor-air-quality measurements, weather, operating schedules, and comfort requirements to help determine when and where conditioning is needed.

**Potential value:** better alignment between building-service operation and actual space use, with an opportunity to reduce unnecessary operation while maintaining occupant comfort.

An occupancy prediction alone does not save energy. Energy benefits would depend on reliable sensing, suitable control logic, building-system integration, commissioning, and measurement in real operating conditions.

### 7.2 Demand-informed ventilation and indoor-environment management

Occupancy information can be considered alongside CO₂ and other indoor-environment measurements when assessing ventilation demand.

A future system could provide building operators with an additional signal for understanding how room use changes and for supporting ventilation decisions.

**Potential value:** more informed ventilation management and better visibility into changing room-use conditions.

Occupancy estimates should not replace direct indoor-air-quality measurements, ventilation standards, or professional building-system controls.

### 7.3 Intelligent lighting management

Room-level occupancy estimates could help inform lighting-control systems. When combined with local presence sensors, daylight measurements, schedules, and user overrides, occupancy information may support more responsive lighting operation.

**Potential value:** reducing avoidable lighting operation in spaces that are not in use, subject to appropriate safety and comfort requirements.

### 7.4 Smart classrooms, offices, and meeting spaces

The same general approach could be investigated for environments such as:

- University classrooms and laboratories.
- Office rooms and meeting spaces.
- Shared study areas and libraries.
- Training rooms and selected commercial spaces.

Potential uses include room-utilisation analysis, operational planning, and understanding demand patterns. Applying the model to any new environment would require representative local data and validation before operational use.

### 7.5 Space utilisation and facility planning

Aggregated occupancy estimates could help facility teams understand how spaces are used over time. This may support room-allocation decisions, scheduling, maintenance planning, and more informed use of existing facilities.

Any reporting system should use suitable aggregation and privacy safeguards rather than exposing identifiable individual activity.

### 7.6 Edge AI and IoT integration

A future implementation could connect environmental sensor nodes to an IoT gateway and run the trained model on a local computer or edge device.

A possible future architecture is:

```text
Environmental Sensor Nodes
          |
          v
   Data Collection Layer
          |
          v
 Data Validation & Preprocessing
          |
          v
  Occupancy Prediction Model
          |
          v
   Occupancy Estimate
          |
          v
Dashboard / Building Management
          |
          v
Human-reviewed Operational Decisions
```

This is a proposed architecture for future development. The current repository does not include a live sensor network, an IoT gateway, or an automated connection to a building-management or HVAC system.

## 8. Why This Project Matters for Applied AI

This project illustrates a practical use of machine learning in a physical-world setting. Instead of working only with images or text, it uses structured measurements from multiple environmental sensors to infer a useful state of a room.

Its learning and development value includes:

- **Sensor-data learning:** working with heterogeneous environmental measurements.
- **Multi-class prediction:** estimating more than a binary occupied/unoccupied state.
- **Model comparison:** examining the behaviour of linear, tree-based, and distance-based classifiers.
- **Ensemble learning:** exploring probability-based combination through Soft Voting.
- **Model reuse:** saving a trained estimator and associated metadata for use outside the training workflow.
- **Application development:** making a model accessible through a local prediction interface.
- **Evaluation discipline:** documenting model performance and recognising the limits of a controlled dataset.

The project is an example of **applied classical machine learning**. It does not use a large language model or generative AI. Its relevance to AI lies in learning patterns from sensor data and producing occupancy estimates that could support downstream decision-making.

## 9. Run the Application Locally

### Prerequisites

- Python installed.
- Git installed if cloning the repository.
- A Windows, macOS, or Linux environment capable of installing the packages in `requirements.txt`.

### Step 1 — Clone the repository

```bash
git clone https://github.com/mahamud79/AI-Room-Occupancy-Prediction.git
cd AI-Room-Occupancy-Prediction
```

### Step 2 — Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3 — Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4 — Launch the application

```bash
streamlit run app.py
```

Open the local URL printed in the terminal if the application does not open automatically.

### Step 5 — Run the test script

```bash
python test_model.py
```

Review the script output to determine whether the model-loading and prediction checks pass.

## 10. Current Scope and Limitations

Clear scope boundaries are essential when presenting an applied machine-learning project.

- The model is developed using the UCI Room Occupancy Estimation dataset.
- The dataset represents a controlled experimental environment, not every possible room or building.
- The target classes in this project correspond to the occupancy range represented in the dataset (0–3 people).
- The local application supports a software prediction workflow; it is not a live physical sensor deployment.
- Physical sensor integration, live IoT streaming, and automated HVAC or lighting control are not included in the current repository.
- Generalisation to other rooms, buildings, sensor hardware, and occupancy ranges requires additional data and independent validation.
- A high evaluation score on one dataset should not be interpreted as a guarantee of real-world performance.
- Serialized model files should only be loaded from trusted sources.

## 11. Future Development Roadmap

The following roadmap identifies technically meaningful directions for extending the project.

| Area | Possible next step | Why it matters |
|---|---|---|
| Real-time sensing | Connect supported environmental sensors or an IoT data stream. | Move from manual/local inputs towards live measurements. |
| Generalisation | Collect and test data from different rooms and buildings. | Assess whether the model transfers beyond its original dataset. |
| Temporal modelling | Investigate time-aware features and sequence-based approaches. | Capture occupancy changes and sensor-response delays. |
| Model explainability | Add feature-contribution analysis and error investigation. | Make model behaviour easier to inspect. |
| Robustness | Test missing readings, sensor drift, noise, and calibration changes. | Understand reliability under imperfect conditions. |
| Edge deployment | Evaluate inference on a local gateway or edge device. | Explore low-latency operation and reduced dependence on cloud connectivity. |
| Building integration | Prototype a controlled interface to a building-management system. | Evaluate whether predictions can support operational decisions safely. |
| Impact evaluation | Measure energy, comfort, and indoor-environment outcomes in a controlled pilot. | Establish actual benefits rather than assuming them. |

## 12. Responsible Use, Privacy, and Safety

Occupancy estimation can reveal patterns about how people use a space. Any future deployment should be designed responsibly.

Recommended safeguards include:

- Collect only the sensor data needed for the stated purpose.
- Explain what is measured and how occupancy estimates are used.
- Protect sensor data, model outputs, and system credentials.
- Apply access controls and suitable retention periods.
- Avoid using occupancy estimates as the sole basis for consequential decisions about individuals.
- Validate model performance across the intended environments and operating conditions.
- Keep human oversight for building-control decisions that affect comfort, ventilation, or safety.

Environmental sensing may reduce reliance on camera-based monitoring, but it should not automatically be described as anonymous or risk-free.

## 13. Research and Technical References

1. **Dataset:** Singh, A. & Chaudhari, S. (2018). *Room Occupancy Estimation*. UCI Machine Learning Repository. [https://doi.org/10.24432/C5P605](https://doi.org/10.24432/C5P605).
2. **Related research:** Singh, A. P., Jain, V., Chaudhari, S., Kraemer, F. A., Werner, S., & Garg, V. (2018). *Machine Learning-Based Occupancy Estimation Using Multivariate Sensor Nodes*. 2018 IEEE Globecom Workshops. [https://doi.org/10.1109/GLOCOMW.2018.8644432](https://doi.org/10.1109/GLOCOMW.2018.8644432).
3. **Building sensors and controls:** U.S. Department of Energy, Building Technologies Office. [About Sensors and Controls](https://www.energy.gov/cmei/buildings/about-sensors-and-controls).

The UCI dataset is identified as **CC BY 4.0**. This dataset licence does not automatically define the licence for the source code or trained model in this repository. A separate project-code licence should be selected before granting reuse rights to those materials.

## 14. Project Status

The academic project and report have been submitted. This repository preserves the implementation and supporting materials as a technical portfolio and a foundation for future experimentation.

The current version should be understood as a **machine-learning prototype with a local application**. Real-world deployment, live sensor integration, cross-building validation, and measured building-performance benefits remain future work.

---

*Developed as an applied machine-learning project exploring environmental sensor-based room occupancy estimation.*
