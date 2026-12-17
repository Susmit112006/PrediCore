# PrediCore

### PrediCore — AI-Powered Predictive Maintenance System

**Predict Smart. Prevent Downtime.**

PrediCore is a machine learning-based predictive maintenance project designed to analyze industrial machine sensor data and estimate the risk of machine failure.

## Project Objective

To develop an ML-based system that helps identify potential machine failure risks using sensor readings and supports proactive maintenance decisions.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- SHAP
- Matplotlib
- Seaborn
- HTML, CSS, JavaScript
- FastAPI

## Backend API

Install the pinned backend/API dependencies into the Python 3.13 project
environment:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the API from the project root:

```powershell
.\venv\Scripts\python.exe -m uvicorn src.app:app --reload
```

`POST /predict` keeps its existing request and response format. The separate
`POST /explain` endpoint accepts the same validated `MachineData` JSON body and
returns the class-1 failure probability, its base value, and SHAP feature
contributions. It groups the three encoded machine-type features into
`Machine Type`; numerical contributions are mapped back to their sensor names.
Contributions are expressed in probability units.
The exact SHAP explanation uses a deterministic 100-row background sample
selected from the AI4I training split. Its contributions are checked against
the unrounded model probability with an absolute tolerance of `1e-10`; an
explanation is rejected if that verification fails.

SHAP values describe the model's feature contributions, not real-world causes
or guarantees. The model is experimental, uses the AI4I 2020 synthetic dataset,
and is not validated for real-world industrial use.

## Dataset

AI4I 2020 Predictive Maintenance Dataset

Source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

## Team Responsibilities

- Machine Learning, Data Analysis and Backend
- Frontend Development
- Presentation and Demo Video

## Project Status

🚧 Currently under development.

## Disclaimer

This project provides estimated machine failure risks based on the available dataset. Predictions are not guarantees of actual machine failure.