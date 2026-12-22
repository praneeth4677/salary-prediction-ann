# AI Salary Prediction using ANN

A Streamlit application that predicts annual salary in USD using a trained Artificial Neural Network (ANN).

## Project files

- `app.py` — Streamlit user interface and inference/preprocessing pipeline.
- `final_ann_model.keras` — trained Keras ANN model.
- `scaler.pkl` — fitted StandardScaler used during model training.
- `encoder.pkl` — fitted OneHotEncoder for categorical features.
- `mlb.pkl` — fitted MultiLabelBinarizer for required skills.
- `feature_columns.pkl` — exact 130-feature order expected by the model.
- `requirements.txt` — Python dependencies.

## Model details

- Task: Regression (salary prediction in USD).
- Architecture: 124 → 64 → 32 hidden neurons, ReLU activations, one linear output.
- Optimizer: Adam.
- Loss: Mean Squared Error.
- Selected maximum epochs: 50.
- Batch size: 32.
- Dropout: 0.
- Reported test results from the training notebook: R² = 0.8847, MAE = 14,788.85, RMSE = 20,510.95.

These metrics are the reported notebook results, not a guarantee of performance on every new input.

## Run locally

Use Python 3.11 in a virtual environment.

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy with Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Open https://share.streamlit.io/.
3. Create an app and select the repository, `main` branch, and `app.py`.
4. Deploy.

## Important preprocessing note

The application uses the fitted scaler, one-hot encoder, skill binarizer, and feature-column order from training. Do not refit these artifacts for inference. The app recreates the notebook's ordinal mappings, date features, skill multi-hot encoding, nominal one-hot encoding, and scaling.

Predictions are estimates in USD and should not be treated as guaranteed salary offers.
