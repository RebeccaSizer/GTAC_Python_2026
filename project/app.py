import os
import pickle
import logging
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
import shap

# --- Logging ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('flask.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# --- Load all artefacts at startup ---
OUTPUT = 'output'

rf_pipeline    = pickle.load(open(f'{OUTPUT}/rf_pipeline.sav',       'rb'))
rf_explainer   = pickle.load(open(f'{OUTPUT}/rf_shap_explainer.pkl', 'rb'))
gene_names_500 = pickle.load(open(f'{OUTPUT}/gene_names.pkl',        'rb'))
le             = pickle.load(open(f'{OUTPUT}/label_encoder.pkl',     'rb'))
rf_top_genes   = pickle.load(open(f'{OUTPUT}/rf_top_genes.pkl',      'rb'))

class_names = le.classes_

TUMOUR_INFO = {
    'BRCA': 'Breast Invasive Carcinoma',
    'KIRC': 'Kidney Renal Clear Cell Carcinoma',
    'COAD': 'Colon Adenocarcinoma',
    'LUAD': 'Lung Adenocarcinoma',
    'PRAD': 'Prostate Adenocarcinoma',
}

logger.info("All artefacts loaded. Flask app ready.")


def preprocess_patient(df_input):
    """
    Aligns patient gene columns to exactly the 500 training genes
    in the correct order. Missing genes filled with 0, extra dropped.
    """
    missing = [g for g in gene_names_500 if g not in df_input.columns]
    extra   = [g for g in df_input.columns if g not in gene_names_500]

    if missing:
        logger.warning(f"{len(missing)} training genes missing — filling with 0")
    if extra:
        logger.info(f"{len(extra)} extra genes in patient file — dropping")

    return df_input.reindex(columns=gene_names_500, fill_value=0.0) #filter to just top 500 genes


def get_shap_explanation(X_ready, pred_idx):
    """
    Runs SHAP TreeExplainer on a single patient.
    Returns top 10 genes driving the predicted class with direction.
    """
    rf_imputer = rf_pipeline.named_steps['imputer']
    rf_scaler  = rf_pipeline.named_steps['scaler']
    rf_clf     = rf_pipeline.named_steps['clf']

    X_transformed = rf_scaler.transform(rf_imputer.transform(X_ready))
    X_df          = pd.DataFrame(X_transformed, columns=gene_names_500)

    shap_vals    = rf_explainer.shap_values(X_df)
    shap_patient = shap_vals[pred_idx][0]

    top_idx   = np.argsort(np.abs(shap_patient))[::-1][:10]
    top_genes = [
        {
            'gene':       gene_names_500[j],
            'shap_value': round(float(shap_patient[j]), 4),
            'direction':  'promotes' if shap_patient[j] > 0 else 'suppresses'
        }
        for j in top_idx
    ]
    return top_genes


@app.route('/')
def home():
    return render_template('index.html', tumour_info=TUMOUR_INFO)


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files or request.files['file'].filename == '':
        return render_template('index.html',
                               error="No file uploaded.",
                               tumour_info=TUMOUR_INFO)
    try:
        df_input = pd.read_csv(request.files['file'], index_col=0)
        logger.info(f"Prediction request: {df_input.shape}")

        # Preprocess
        X_ready = preprocess_patient(df_input)

        # Predict
        pred_idx   = rf_pipeline.predict(X_ready)[0]
        pred_proba = rf_pipeline.predict_proba(X_ready)[0]
        pred_label = le.inverse_transform([pred_idx])[0]
        confidence = round(float(pred_proba.max()) * 100, 1)

        # Low confidence flag
        low_confidence = confidence < 50

        # SHAP gene explanation
        top_genes = get_shap_explanation(X_ready, pred_idx)

        # All class probabilities for the bar chart
        probabilities = {
            le.inverse_transform([i])[0]: round(float(p) * 100, 1)
            for i, p in enumerate(pred_proba)
        }

        logger.info(f"Prediction: {pred_label} ({confidence}%) | "
                    f"Top gene: {top_genes[0]['gene'] if top_genes else 'N/A'}")

        return render_template('index.html',
                               result=True,
                               pred_label=pred_label,
                               confidence=confidence,
                               low_confidence=low_confidence,
                               probabilities=probabilities,
                               top_genes=top_genes,
                               tumour_info=TUMOUR_INFO,
                               patient_id=df_input.index[0])

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return render_template('index.html',
                               error=str(e),
                               tumour_info=TUMOUR_INFO)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)