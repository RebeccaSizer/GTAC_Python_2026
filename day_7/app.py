import os
import pickle as pk
import pandas as pd
import numpy as np
from flask import Flask, render_template, request
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

app = Flask(__name__)

# 1. Load the pipeline model securely

rf_model = pk.load(open('rf_model.sav', 'rb'))
nb_model = pk.load(open('nb_model.sav', 'rb'))
nn_model = pk.load(open('nn_model.sav', 'rb'))

MODEL_REGISTRY = {
    'random_forest': rf_model,
    'neural_network': nn_model,
    'naive_bayes': nb_model
    }



# ADAPTATION ZONE: UPDATE THESE TO MATCH YOUR X_TRAIN COLUMNS EXACTLY
# List ALL categorical features in the exact order they appear in X_train
mc_variants = [
    '3_prime_UTR_variant',
    '5_prime_UTR_variant',
    'frameshift_variant',
    'genic_downstream_transcript_variant',
    'genic_upstream_transcript_variant',
    'inframe_deletion',
    'inframe_indel',
    'inframe_insertion',
    'initiator_codon_variant',
    'intron_variant',
    'missense_variant',
    'no_sequence_alteration',
    'non-coding_transcript_variant',
    'nonsense',
    'splice_acceptor_variant',
    'splice_donor_variant',
    'stop_lost',
    'synonymous_variant'
]

# List ALL numerical features in the exact order they appear in X_train
# (e.g., If you omitted 'RS_Present', remove it from this list)
numeric_features = [
    'gene_length',
    'pLI',
    'RS_present'
]

# =====================================================================
# 2. Automatically pass variables to UI fields using a Context Processor
@app.context_processor
def inject_global_vars():
    return dict(mc_variants=mc_variants, numeric_features=numeric_features)

# ====================================================================
# 3. DYNAMIC FEATURE FORMATTER (Constructs the row shape for inference)
def format_features(form_data):
    # Dynamically extract chosen variant categorical encoding
    chosen_variant = form_data['mc_variant']
    variant_vals = [1 if variant == chosen_variant else 0 for variant in mc_variants]
    # Dynamically extract numeric inputs based on your list

    num_vals = [float(form_data[feat.lower()]) for feat in numeric_features]
    # Concatenate features. Ensure the order matches X_train exactly!
    # Example: [Categorical structural columns] + [Numeric column blocks]
    full_feature_row = variant_vals + num_vals
    return np.array([full_feature_row]) # Returns valid 2D array shape: (1, total_features)

@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:

        # Pick model from form
        model_choice = request.form.get('model_choice', 'random_forest')
        model = MODEL_REGISTRY.get(model_choice, rf_model)

        # MODEL SAFEGUARDS: Validate numeric bounds before running inference
        if 'gene_length' in request.form:
            gene_len = float(request.form['gene_length'])
            
            if gene_len < 0 or gene_len > 2500000:
                raise ValueError("Gene length falls outside realistic bounds.")

        if 'pli' in request.form:                          # lowercase
            pli = float(request.form['pli'])
            if not (0 <= pli <= 1):
                raise ValueError("pLI score must be a probability between 0 and 1.")

        if 'rs_present' in request.form:                   # lowercase
            rs_present = float(request.form['rs_present'])
            if rs_present not in (0, 1):                   # must be binary, not just 0-1
                raise ValueError("RS_present must be 0 or 1.")
            
            if not (0 <= rs_present <= 1):
                raise ValueError("RS_present must be a probability between 0 and 1.")

        # Reconstruct custom array matrix dynamically using the helper function
        final_features = format_features(request.form)
        
        # Pipeline execution (my pipeline includes an Imputer, Scaler, and Estimator to run sequentially,
        #yours does not need to include these preprocesses)
        probabilities = model.predict_proba(final_features)[0]
        prob_pathogenic = probabilities[1] * 100
        
        # MODEL SAFEGUARDS: Calibrate certainty thresholds
        certainty_score = abs(prob_pathogenic - 50) * 2
        certainty_label = "Certain" if certainty_score >= 80 else "Fairly Certain" if certainty_score >= 60 else "Uncertain"

        result_text = f"Pathogenic Probability: {prob_pathogenic:.2f}%. Confidence: {certainty_label}."
        return render_template('index.html', result=result_text, result_class="result-certain")
    
    except Exception as e:
        return render_template('index.html', result=f"Error: {str(e)}", result_class="result-uncertain")


@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    if 'file' not in request.files or request.files['file'].filename == '':
        return render_template('index.html', batch_error="No file selected")
    try:
        model_choice = request.form.get('model_choice', 'random_forest')
        selected_model = models[model_choice]
        df = pd.read_csv(request.files['file'])
        # 1. Vectorised encoding of your custom categorical categories
        encoded_variants = []
        for v in df['mc_variant']:
            encoded_variants.append([1 if variant == v else 0 for variant in mc_variants])
        encoded_variants = np.array(encoded_variants)
        
        # 2. Vectorised slice of your custom numeric configurations
        numeric_data = df[numeric_features].values
        
        # 3. HORIZONTAL STACKING: Order must mirror format_features exactly!
        final_matrix = np.hstack([encoded_variants, numeric_data])
        
        # 4. Matrix calculation
        probabilities = selected_model.predict_proba(final_matrix)
        df['Pathogenic_Probability_Pct'] = probabilities[:, 1] * 100
        
        # Extract features dynamically for display
        output_cols = numeric_features + ['mc_variant', 'Pathogenic_Probability_Pct']
        formatted_results = df[output_cols].to_dict(orient='records')
        return render_template('index.html', batch_results=formatted_results)
    
    except Exception as e:
        return render_template('index.html', batch_error=f"Error processing CSV: {str(e)}")

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)