import pandas as pd
import numpy as np
import logging
import shap
import pickle
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

#Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

#####################################################################
# STEP 1: Load Data
#####################################################################
df = pd.read_csv('data/data.csv',   index_col=0)
df_labels = pd.read_csv('data/labels.csv', index_col=0)

df = df.select_dtypes(include='number') #only keep numeric columns (genes)

logger.info(f"Loaded: {df.shape[0]} patients, {df.shape[1]} genes")
logger.info(f"Class distribution:\n{df_labels['Class'].value_counts()}")
logger.info(f"Missing values: {df.isnull().sum().sum()}")

#####################################################################
# STEP 2: Encode Target
#####################################################################
le = LabelEncoder()
y = le.fit_transform(df_labels['Class'])
class_names = le.classes_
logger.info(f"Classes: {class_names}")

#####################################################################
# STEP 3: Dimensionality Reduction — outside pipeline
#
# Stage 1: VarianceThreshold
# Stage 2: SelectKBest (f_classif)
#####################################################################

logger.info("Applying variance filter...")
var_selector  = VarianceThreshold(threshold=0.1)
df_var        = var_selector.fit_transform(df)

var_gene_names = df.columns[var_selector.get_support()].tolist()
logger.info(f"After variance filter: {len(var_gene_names)} genes")

logger.info("Applying SelectKBest...")
kbest_selector  = SelectKBest(score_func=f_classif, k=500)
X_reduced       = kbest_selector.fit_transform(df_var, y)

# Recover the 500 selected gene names
selected_mask   = kbest_selector.get_support() #returns boolean (true, false - keep, remove for each gene)
gene_names_500  = [var_gene_names[i] for i, s in enumerate(selected_mask) if s]
logger.info(f"After SelectKBest: {len(gene_names_500)} genes selected")

# Build clean DataFrame with gene names intact
X = pd.DataFrame(X_reduced, columns=gene_names_500, index=df.index) 

#####################################################################
# STEP 4: Train/Test Split
#####################################################################
#need to do this before the model training to prevent data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")

X_test.iloc[:3].to_csv('test_patient.csv')

print("Saved test_patient.csv")
print(f"Shape: {X_test.iloc[:3].shape}")
print(f"First patient ID: {X_test.index[0]}")

#####################################################################
# STEP 5: Random Forest Pipeline
#Random Forest is well suited to gene expression data because it can 
#handle large numbers of features, captures complex non-linear relationships 
#between genes, and is robust to noisy or irrelevant variables. 
#It also provides feature importance scores and works efficiently with SHAP, 
#making its predictions biologically interpretable.
#####################################################################
logger.info("Training Random Forest pipeline...")

rf_pipeline = ImbPipeline([
    ('imputer', SimpleImputer(strategy='median')), #fill in missing values with median
    ('scaler',  StandardScaler()), #scale the data
    ('smote',   SMOTE(random_state=42)), #balance classes
    ('clf',     RandomForestClassifier(
                    class_weight=None,
                    random_state=42,
                    n_jobs=-1
                ))
])

rf_params = {
    'clf__n_estimators':     [100, 200], #number of trees
    'clf__max_depth':        [10, 20], #depth of tree, smaller = less overfitting
    'clf__min_samples_leaf': [5, 10], #min samples per leaf, larger = less overfitting
}

rf_search = RandomizedSearchCV( #this tries different combinations of hyperparameters to find the best one
    rf_pipeline, rf_params,
    n_iter=10, cv=5, #try 10 combinations of hyperparameters, 5-fold cross-validation
    scoring='f1_macro', #this is used as tumour classes are imbalanced, macro averages the F1 score across classes
    n_jobs=-1, random_state=42, verbose=1
)

rf_search.fit(X_train, y_train)
logger.info(f"Best RF params: {rf_search.best_params_}")
logger.info(f"Best RF CV F1:  {rf_search.best_score_:.4f}")

best_rf = rf_search.best_estimator_ #save the best model as a variable for later use 

y_pred_rf = best_rf.predict(X_test)
logger.info(f"RF Classification Report:\n"
            f"{classification_report(y_test, y_pred_rf, target_names=class_names)}")

#Draw a confusion matrix for the Random Forest model
ConfusionMatrixDisplay.from_estimator(
    best_rf, X_test, y_test,
    display_labels=class_names, cmap='Blues'
)
plt.title("Random Forest Confusion Matrix")
plt.tight_layout()
plt.savefig("random_forest_confusion_matrix.png", dpi=150)

#save the model as a pickle file
rf_file_path = 'output/rf_pipeline.sav'
pickle.dump(best_rf, open(rf_file_path, 'wb')) #save the best model 

#####################################################################
# STEP 6:Neural Network Pipeline
# maybe not the best choice for gene expression data, but included for comparison
#not enough patients for training 
#learns by adjusting weights between interconnected layers of neurons, 
#allowing it to model very complex patterns in the data.
#####################################################################
logger.info("Training Neural Network pipeline...")

nn_pipeline = ImbPipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler()),
    ('smote',   SMOTE(random_state=42)),
    ('mlp',     MLPClassifier(
                    activation='relu', #non-linear, learn complex gene interactions
                    solver='adam',
                    max_iter=300, #max 300 training iterations
                    early_stopping=True, #stop early if convergence is reached
                    random_state=42,
                    verbose=False #don't print training progress to console
                ))
])

nn_params = {
    'mlp__hidden_layer_sizes': [(32, 16), (64, 32), (128, 64)],
    'mlp__alpha':              [0.0001, 0.001, 0.01],
    'mlp__learning_rate_init': [0.001, 0.0001],
}

nn_search = RandomizedSearchCV(
    nn_pipeline, nn_params,
    n_iter=10, cv=5,
    scoring='f1_macro',
    n_jobs=-1, random_state=42, verbose=1
)

nn_search.fit(X_train, y_train)
logger.info(f"Best NN params: {nn_search.best_params_}")
logger.info(f"Best NN CV F1:  {nn_search.best_score_:.4f}")

best_nn = nn_search.best_estimator_

y_pred_nn = best_nn.predict(X_test)
logger.info(f"NN Classification Report:\n"
            f"{classification_report(y_test, y_pred_nn, target_names=class_names)}")

#Draw a confusion matrix for the Neural Network model
ConfusionMatrixDisplay.from_estimator(
    best_nn, X_test, y_test,
    display_labels=class_names, cmap='Blues'
)
plt.title("Neural Network Confusion Matrix")
plt.tight_layout()
plt.savefig("neural_network_confusion_matrix.png", dpi=150)

#save the model as a pickle file
nn_file_path = 'output/nn_pipeline.sav'
pickle.dump(best_nn, open(nn_file_path, 'wb'))

#####################################################################
# STEP 7: SHAP — Gene-Level Interpretability
#shap explains the output of machine learning models 
#####################################################################
logger.info("Running SHAP analysis...")

# Extract fitted steps from the best RF pipeline
# Do NOT apply SMOTE as SHAP should explain real patient data
best_rf_pipeline = rf_search.best_estimator_

rf_imputer = best_rf_pipeline.named_steps['imputer'] #imputer step (missing values)
rf_scaler  = best_rf_pipeline.named_steps['scaler'] #scaler step (standardization)
rf_clf     = best_rf_pipeline.named_steps['clf'] #classifier step (random forest)

# Transform X_train through imputer + scaler only
#do manually
X_train_transformed = rf_scaler.transform(
    rf_imputer.transform(X_train)
)
X_test_transformed = rf_scaler.transform(
    rf_imputer.transform(X_test)
)

X_train_shap = pd.DataFrame(X_train_transformed, columns=gene_names_500) #put into datadrame
X_test_shap  = pd.DataFrame(X_test_transformed,  columns=gene_names_500) #again, into dataframe

# Subsample for speed — 200 is enough for stable estimates
X_shap_sample = X_train_shap.iloc[:200]

# Run TreeExplainer
rf_explainer = shap.TreeExplainer(rf_clf)
rf_shap_vals = rf_explainer.shap_values(X_shap_sample) #creates a list of arrays, one per class, each array shape: (n_samples, n_genes)

# rf_shap_vals: list of arrays, one per class
# Each array shape: (n_samples, n_genes)
logger.info(f"SHAP values computed. Classes: {len(rf_shap_vals)}, "
            f"Genes: {rf_shap_vals[0].shape[1]}")


# Extract and save top 10 genes per class
rf_top_genes = {}
for i, cancer in enumerate(class_names):
    mean_abs = np.abs(rf_shap_vals[i]).mean(axis=0) #ignores direction 
    top_idx  = np.argsort(mean_abs)[::-1][:10] #sort genes by importance, descending, take top 10
    rf_top_genes[cancer] = [
        {'gene': gene_names_500[j], 'importance': round(float(mean_abs[j]), 6)}
        for j in top_idx
    ]
    logger.info(f"Top gene for {cancer}: {rf_top_genes[cancer][0]['gene']}")

# Save all artefacts needed by Flask
pickle.dump(rf_explainer,      open('output/rf_shap_explainer.pkl', 'wb'))
pickle.dump(var_selector,      open('output/variance_selector.pkl', 'wb'))
pickle.dump(kbest_selector,    open('output/kbest_selector.pkl',    'wb'))
pickle.dump(le,                open('output/label_encoder.pkl',     'wb'))
pickle.dump(gene_names_500,    open('output/gene_names.pkl',        'wb'))
pickle.dump(rf_top_genes,      open('output/rf_top_genes.pkl',      'wb'))

logger.info("All artefacts saved. Training complete.")