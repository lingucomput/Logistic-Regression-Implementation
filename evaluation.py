import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from sklearn.metrics import classification_report, confusion_matrix

import configuration as cfg

# =============================================================================
# 1. NAMESPACE RESOLUTION (CRITICAL FOR UNPICKLING)
# =============================================================================
# Namespace ini wajib dipertahankan agar objek Pipeline yang menggunakan
# fungsi custom (seperti Imbalanced-Learn samplers) dapat di-load oleh joblib.
def flat_sampler_strategy(y):
    pass

def hierarchical_lvl1_sampler_strategy(y):
    pass

# =============================================================================
# 2. UTILITY FUNCTIONS
# =============================================================================
def load_json(filepath):
    with open(filepath, 'r') as f:
        return json.load(f)

def export_feature_coefficients(pipeline, model_name, top_n=20):
    """
    Ekstraksi bobot koefisien TF-IDF dan Logistic Regression dengan penanganan 
    nama steps yang lebih tangguh (robust step resolution).
    """
    try:
        # Resolusi dinamis untuk mengantisipasi penggunaan make_pipeline
        tfidf = pipeline.named_steps.get('tfidf', pipeline.steps[0][1])
        lr = pipeline.named_steps.get('lr', pipeline.steps[-1][1])
        
        feature_names = tfidf.get_feature_names_out()
        coefs = lr.coef_
        classes = lr.classes_
        
        records = []
        if len(classes) == 2:
            target_class = classes[1]
            top_indices = np.argsort(np.abs(coefs[0]))[-top_n:][::-1]
            for idx in top_indices:
                records.append({
                    'Class': target_class, 
                    'Feature': feature_names[idx], 
                    'Coefficient': coefs[0][idx]
                })
        else:
            for i, class_label in enumerate(classes):
                top_indices = np.argsort(np.abs(coefs[i]))[-top_n:][::-1]
                for idx in top_indices:
                    records.append({
                        'Class': class_label, 
                        'Feature': feature_names[idx], 
                        'Coefficient': coefs[i][idx]
                    })
                    
        df_coef = pd.DataFrame(records)
        export_path = os.path.join(cfg.MODEL_EXPORT_DIR, f"feature_coefficients_{model_name}.csv")
        df_coef.to_csv(export_path, index=False)
        print(f"[INFO] Feature coefficients for {model_name} exported successfully.")
    except Exception as e:
        print(f"[WARNING] Could not extract features for {model_name}. Error: {e}")

# =============================================================================
# 3. ROBUST PREDICTION LOGIC
# =============================================================================
def batched_predict(model, X, batch_size=500, desc="Predicting"):
    """
    Eksekusi batch inferensi diskrit. Dipaksa menggunakan loc/iloc agar
    terhindar dari inkonsistensi index pandas.
    """
    preds = []
    total_len = len(X)
    for i in tqdm(range(0, total_len, batch_size), desc=desc, unit="batch"):
        batch = X.iloc[i:i + batch_size]
        preds.extend(model.predict(batch))
    return np.array(preds)

def batched_predict_proba(model, X, batch_size=500, desc="Predicting Proba"):
    """
    Eksekusi batch inferensi probabilistik.
    """
    probs = []
    total_len = len(X)
    for i in tqdm(range(0, total_len, batch_size), desc=desc, unit="batch"):
        batch = X.iloc[i:i + batch_size]
        probs.extend(model.predict_proba(batch))
    return np.array(probs)

# =============================================================================
# 4. EVALUATION & EXPORT LOGIC
# =============================================================================
def evaluate_model():
    print(f"\n[INFO] Loading Metadata from {cfg.METADATA_FILE}...")
    metadata_path = os.path.join(cfg.MODEL_EXPORT_DIR, cfg.METADATA_FILE)
    if os.path.exists(metadata_path):
        metadata = load_json(metadata_path)
        print(f"[INFO] Transparency Log - Preprocessing: {'Enabled' if metadata.get('preprocessing') else 'Disabled'}")
        print(f"[INFO] Transparency Log - Augmentation: {'Yes' if metadata.get('augmentation') else 'No'}")
    else:
        print(f"[WARNING] Metadata file not found in {cfg.MODEL_EXPORT_DIR}.")

    # MUTLAK 1: Load Test Set strictly from the isolated split
    test_file_path = os.path.join(cfg.MODEL_EXPORT_DIR, "test_split.csv")
    print(f"[INFO] Transparency Log: System is utilizing isolated pre-cached Test Set from {test_file_path}")
    df_test = pd.read_csv(test_file_path)
    
    # Casting eksplisit untuk mencegah error pada skema teks yang kosong (NaN)
    df_test[cfg.TEXT_COLUMN_INPUT] = df_test[cfg.TEXT_COLUMN_INPUT].fillna("").astype(str)
    X_test = df_test[cfg.TEXT_COLUMN_INPUT]
    y_true = df_test[cfg.LABEL_COLUMN_INPUT].tolist()
    
    final_predictions = []

    # ==========================================
    # SCHEMA: HIERARCHICAL
    # ==========================================
    if cfg.USE_HIERARCHICAL:
        print("\n[INFO] --- Initializing Hierarchical Inference ---")
        
        model_lvl1 = joblib.load(os.path.join(cfg.MODEL_EXPORT_DIR, "model_level1.pkl"))
        model_lvl2 = joblib.load(os.path.join(cfg.MODEL_EXPORT_DIR, "model_level2.pkl"))
        
        export_feature_coefficients(model_lvl1, "lvl1")
        export_feature_coefficients(model_lvl2, "lvl2")
        
        # MUTLAK 2: Load Threshold dan hindari hardcoding index
        thresh_data = load_json(os.path.join(cfg.MODEL_EXPORT_DIR, cfg.THRESHOLD_FILE))
        best_thresh = thresh_data["best_threshold"]
        target_class_idx = thresh_data.get("target_class_idx", 1) # Asumsi standar index 1 jika metadata tidak lengkap
        print(f"[INFO] Enforcing optimized Level 1 Threshold: {best_thresh:.4f}")
        
        # Level 1 Prediction
        print("\n[INFO] Executing Level 1 (Binary) Predictions...")
        probs_lvl1 = batched_predict_proba(model_lvl1, X_test, desc="Level 1 Inference")
        
        # Ekstraksi probabilitas untuk kelas target spesifik
        preds_l1_hard = (probs_lvl1[:, target_class_idx] >= best_thresh).astype(int)
        
        # Level 2 Prediction Routing (Dioptimalkan menggunakan Masking NumPy / Pandas Pandas iloc)
        print("\n[INFO] Executing Level 2 (Multiclass) Predictions for non-neutral instances...")
        final_preds_array = np.empty(len(X_test), dtype=object)
        
        mask_lvl2 = preds_l1_hard == 1
        
        # Penugasan kelas netral untuk sampel yang tidak lolos threshold level 1
        final_preds_array[~mask_lvl2] = cfg.BINARY_TARGET_LABEL
        
        # Evaluasi bersyarat untuk level 2 menggunakan vektorisasi slice
        if mask_lvl2.sum() > 0:
            X_test_lvl2 = X_test.iloc[np.where(mask_lvl2)[0]]
            preds_lvl2 = batched_predict(model_lvl2, X_test_lvl2, desc="Level 2 Inference")
            final_preds_array[mask_lvl2] = preds_lvl2
            
        final_predictions = final_preds_array.tolist()

    # ==========================================
    # SCHEMA: FLAT
    # ==========================================
    else:
        print("\n[INFO] --- Initializing Flat Baseline Inference ---")
        model_flat = joblib.load(os.path.join(cfg.MODEL_EXPORT_DIR, "model_flat.pkl"))
        export_feature_coefficients(model_flat, "flat")
        
        print("\n[INFO] Executing Flat Predictions...")
        final_predictions = batched_predict(model_flat, X_test, desc="Flat Inference").tolist()

    # ==========================================
    # REPORTING & VISUALIZATION
    # ==========================================
    print("\n[INFO] Generating Evaluation Metrics...")
    
    unique_labels = sorted(list(set(y_true) | set(final_predictions)))
    
    # 1. Classification Report
    report_str = classification_report(y_true, final_predictions, labels=unique_labels, digits=4)
    print("\n" + "="*60)
    print("GLOBAL CLASSIFICATION REPORT")
    print("="*60)
    print(report_str)
    
    # 2. Text-based Confusion Matrix
    cm = confusion_matrix(y_true, final_predictions, labels=unique_labels)
    cm_df = pd.DataFrame(
        cm, 
        index=[f"Act: {lbl}" for lbl in unique_labels], 
        columns=[f"Pred: {lbl}" for lbl in unique_labels]
    )
    cm_str = cm_df.to_string()
    
    print("\n" + "="*60)
    print("CONFUSION MATRIX (TABULAR)")
    print("="*60)
    print(cm_str)
    
    # 3. Export to evaluation_results.txt
    with open(os.path.join(cfg.MODEL_EXPORT_DIR, "evaluation_results.txt"), "w") as f:
        f.write("GLOBAL CLASSIFICATION REPORT\n")
        f.write("="*60 + "\n")
        f.write(report_str)
        f.write("\n\n")
        f.write("CONFUSION MATRIX\n")
        f.write("="*60 + "\n")
        f.write(cm_str)
        
    # 4. Graphical Confusion Matrix (.png)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=unique_labels, yticklabels=unique_labels)
    plt.title(f"Confusion Matrix ({'Hierarchical' if cfg.USE_HIERARCHICAL else 'Flat'} Schema)")
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(cfg.MODEL_EXPORT_DIR, "confusion_matrix.png"), dpi=300)
    print(f"\n[INFO] High-resolution Confusion Matrix saved to confusion_matrix.png")
    
    # 5. Error Analysis Export (Absolute representation of entire dataset)
    df_test['Actual_Label'] = y_true
    df_test['Predicted_Label'] = final_predictions
    
    conditions = [
        df_test['Actual_Label'] == df_test['Predicted_Label']
    ]
    choices = [
        "Correct"
    ]
    df_test['Prediction_Status'] = np.select(
        conditions, 
        choices, 
        default="Misclassified: Predicted " + df_test['Predicted_Label'] + " but Actual " + df_test['Actual_Label']
    )
    
    export_cols = [cfg.TEXT_COLUMN_INPUT, 'Actual_Label', 'Predicted_Label', 'Prediction_Status']
    error_analysis_df = df_test[export_cols]
    
    error_path = os.path.join(cfg.MODEL_EXPORT_DIR, "error_analysis_test.xlsx")
    error_analysis_df.to_excel(error_path, index=False, engine='openpyxl')
    print(f"[INFO] Error Analysis successfully exported to {error_path}")
    print("=" * 60)

if __name__ == "__main__":
    evaluate_model()