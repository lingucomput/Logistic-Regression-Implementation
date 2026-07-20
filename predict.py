import os
import json
import joblib
import numpy as np
import pandas as pd

import configuration as cfg
from preprocessing import remove_platform_noise, mandatory_cleaning, heavy_preprocessing

def flat_sampler_strategy(y): 
    pass

def hierarchical_lvl1_sampler_strategy(y): 
    pass

def preprocess_input(texts):
    series = pd.Series(texts).fillna("").astype(str)
    
    series = series.apply(remove_platform_noise)
    series = series.apply(mandatory_cleaning)
    
    if cfg.USE_PREPROCESSING:
        series = series.apply(heavy_preprocessing)
        
    return series

def execute_inference(texts):
    if not texts:
        raise ValueError("[ERROR] Input text array is empty.")
        
    df = pd.DataFrame({'original_text': texts})
    print(f"[INFO] Architecture Mode: {'Hierarchical' if cfg.USE_HIERARCHICAL else 'Flat'}")
    print("[INFO] Initiating preprocessing pipeline on input texts...")
    df['processed_text'] = preprocess_input(df['original_text'])
    
    X = df['processed_text']
    
    final_predictions = np.empty(len(X), dtype=object)
    confidence_scores = np.zeros(len(X), dtype=float)
    
    if cfg.USE_HIERARCHICAL:
        model_lvl1_path = os.path.join(cfg.MODEL_EXPORT_DIR, "model_level1.pkl")
        threshold_path = os.path.join(cfg.MODEL_EXPORT_DIR, cfg.THRESHOLD_FILE)
        
        if not (os.path.exists(model_lvl1_path) and os.path.exists(threshold_path)):
            raise FileNotFoundError("[ERROR] Level 1 artifacts missing. Execute train.py first.")
            
        model_lvl1 = joblib.load(model_lvl1_path)
        with open(threshold_path, 'r') as f:
            threshold = json.load(f)['best_threshold']
            
        pos_idx = list(model_lvl1.classes_).index('non-neutral')
        neg_idx = list(model_lvl1.classes_).index(cfg.BINARY_TARGET_LABEL)
        
        probs_lvl1 = model_lvl1.predict_proba(X)
        probs_non_neutral = probs_lvl1[:, pos_idx]
        
        neutral_mask = probs_non_neutral < threshold
        final_predictions[neutral_mask] = cfg.BINARY_TARGET_LABEL
        confidence_scores[neutral_mask] = probs_lvl1[neutral_mask, neg_idx]
        
        non_neutral_mask = ~neutral_mask
        if non_neutral_mask.sum() > 0:
            print(f"[INFO] Proceeding to Level 2 for {non_neutral_mask.sum()} instances...")
            model_lvl2 = joblib.load(os.path.join(cfg.MODEL_EXPORT_DIR, "model_level2.pkl"))
            X_l2 = X.loc[non_neutral_mask]
            
            pred_lvl2 = model_lvl2.predict(X_l2)
            probs_lvl2 = model_lvl2.predict_proba(X_l2)
            
            final_predictions[non_neutral_mask] = pred_lvl2
            confidence_scores[non_neutral_mask] = np.max(probs_lvl2, axis=1)
            
        df['predicted_label'] = final_predictions
        df['confidence_score'] = confidence_scores
        df['l1_non_neutral_probability'] = probs_non_neutral
        
    else:
        model_flat_path = os.path.join(cfg.MODEL_EXPORT_DIR, "model_flat.pkl")
        if not os.path.exists(model_flat_path):
            raise FileNotFoundError("[ERROR] Flat model artifact missing. Execute train.py first.")
            
        model_flat = joblib.load(model_flat_path)
        
        pred_flat = model_flat.predict(X)
        probs_flat = model_flat.predict_proba(X)
        
        df['predicted_label'] = pred_flat
        df['confidence_score'] = np.max(probs_flat, axis=1)
        
    return df

if __name__ == "__main__":
    sample_texts = [
        "saya tidak mengerti dengan cara kerja sistem ini.",
        "dasar orang bodoh, tidak tahu aturan sama sekali!",
        "pemerintah seharusnya lebih tanggap terhadap isu ekonomi saat ini.",
        "aku akan mencari dan menghabisimu jika kau berani muncul lagi."
    ]
    
    try:
        results = execute_inference(sample_texts)
        print("\n" + "=" * 60)
        print(" INFERENCE RESULTS ".center(60, "="))
        print("=" * 60)
        
        display_columns = ['original_text', 'predicted_label', 'confidence_score']
        print(results[display_columns].to_string(index=False))
        
        export_path = os.path.join(cfg.MODEL_EXPORT_DIR, "inference_results.csv")
        results.to_csv(export_path, index=False)
        print(f"\n[INFO] Complete inference records exported to {export_path}")
        
    except Exception as e:
        print(f"\n[FATAL] Inference operation halted: {e}")