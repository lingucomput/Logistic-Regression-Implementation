import os
import sys
import json
import joblib
import subprocess
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedShuffleSplit, StratifiedGroupKFold, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

import configuration as cfg
from preprocessing import get_data

if cfg.USE_UNDERSAMPLING:
    from imblearn.pipeline import Pipeline
    from imblearn.under_sampling import RandomUnderSampler
else:
    from sklearn.pipeline import Pipeline

def flat_sampler_strategy(y):
    counts = pd.Series(y).value_counts().to_dict()
    target = cfg.BINARY_TARGET_LABEL
    if target in counts:
        counts[target] = max(1, int(counts[target] * cfg.UNDERSAMPLING_PERCENTAGE))
    return counts

def hierarchical_lvl1_sampler_strategy(y):
    counts = pd.Series(y).value_counts().to_dict()
    target = cfg.BINARY_TARGET_LABEL
    non_neutral_count = sum(v for k, v in counts.items() if k != target)
    if target in counts and non_neutral_count > 0:
        counts[target] = non_neutral_count
    return counts

def prepare_datasets(df_orig, df_aug):
    print("[INFO] Executing StratifiedShuffleSplit (70:15:15) on original population...")
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(cfg.VAL_SIZE + cfg.TEST_SIZE), random_state=cfg.RANDOM_SEED)
    train_idx, temp_idx = next(sss1.split(df_orig, df_orig[cfg.LABEL_COLUMN_INPUT]))
    
    df_train_orig = df_orig.iloc[train_idx].copy()
    df_temp = df_orig.iloc[temp_idx].copy()
    
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.5, random_state=cfg.RANDOM_SEED)
    val_idx, test_idx = next(sss2.split(df_temp, df_temp[cfg.LABEL_COLUMN_INPUT]))
    
    df_val = df_temp.iloc[val_idx].copy()
    df_test = df_temp.iloc[test_idx].copy()

    if cfg.USE_AUGMENTATION:
        print("[INFO] Injecting augmented data into Training set (Parent ID matching)...")
        train_parent_ids = df_train_orig[cfg.PARENT_ID_INPUT].unique()
        df_aug_filtered = df_aug[df_aug[cfg.PARENT_ID_AUGMENTATION].isin(train_parent_ids)].copy()
        
        df_aug_filtered = df_aug_filtered.rename(columns={
            cfg.PARENT_ID_AUGMENTATION: cfg.PARENT_ID_INPUT,
            cfg.TEXT_COLUMN_AUGMENTATION: cfg.TEXT_COLUMN_INPUT,
            cfg.LABEL_COLUMN_AUGMENTATION: cfg.LABEL_COLUMN_INPUT
        })
        
        valid_cols = [cfg.TEXT_COLUMN_INPUT, cfg.LABEL_COLUMN_INPUT, cfg.PARENT_ID_INPUT]
        if 'Data_Heavy' in df_train_orig.columns and 'Data_Heavy' in df_aug_filtered.columns:
            valid_cols.append('Data_Heavy')
            
        df_train = pd.concat([df_train_orig[valid_cols], df_aug_filtered[valid_cols]], ignore_index=True)
        
        print("[INFO] Executing internal deduplication on the combined Training set...")
        df_train = df_train.drop_duplicates(subset=[cfg.TEXT_COLUMN_INPUT]).reset_index(drop=True)
        print(f"[INFO] Final absolute train size after deduplication: {len(df_train)}")
    else:
        df_train = df_train_orig.copy()

    if cfg.USE_PREPROCESSING:
        print("[INFO] Instantly applying heavy preprocessing post-split via CACHE lookup...")
        
        df_train[cfg.TEXT_COLUMN_INPUT] = df_train['Data_Heavy']
        df_val[cfg.TEXT_COLUMN_INPUT] = df_val['Data_Heavy']
        df_test[cfg.TEXT_COLUMN_INPUT] = df_test['Data_Heavy']
        
        print("[INFO] Executing secondary internal deduplication post-stemming on Training set...")
        df_train = df_train.drop_duplicates(subset=[cfg.TEXT_COLUMN_INPUT]).reset_index(drop=True)

    return df_train, df_val, df_test

def build_pipeline(sampler_strategy=None, use_class_weight=False):
    # Pipeline murni TF-IDF (tanpa ColumnTransformer karena fitur ortografi dihapus)
    steps = [
        ('tfidf', TfidfVectorizer(max_features=cfg.TFIDF_MAX_FEATURES, ngram_range=cfg.TFIDF_NGRAM_RANGE))
    ]
    
    if cfg.USE_UNDERSAMPLING and sampler_strategy:
        steps.append(('sampler', RandomUnderSampler(sampling_strategy=sampler_strategy, random_state=cfg.RANDOM_SEED)))
        
    lr_kwargs = {
        'max_iter': cfg.LR_MAX_ITER,
        'tol': cfg.LR_TOL,
        'solver': cfg.SOLVER,
        'random_state': cfg.RANDOM_SEED
    }
    
    if use_class_weight or (not cfg.USE_UNDERSAMPLING and sampler_strategy is None):
        lr_kwargs['class_weight'] = cfg.LR_CLASS_WEIGHT
        
    steps.append(('lr', LogisticRegression(**lr_kwargs)))
    return Pipeline(steps)

def train_flat_model(X_train, y_train, groups_train):
    print("\n[INFO] Starting Flat Model (Baseline) Optimization...")
    pipeline = build_pipeline(sampler_strategy=flat_sampler_strategy if cfg.USE_UNDERSAMPLING else None)
    
    param_grid = {'lr__C': cfg.LR_C}
    sgkf = StratifiedGroupKFold(n_splits=cfg.CV_FOLDS, shuffle=True, random_state=cfg.RANDOM_SEED)
    
    grid = GridSearchCV(pipeline, param_grid, cv=sgkf, scoring='f1_macro', n_jobs=-1, verbose=3)
    grid.fit(X_train, y_train, groups=groups_train)
    
    print(f"[INFO] Best C Flat: {grid.best_params_['lr__C']} | Best F1-Macro (CV): {grid.best_score_:.4f}")
    
    joblib.dump(grid.best_estimator_, os.path.join(cfg.MODEL_EXPORT_DIR, "model_flat.pkl"))
    return grid.best_estimator_

def train_hierarchical_model(X_train, y_train, groups_train, X_val, y_val_lvl1):
    print("\n[INFO] Starting Hierarchical Level 1 (Binary: Neutral vs Non-Neutral)...")
    
    y_train_lvl1 = y_train.apply(lambda x: cfg.BINARY_TARGET_LABEL if x == cfg.BINARY_TARGET_LABEL else 'non-neutral')
    
    pipe_lvl1 = build_pipeline(sampler_strategy=hierarchical_lvl1_sampler_strategy if cfg.USE_UNDERSAMPLING else None)
    sgkf_lvl1 = StratifiedGroupKFold(n_splits=cfg.CV_FOLDS, shuffle=True, random_state=cfg.RANDOM_SEED)
    grid_lvl1 = GridSearchCV(pipe_lvl1, {'lr__C': cfg.LR_C}, cv=sgkf_lvl1, scoring='f1_macro', n_jobs=-1, verbose=3)
    grid_lvl1.fit(X_train, y_train_lvl1, groups=groups_train)
    model_lvl1 = grid_lvl1.best_estimator_
    
    print("[INFO] Optimizing Level 1 Threshold on Validation Set...")
    pos_idx = list(model_lvl1.classes_).index('non-neutral')
    
    probs_val = model_lvl1.predict_proba(X_val)[:, pos_idx]
    
    best_thresh, best_f1 = 0.5, 0.0
    for thresh in np.arange(0.1, 0.9, 0.05):
        preds = ['non-neutral' if p >= thresh else cfg.BINARY_TARGET_LABEL for p in probs_val]
        f1 = f1_score(y_val_lvl1, preds, average='macro')
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thresh
            
    print(f"[INFO] Best Level 1 Threshold: {best_thresh:.4f} (Val F1-Macro: {best_f1:.4f})")
    with open(os.path.join(cfg.MODEL_EXPORT_DIR, cfg.THRESHOLD_FILE), 'w') as f:
        json.dump({'best_threshold': float(best_thresh)}, f)
        
    joblib.dump(model_lvl1, os.path.join(cfg.MODEL_EXPORT_DIR, "model_level1.pkl"))

    print("\n[INFO] Starting Hierarchical Level 2 (Multiclass)...")
    mask_lvl2 = y_train != cfg.BINARY_TARGET_LABEL
    X_train_lvl2 = X_train.loc[mask_lvl2]
    y_train_lvl2 = y_train.loc[mask_lvl2]
    groups_train_lvl2 = groups_train[mask_lvl2]
    
    pipe_lvl2 = build_pipeline(sampler_strategy=None, use_class_weight=True)
    sgkf_lvl2 = StratifiedGroupKFold(n_splits=cfg.CV_FOLDS, shuffle=True, random_state=cfg.RANDOM_SEED)
    grid_lvl2 = GridSearchCV(pipe_lvl2, {'lr__C': cfg.LR_C}, cv=sgkf_lvl2, scoring='f1_macro', n_jobs=-1, verbose=3)
    grid_lvl2.fit(X_train_lvl2, y_train_lvl2, groups=groups_train_lvl2)
    
    print(f"[INFO] Best C Level 2: {grid_lvl2.best_params_['lr__C']} | Best F1-Macro (CV): {grid_lvl2.best_score_:.4f}")
    joblib.dump(grid_lvl2.best_estimator_, os.path.join(cfg.MODEL_EXPORT_DIR, "model_level2.pkl"))

def main():
    os.makedirs(cfg.MODEL_EXPORT_DIR, exist_ok=True)
    
    df_orig, df_aug = get_data()
    
    df_orig[cfg.TEXT_COLUMN_INPUT] = df_orig[cfg.TEXT_COLUMN_INPUT].fillna("").astype(str)
    
    df_aug[cfg.TEXT_COLUMN_AUGMENTATION] = df_aug[cfg.TEXT_COLUMN_AUGMENTATION].fillna("").astype(str)
    
    if 'Data_Heavy' in df_orig.columns:
        df_orig['Data_Heavy'] = df_orig['Data_Heavy'].fillna("").astype(str)
        df_aug['Data_Heavy'] = df_aug['Data_Heavy'].fillna("").astype(str)
    # -------------------------------------------------------------
    
    df_train, df_val, df_test = prepare_datasets(df_orig, df_aug)
    
    df_train.to_csv(os.path.join(cfg.MODEL_EXPORT_DIR, "train_split.csv"), index=False)
    df_val.to_csv(os.path.join(cfg.MODEL_EXPORT_DIR, "val_split.csv"), index=False)
    df_test.to_csv(os.path.join(cfg.MODEL_EXPORT_DIR, "test_split.csv"), index=False)
  
    X_train = df_train[cfg.TEXT_COLUMN_INPUT]
    y_train = df_train[cfg.LABEL_COLUMN_INPUT]
    groups_train = df_train[cfg.PARENT_ID_INPUT].values
    
    if cfg.USE_HIERARCHICAL:
        X_val = df_val[cfg.TEXT_COLUMN_INPUT]
        y_val_lvl1 = df_val[cfg.LABEL_COLUMN_INPUT].apply(lambda x: cfg.BINARY_TARGET_LABEL if x == cfg.BINARY_TARGET_LABEL else 'non-neutral')
        train_hierarchical_model(X_train, y_train, groups_train, X_val, y_val_lvl1)
    else:
        train_flat_model(X_train, y_train, groups_train)
        
    metadata = {
        'model_version': cfg.MODEL_VERSION,
        'random_seed': cfg.RANDOM_SEED,
        'hierarchical': cfg.USE_HIERARCHICAL,
        'augmentation': cfg.USE_AUGMENTATION,
        'undersampling': cfg.USE_UNDERSAMPLING,
        'train_size': len(df_train),
        'val_size': len(df_val),
        'test_size': len(df_test)
    }
    with open(os.path.join(cfg.MODEL_EXPORT_DIR, cfg.METADATA_FILE), 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print(f"\n[INFO] Training complete. Artifacts saved to {cfg.MODEL_EXPORT_DIR}")
    
    if os.path.exists('evaluation.py'):
        print("[INFO] Triggering evaluation.py automatically...")
        subprocess.run([sys.executable, 'evaluation.py'])

if __name__ == "__main__":
    main()