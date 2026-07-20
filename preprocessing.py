import os
import re
import contextlib
import pandas as pd
import numpy as np
import joblib
from joblib import Parallel, delayed
from tqdm.auto import tqdm
import nltk
from nltk.corpus import stopwords
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

import configuration as cfg

try:
    stop_words_set = set(stopwords.words('indonesian'))
except LookupError:
    nltk.download('stopwords', quiet=True)
    stop_words_set = set(stopwords.words('indonesian'))

stemmer = StemmerFactory().create_stemmer()

def load_kamus_alay(source_url):
    encodings = ['utf-8', 'latin-1', 'cp1252']
    for enc in encodings:
        try:
            df = pd.read_csv(source_url, header=None, encoding=enc)
            return dict(zip(df[0].astype(str), df[1].astype(str)))
        except Exception:
            continue
    return {}

kamus_alay_dict = load_kamus_alay(cfg.GITHUB_SOURCE_IBROHIM_KAMUSALAY)

@contextlib.contextmanager
def tqdm_joblib(tqdm_object):
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()

def read_file_fallback(filepath, sheet_name=0):
    encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
    if filepath.endswith('.xlsx') or filepath.endswith('.xls'):
        try:
            return pd.read_excel(filepath, sheet_name=sheet_name)
        except Exception:
            pass 

    for enc in encodings:
        try:
            return pd.read_csv(filepath, encoding=enc, sep=None, engine='python')
        except UnicodeDecodeError:
            continue
        except Exception:
            continue
            
    raise ValueError(f"CRITICAL ERROR: Failed to decode {filepath} using all fallback encodings.")

def remove_platform_noise(text):
    if not isinstance(text, str):
        text = str(text) if pd.notna(text) else ""
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'(?i)\buser\b', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def mandatory_cleaning(text):
    return text.lower() if text else ""

def heavy_preprocessing(text):
    if not text:
        return text
    words = text.split()
    if cfg.USE_NORMALIZATION:
        words = [kamus_alay_dict.get(w, w) for w in words]
    if cfg.USE_STOPWORDS:
        words = [w for w in words if w not in stop_words_set]
    text = ' '.join(words)
    if cfg.USE_STEMMING:
        text = stemmer.stem(text)
    return text

def apply_heavy_preprocessing_parallel(df, column_name):
    with tqdm_joblib(tqdm(desc=f"Preprocessing {column_name}", total=len(df))):
        processed_texts = Parallel(n_jobs=-1)(
            delayed(heavy_preprocessing)(text) for text in df[column_name]
        )
    df[column_name] = processed_texts
    return df

def get_data():
    if os.path.exists(cfg.PREPROCESSED_DATA_FILE) and os.path.exists(cfg.PREPROCESSED_AUGMENTATION_FILE):
        df_original = read_file_fallback(cfg.PREPROCESSED_DATA_FILE)
        df_aug = read_file_fallback(cfg.PREPROCESSED_AUGMENTATION_FILE)
        
        df_original.columns = df_original.columns.astype(str).str.strip()
        df_aug.columns = df_aug.columns.astype(str).str.strip()
        
        if 'Data_Heavy' not in df_original.columns:
            os.remove(cfg.PREPROCESSED_DATA_FILE)
            os.remove(cfg.PREPROCESSED_AUGMENTATION_FILE)
            return get_data()
            
        return df_original, df_aug

    df_original = read_file_fallback(cfg.INPUT_DATA_FILE, sheet_name=cfg.INPUT_DATA_SHEET)
    df_aug = read_file_fallback(cfg.MASTER_AUGMENTATION_FILE, sheet_name=cfg.MASTER_AUGMENTATION_SHEET)

    df_original.columns = df_original.columns.astype(str).str.strip()
    df_aug.columns = df_aug.columns.astype(str).str.strip()

    df_original[cfg.TEXT_COLUMN_INPUT] = df_original[cfg.TEXT_COLUMN_INPUT].apply(remove_platform_noise)
    df_aug[cfg.TEXT_COLUMN_AUGMENTATION] = df_aug[cfg.TEXT_COLUMN_AUGMENTATION].apply(remove_platform_noise)

    df_original[cfg.TEXT_COLUMN_INPUT] = df_original[cfg.TEXT_COLUMN_INPUT].apply(mandatory_cleaning)
    df_aug[cfg.TEXT_COLUMN_AUGMENTATION] = df_aug[cfg.TEXT_COLUMN_AUGMENTATION].apply(mandatory_cleaning)

    df_original = df_original.drop_duplicates(subset=[cfg.TEXT_COLUMN_INPUT]).reset_index(drop=True)

    df_original['Data_Heavy'] = df_original[cfg.TEXT_COLUMN_INPUT]
    df_aug['Data_Heavy'] = df_aug[cfg.TEXT_COLUMN_AUGMENTATION]
    
    df_original = apply_heavy_preprocessing_parallel(df_original, 'Data_Heavy')
    df_aug = apply_heavy_preprocessing_parallel(df_aug, 'Data_Heavy')

    df_original = df_original[df_original['Data_Heavy'].str.strip() != ""].reset_index(drop=True)
    df_aug = df_aug[df_aug['Data_Heavy'].str.strip() != ""].reset_index(drop=True)

    df_original.to_excel(cfg.PREPROCESSED_DATA_FILE, index=False)
    df_aug.to_excel(cfg.PREPROCESSED_AUGMENTATION_FILE, index=False)

    return df_original, df_aug

if __name__ == "__main__":
    df_orig, df_augmented = get_data()