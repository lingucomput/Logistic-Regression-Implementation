# Text Classification Framework: Logistic Regression Implementation

## Research Overview
This repository contains the Logistic Regression implementation, which constitutes one of three algorithmic frameworks evaluated in the current research. The overarching study compares traditional machine learning models, specifically Random Forest and Logistic Regression, against a representative Indonesian transformer architecture, IndoBERT. The primary focus of this codebase is the rigorous evaluation of data stability and classification performance when applied to social media discourse within the parameters of the Indonesian Electronic Information and Transactions (ITE) Law.

## Environment Requirements
The framework is optimally configured and validated for Python 3.19. 

To install the required dependencies, execute the following command in your terminal:
```bash
pip install -r requirements.txt
```

## Execution Pipeline

### 1. Dataset Construction
The raw data must be synthesized before training. Execute the following command to download, parse, and aggregate the disparate data sources:
```bash
python build_dataset.py
```
This script utilizes the composite key mapping to generate the full dataset and saves it locally as an Excel file for subsequent processing.

### 2. Model Training and Evaluation
To initiate the experimental pipeline, execute the training script:
```bash
python train.py
```
This process handles data splitting, model optimization, and automatically triggers the evaluation module upon completion. The evaluation metrics, classification reports, and confusion matrix visual artifacts are generated and stored in the local model directory.

### 3. Multi-Seed Batch Execution
To facilitate robust statistical evaluation across different data partitions, the framework supports automated batch execution. 
```bash
bash multirun_seed.sh
```
Executing this script will run the entire pipeline across five predefined random seeds. The script dynamically mutates the `RANDOM_SEED` variable within `configuration.py` prior to each run, ensuring complete isolation and reproducibility for each experimental iteration.

## Experimental Configurations (Boolean Flags)
The experimental pipeline is governed by a series of boolean flags defined in `configuration.py`. These parameters dictate the specific algorithmic approach for each run.

*   **USE_HIERARCHICAL**: If set to True, the pipeline employs a two-stage hierarchical classification scheme, separating instances into Neutral versus Non-Neutral at Level 1, followed by a multiclass evaluation at Level 2. If False, the framework executes a standard flat multiclass classification.
*   **USE_UNDERSAMPLING**: If set to True, a stratified random undersampling strategy is applied to mitigate class imbalance within the training set. If False, the original empirical class distribution remains unaltered.
*   **USE_PREPROCESSING**: If set to True, the pipeline enforces a comprehensive preprocessing mechanism, including normalization and stemming, utilizing cached files to optimize computational overhead. If False, the pipeline defaults to mandatory platform noise removal without altering the morphological structure of the raw text.
*   **RANDOM_SEED**: Controls the deterministic initialization of the model weights and data partitions.

## License
This work is licensed under a Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License.