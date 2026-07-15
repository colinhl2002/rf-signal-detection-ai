"""! @Brief Implementation of the XGBoost algorithm for DSSS signal detection."""

##
# @mainpage PIE MSXS03 - AI for Radio Frequency Signal Detection
#
# @section description_main Description
# This project focuses on the detection of Direct Sequence Spread Spectrum (DSSS) signals using various algorithms. 
# The main goal is to implement and evaluate different detection methods (Benchmark and AI-based) and compare 
# their performance under varying conditions of Signal-to-Noise Ratio (SNR), Spreading Factor (Gp), 
# and Pseudo-Noise (PN) code generation methods.
#
# @section notes_main Notes
# - This specific implementation utilizes Gradient Boosting Trees for binary classification.
#
# Copyright (c) 2026 PIE MSXS03 Team.  All rights reserved.

##
# @file detect_XGBoost.py
#
# @brief Gradient Boosting (XGBoost) algorithm for DSSS signal detection.
#
# @section description_detect_xgboost Description
# This script implements an AI-based detection method using the XGBoost classifier.
# It performs the following steps:
# - Loads raw I/Q signal data from HDF5 files and converts it to a structured DataFrame.
# - Feature Engineering: Extracts statistical features (mean and standard deviation of magnitude).
# - Training: Trains an XGBClassifier with regularization parameters to prevent overfitting.
# - Inference: Loads the trained model to perform predictions on unseen test data.
# - Evaluation: Saves classification results (SNR, Gp, PN method, and predictions) to a CSV file.
#
# @section libraries_detect_xgboost Libraries/Modules
# - numpy
#   - Used for mathematical operations and feature extraction (magnitude/phase).
# - xgboost
#   - The core library providing the Gradient Boosting framework.
# - pandas
#   - Used for data manipulation, feature management, and CSV export.
# - os & sys
#   - Used for path management and importing local project libraries.
# - library.fonctions_utiles (local)
#   - Custom module used for HDF5 to DataFrame conversion (h5_to_df).
#
# @section notes_detect_xgboost Notes
# - XGBoost is effective here as it captures non-linear relationships in the extracted statistical features.
# - The model uses a fixed random state (42) to ensure reproducibility of the training results.
#
# @section author_detect_xgboost Author(s)
# - Created by PIE MSXS03 Team on 2026 (more specifically Alexandre Guedj with the assistance of generative AI).
#
# Copyright (c) 2026 PIE MSXS03 Team.  All rights reserved.

import numpy as np
import xgboost as xgb
import os
import sys
parent_dir = os.path.abspath(os.path.join(os.getcwd(), ".."))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)
from library.func_usefull import h5_to_df
import pandas as pd

def add_features(df):
    """! Add features based on I/Q data (magnitude and phase) to the DataFrame.
    @param df: DataFrame containing the training or test data
    @return df: DataFrame enriched with new features.
    """

    iq_cols = [col for col in df.columns if col.startswith('I_') or col.startswith('Q_')]
    n_samples = len(iq_cols) // 2
    
    mags = np.sqrt(np.square(df[[f'I_{i}' for i in range(n_samples)]].values) + 
                np.square(df[[f'Q_{i}' for i in range(n_samples)]].values))
    
    df['mean_mag'] = np.mean(mags, axis=1)
    df['std_mag'] = np.std(mags, axis=1)
    
    return df


def train_xgboost(dataset_path="../0_datasets/dsss_dataset_train.h5", model_path = "../0_models/XGBoost.keras"):
    """! Trains an XGBoost model on the training data and saves the model.
    @param dataset_path: Path to the training HDF5 file
    @param model_path: Path where the trained model will be saved
    @return: None. The model is saved to disk.
    """

    # 1. Data preparation
    df = h5_to_df(dataset_path)
    df = add_features(df)

    X = df.drop(columns=['label'])
    y = df['label']

    # 2. XGBoost with regularization (to avoid oscillations)
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=3,           # Short trees = less overfitting
        learning_rate=0.05,
        subsample=0.7,         # Trained on random subsets
        colsample_bytree=0.7,
        random_state=42
    )

    print(f"Training on {X.shape[0]} samples...")
    model.fit(X, y)

    # 3. Model saving
    model.save_model(model_path)
    print(f"Model saved in: {model_path}")


def predict_xgboost(test_dataset_path="../0_datasets/dsss_dataset_test.h5", model_path = "../0_models/XGBoost.keras", save_path = "../3_results/results_XGBoost.csv") :
    """! Loads a pre-trained XGBoost model, performs predictions on test data, and saves the results.
    @param test_dataset_path: Path to the test HDF5 file
    @param model_path: Path to the pre-trained XGBoost model
    @param save_path: Path where the prediction results will be saved
    @return: None. Results are saved in a CSV file.
    """

    # 1. Data preparation
    df_test = h5_to_df(test_dataset_path)
    df_test = add_features(df_test)

    X_test = df_test.drop(columns=['label'])
    y_test = df_test['label']
    snr_test= df_test['SNR']

    # 2. Model loading
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    print(f"Model loaded from: {model_path}")

    # 3. Predictions
    y_pred_xgb = model.predict(X_test)
    
    # 4. Save predictions
    df_results = pd.DataFrame({
        'SNR': snr_test,
        'Gp': df_test['Gp'],
        'PN_method': df_test['PN_method'],
        'true_label': y_test,
        'predicted_label': y_pred_xgb
    })
    df_results.to_csv(save_path, index=False)
    print(f"Results saved in: {save_path}")
  

