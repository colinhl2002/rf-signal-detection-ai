#!/usr/bin/env python3
"""! @brief Implementation of the Energy Method for DSSS detection."""

##
# @mainpage PIE MSXS03 - AI for Radio Frequency Signal Detection
#
# @section description_main Description
# This project focuses on the detection of Direct Sequence Spread Spectrum (DSSS) signals using various algorithms. The main goal is to implement and evaluate different detection methods (Benchmark and AI-based) and compare their performance under varying conditions of Signal-to-Noise Ratio (SNR), Spreading Factor (Gp), and Pseudo-Noise (PN) code generation methods.
#
# Copyright (c) 2026 PIE MSXS03 Team.  All rights reserved.

##
# @file func_energymethod.py
#
# @brief Core functional blocks for the Energy Detection (Radiometer) algorithm.
#
# @section description_func_energy Description
# This module provides the core functions required to implement the Energy Detection 
# benchmark method. It is designed to be imported by the execution notebooks 
# (e.g., `training_EnergyMethod.ipynb` and `detect_EnergyMethod.ipynb`).
# 
# Key functionalities include:
# - Loading datasets from HDF5 files.
# - Computing the energy statistic (average power) of complex IQ signals.
# - Calibrating a detection threshold based on a Constant False Alarm Rate (CFAR) using noise samples.
# - Classifying signals as "Noise" (0) or "Signal" (1) based on the threshold.
# - Saving and loading the computed threshold as a JSON file (acting as the "model").
# - Saving the final classification results to a CSV file for metric evaluation.
#
# @section libraries_func_energy Libraries/Modules
# - numpy
#   - Used for array manipulations, magnitude calculation, and statistical percentiles.
# - pandas
#   - Used for organizing predictions and metadata into a DataFrame to save as CSV.
# - h5py
#   - Used to read the underlying dataset files.
# - json
#   - Used to serialize and deserialize the calibrated threshold value.
# - os
#   - Used for directory and file path operations.
#
# @section author_func_energy Author(s)
# - Created by PIE MSXS03 Team on 2024-06-06.



# Imports
from unittest import signals

import numpy as np
import pandas as pd
import h5py
import os
import json

# Functions

def load_dataset(file_path):
    """! Loads datasets from HDF5 files.
    
    @param file_path  The path to the file.
    @return  Tuple of (X, y, snr, gp, pn) or None values if file missing.
    """
    if not os.path.exists(file_path):
        print(f"Warning: {file_path} not found. Skipping.")
        return None, None, None, None, None
    with h5py.File(file_path, "r") as f:
        X = f['X'][:].astype(np.float32)
        y = f['y'][:].astype(np.int8)
        snr = f['SNR'][:].astype(np.float32)
        gp = f['Gp'][:].astype(np.int16)
        pn_raw = f['PN_method'][:]
        pn = [m.decode() if isinstance(m, bytes) else m for m in pn_raw]
        return X, y, snr, gp, pn

def compute_energy(signals):
    """! Computes the energy of the received complex IQ signals.

    Reconstructs the complex signal from I/Q components and calculates the 
    mean squared magnitude (Average Power).

    Formula used:
    \f[ T(x) = \frac{1}{N} \sum_{i=0}^{N-1} |x[i]|^2 \f]

    @param signals  Input numpy array of shape (N_samples, 2, Signal_Length).
                    Index 0 is In-Phase (I), Index 1 is Quadrature (Q).

    @return  Numpy array of calculated energy values with shape (N_samples,).
    """
    
    I = signals[:, 0, :]
    Q = signals[:, 1, :]
    return np.mean(I*I + Q*Q, axis=1)



def calculate_threshold(noise_energies, target_pfa):  
    """! Calculates the energy threshold for detection based on noise statistics.

    Uses the distribution of energy values from noise-only samples to set a 
    threshold that achieves the desired Probability of False Alarm (PFA).

    @param noise_energies  Numpy array of energy values from noise samples.
    @param target_pfa      Desired probability of false alarm (e.g., 0.05 for 5%).

    @return  Calculated energy threshold value.
    """
    
    # The threshold is set at the (1 - PFA) percentile of the noise energy distribution
    threshold = np.percentile(noise_energies, (1 - target_pfa) * 100)
    return threshold     

def predict_labels(energies, threshold):
    """! Predicts labels based on energy values and a given threshold.

    Classifies samples as "Signal" (1) if their energy exceeds the threshold, 
    otherwise classifies them as "Noise" (0).

    @param energies  Numpy array of energy values for each sample.
    @param threshold Energy threshold for classification.

    @return  Numpy array of predicted labels (0 or 1).
    """
    
    return (energies > threshold).astype(int)

def save_results_to_csv(snr, gp, pn_method, y_true, y_pred, output_path):
    """! Saves the detection results to a CSV file.

    Organizes the results into a DataFrame and saves it to the specified path.

    @param snr           Numpy array of SNR values for each sample.
    @param gp            Numpy array of Spreading Factor (Gp) values for each sample.
    @param pn_method     List or array of PN code generation methods for each sample.
    @param y_true        Numpy array of true labels (0 or 1).
    @param y_pred        Numpy array of predicted labels (0 or 1).
    @param output_path   Path where the CSV file will be saved.
    """
    
    df_results = pd.DataFrame({
        'SNR': snr,
        'Gp': gp,
        'PN_method': pn_method,
        'label_reel': y_true,
        'label_predit': y_pred
    })
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_results.to_csv(output_path, index=False)
    print(f"Results saved to: {output_path}")

def save_threshold(threshold, output_path):
    """! Saves the calculated threshold to a JSON file (acts as our model).
    
    @param threshold    The calculated threshold float value.
    @param output_path  Path to save the JSON file (e.g., '0_models/energy_model.json').
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump({'threshold': float(threshold)}, f)
    print(f"Threshold model saved to: {output_path}")

def load_threshold(input_path):
    """! Loads the threshold from a JSON file.
    
    @param input_path  Path to the saved JSON file.
    @return Float value of the threshold.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Model file not found: {input_path}")
        
    with open(input_path, 'r') as f:
        data = json.load(f)
    return float(data['threshold'])