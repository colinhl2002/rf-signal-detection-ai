#!/usr/bin/env python3
"""! @brief Implementation of the Cyclostationarity Method for DSSS detection."""

##
# @mainpage PIE MSXS03 - AI for Radio Frequency Signal Detection
#
# @section description_main Description
# This project focuses on the detection of Direct Sequence Spread Spectrum (DSSS) signals
# using various algorithms. The main goal is to implement and evaluate different detection
# methods (Benchmark and AI-based) and compare their performance under varying conditions
# of Signal-to-Noise Ratio (SNR), Spreading Factor (Gp), and Pseudo-Noise (PN) code
# generation methods.
#
# @section notes_main Notes
# - Add special project notes here that you want to communicate to the user.
#
# Copyright (c) 2026 PIE MSXS03 Team. All rights reserved.

# @section description_func_cyclo Description
# This module provides the core functions required to implement the Cyclostationarity
# Detection benchmark method. It is designed to be imported by the execution notebooks
# (e.g., `training_cyclo.ipynb` and `detecteur_cyclo_aveugle_gp.ipynb`).
#
# @section description_detect_cyclo Description
# This script implements the "CYCLO Detection" benchmark method for the project.
# It performs the following steps:
# - Loads training and testing datasets from HDF5 files.
# - Combines them into a single dataset for evaluation.
# - Computes the cyclostationarity for various Gp values between 1 and 10 for every signal sample.
# - Computes the peak of the cyclostationarity divided by the mean.
# - Classifies signals as "Noise" (0) or "Signal" (1).
# - Establishes a threshold such that 95% of noise samples fall below it (PFA = 0.05).
#
# @section libraries_detect_cyclo Libraries/Modules
# - numpy standard library
#   - Used for array manipulations and cyclostationarity computation.
#
# @section notes_detect_cyclo Notes
# - The cyclostationarity calculation is sensitive to the normalization used during
#   dataset generation.
# - High PAPR signals might result in lower average energy after peak-normalization.
#
# @section todo_detect_cyclo TODO
# - Add support for kurtosis-based detection to handle high SNR normalization artifacts.
#
# @section author_detect_cyclo Author(s)
# - Created by Robin on 2024-06-06.
#
# Copyright (c) 2026 PIE MSXS03 Team. All rights reserved.

# Imports
import numpy as np
import h5py
import os
import json
import pandas as pd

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

def compute_cyclo(row, fs=10e6, max_delay_scan=10):
    """
    Compute the cyclostationarity ratio of a signal over multiple cyclic frequencies
    proportional to the sampling frequency.

    The function applies a delay-and-multiply operation for each delay value from 1
    to max_delay_scan, accumulates the FFT spectra, then returns the ratio of the
    peak value to the mean value over positive frequencies. A high ratio indicates
    a likely DSSS signal.

    @param row              A DataFrame row containing the signal's I and Q samples.
    @param fs               Sampling frequency in Hz (default: 10e6).
    @param max_delay_scan   Maximum delay (in samples) to scan (default: 10).
                            Increasing this value improves detection for larger Gp values.

    @return                 A float representing the peak-to-mean ratio of the
                            integrated cyclic spectrum.
    """

    # 1. Extract the complex signal from I and Q components
    I = row.filter(like='I_').values.astype(float)
    Q = row.filter(like='Q_').values.astype(float)
    signal = I + 1j * Q
    N = len(signal)

    # Accumulator for the power spectra across all delays
    integrated_spectrum = np.zeros(N)

    # 2. Delay scan loop (tau = 1, 2, ..., max_delay_scan)
    # max_delay_scan=10 covers a wide range of Gp values.
    # For very small Gp values, a larger range may be needed.
    for delay in range(1, max_delay_scan + 1):

        # Delay-and-multiply: correlate the signal with its conjugate delayed version
        dm_signal = signal * np.roll(np.conj(signal), delay)
        dm_signal -= np.mean(dm_signal)  # Remove DC component

        # Compute the FFT magnitude and accumulate
        spectrum = np.abs(np.fft.fft(dm_signal))
        integrated_spectrum += spectrum

    # Normalize by signal length
    integrated_spectrum /= N
    alphas = np.fft.fftfreq(N, d=1/fs)

    # 3. Peak detection (blind: target frequency is unknown)
    # Ignore DC (0 Hz) and negative frequencies
    mask = (alphas > 1000) & (alphas < fs / 2)

    peak_val = np.max(integrated_spectrum[mask])
    mean_val = np.mean(integrated_spectrum[mask])

    return peak_val / mean_val


def calculate_threshold(df_noise,PFA):
    """
    Compute the detection threshold from the noise samples in the dataset.

    The function filters the noise signals (label == 0), computes the blind ratio
    for each one, then returns the 95th percentile of those ratios as the detection
    threshold. This ensures a false alarm probability (PFA) of approximately 5%.

    @param df_noise The full dataset as a DataFrame, containing noise samples with a 
                    'label' column (0 = noise).
    @PFA 
    @return         A float representing the threshold below which 95% of noise
                    ratios fall (PFA = 0.05).
    """



    # Compute the blind ratio for every noise sample
    all_noise_ratios = []
    for _, row in df_noise.iterrows():
        ratio = compute_cyclo(row)
        all_noise_ratios.append(ratio)

    # 95th percentile: 95% of noise samples fall below this threshold (PFA = 0.05)
    threshold = np.percentile(all_noise_ratios, (1-PFA)*100)
    return threshold

def calculate_threshold_from_array(noise_array, PFA):
    """
    Wrapper that converts a numpy array of shape (N, 2, N_samples) 
    to a DataFrame and computes the detection threshold.
    
    @param noise_array  Numpy array of shape (N, 2, N_samples) with I on axis 0 and Q on axis 1.
    @param PFA          False alarm probability (e.g., 0.05).
    @return             Detection threshold float.
    """
    import pandas as pd
    n_samples = noise_array.shape[2]
    I_cols = {f'I_{i}': noise_array[:, 0, i] for i in range(n_samples)}
    Q_cols = {f'Q_{i}': noise_array[:, 1, i] for i in range(n_samples)}
    df_noise = pd.DataFrame({**I_cols, **Q_cols})
    df_noise['label'] = 0
    return calculate_threshold(df_noise, PFA)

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

def predict_labels(cyclo, threshold):
    """! Predicts labels based on energy values and a given threshold.

    Classifies samples as "Signal" (1) if their energy exceeds the threshold, 
    otherwise classifies them as "Noise" (0).

    @param energies  Numpy array of energy values for each sample.
    @param threshold Energy threshold for classification.

    @return  Numpy array of predicted labels (0 or 1).
    """

    return (cyclo > threshold).astype(int)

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