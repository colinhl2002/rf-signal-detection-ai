#!/usr/bin/env python3
##
# @file func_randomforest.py
# @brief Feature engineering library for Radio Frequency Signal Detection.
#
# @section description_features Description
# This module provides functions to extract high-level physical characteristics 
# from raw In-phase (I) and Quadrature (Q) samples. These features help 
# non-deep learning models (RandomForest) to better 
# distinguish between DSSS signals and background noise.
#
# @section project_info Project Info
# Part of the PIE MSXS03 Project (2025-2026).
#

import numpy as np

def add_signal_features(df):
    """Calculates and adds energy and phase features to the DataFrame."""
    # Identify I and Q component columns
    cols_i = [c for c in df.columns if c.startswith('I_')]
    cols_q = [c for c in df.columns if c.startswith('Q_')]
    
    # Reconstruct the complex signal
    # .values is used for faster computation with NumPy
    signal_complex = df[cols_i].values + 1j * df[cols_q].values
    
    # Calculate new feature columns
    # Energy is the mean of the squared magnitude (|I + jQ|^2)
    df['mean_energy'] = np.mean(np.abs(signal_complex)**2, axis=1)
    df['mean_phase'] = np.mean(np.angle(signal_complex), axis=1)
    
    return df