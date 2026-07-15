##
# @brief Converts an HDF5 dataset into a structured Pandas DataFrame.
#
# @section description_h5_to_df Description
# This function reads a specific HDF5 file structure used in the RF detection project 
# and transforms it into a flat DataFrame format suitable for Machine Learning:
# - Extracts metadata (labels, SNR, Gp, PN methods).
# - Flattens 3D signal arrays (N samples, 2 channels, L length) into 2D rows.
# - Decodes byte-encoded strings from the H5 format.
#
# @param file_path (str) Path to the .h5 file to be processed.
#
# @return pd.DataFrame A concatenated DataFrame containing metadata followed by I/Q signal columns.
#
# @note Column naming follows the convention: I_0...I_L-1, then Q_0...Q_L-1.

import h5py
import pandas as pd
import numpy as np

def h5_to_df(file_path):
    with h5py.File(file_path, "r") as f:
        # Metadata extraction
        data = {
            'label': f['y'][:],
            'SNR': f['SNR'][:],
            'Gp': f['Gp'][:],
            'PN_method': [m.decode() if isinstance(m, bytes) else m for m in f['PN_method'][:]]
        }
        
        # Loading X signals (N, 2, L)
        X = f['X'][:]
        N, C, L = X.shape # C=2 (I and Q), L=signal length
        
        # Create column names: I_0...I_L-1 then Q_0...Q_L-1
        cols_I = [f"I_{i}" for i in range(L)]
        cols_Q = [f"Q_{i}" for i in range(L)]
        all_cols = cols_I + cols_Q
        
        # Flattening
        # Using .reshape(N, -1) which, by default, takes row 0 (I) followed by row 1 (Q)
        X_flattened = X.reshape(N, -1)
        
        # DataFrame assembly
        df_meta = pd.DataFrame(data)
        df_signals = pd.DataFrame(X_flattened, columns=all_cols)
        
        df_final = pd.concat([df_meta, df_signals], axis=1)
        
    return df_final