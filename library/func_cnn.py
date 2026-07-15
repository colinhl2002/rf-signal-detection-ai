"""! @Brief Implementation of a Convolutional Neural Network (CNN) for DSSS signal detection."""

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
# - This implementation leverages Deep Learning with Convolutional Neural Networks (CNN) for automated feature extraction.
#
# Copyright (c) 2026 PIE MSXS03 Team.  All rights reserved.

##
# @file detect_CNN.py
#
# @brief Convolutional Neural Network (CNN) algorithm for DSSS signal detection.
#
# @section description_detect_cnn Description
# This script implements a Deep Learning approach using a 1D Convolutional Neural Network (CNN).
# It performs the following steps:
# - Data Loading: Reads HDF5 files and filters signals based on a minimum SNR threshold.
# - Pre-processing: Reshapes I/Q data from (N, 2, L) to (N, L, 2) to fit the Keras Conv1D input requirements.
# - Training: Utilizes a Sequential model with Conv1D layers, MaxPooling, and Dropout for binary classification.
# - Optimization: Uses the Adam optimizer and Binary Cross-Entropy loss function.
# - Inference: Loads the saved .keras model and generates predictions on test signals.
# - Reporting: Exports results to a CSV file including metadata (SNR, Gp, PN method).
#
# @section libraries_detect_cnn Libraries/Modules
# - numpy
#   - Used for array manipulation and tensor transposition.
# - tensorflow / keras
#   - Core framework for building, training, and running the CNN model.
# - h5py
#   - Used to interface with the HDF5 dataset files.
# - pandas
#   - Used for managing prediction results and exporting to CSV.
#
# @section notes_detect_cnn Notes
# - The model automatically detects and utilizes GPU acceleration (CUDA) if available.
# - A batch size of 64 is used to balance training speed and VRAM usage.
#
# @section author_detect_cnn Author(s)
# - Created by PIE MSXS03 Team on 2026 (more specifically Alexandre Guedj with the assistance of generative AI).
#
# Copyright (c) 2026 PIE MSXS03 Team.  All rights reserved.

import numpy as np
import h5py
import tensorflow as tf
from tensorflow.keras import layers, models
import pandas as pd
from tensorflow.keras.models import load_model

def load_data_optimized(file_path, snr_min=-20):
    """! Loads data from an HDF5 file, filtering by SNR and labels, and returns the data in a format suitable for CNNs.
    @param file_path: Path to the HDF5 file containing the dataset.
    @param snr_min: Minimum SNR threshold for filtering the data. Signals with SNR below this threshold will be excluded unless they are labeled as 0 (no signal).
    @return: Tuple containing the filtered data (X), labels (y), and metadata (snr_meta, gp_meta, pn_meta).
    """
    
    print("Loading data into RAM... ⏳")
    with h5py.File(file_path, "r") as f:
        all_snr = f['SNR'][:]
        labels = f['y'][:]
        
        # Filtering by indices
        indices = np.where((all_snr >= snr_min) | (labels == 0))[0]
        
        # Loading signals and labels
        X = f['X'][indices].astype('float32') 
        y = labels[indices].astype('float32')
        
        # Extracting metadata for the final CSV
        snr_meta = f['SNR'][indices]
        gp_meta = f['Gp'][indices]
        # Decoding strings if necessary
        pn_meta = [m.decode() if isinstance(m, bytes) else m for m in f['PN_method'][indices]]
        
    # Reshape for CNN: (N, 2, L) -> (N, L, 2)
    X = np.transpose(X, (0, 2, 1))
    
    print(f"Done! {len(indices)} signals loaded. Shape of X: {X.shape}")
    return X, y, snr_meta, gp_meta, pn_meta


def train_cnn(X,y,model_size = "heavy"):
    """! Trains a CNN model on the provided data and saves the trained model to Google Drive.
    @param X: Input data for training, expected to be in the shape (N, L, 2) where N is the number of samples, L is the length of the signal, and 2 corresponds to the I/Q components.
    @param y: Labels corresponding to the input data, expected to be binary (0 or 1) for a binary classification task.
    @return: None. The function trains the CNN model and saves it to Google Drive at the specified path."""

    # TensorFlow automatically detects the GPU if it is available in Colab
    device_name = tf.test.gpu_device_name()
    print(f"Device used: {device_name if device_name else 'CPU'}")

    n_samples = X.shape[1] # Signal length (L)

    # CNN model architecture
    if model_size != "heavy":
        model = models.Sequential([
            layers.Input(shape=(n_samples, 2)),
            layers.Conv1D(64, kernel_size=7, activation='relu', padding='same'),
            layers.MaxPooling1D(2),
            layers.Conv1D(128, kernel_size=5, activation='relu', padding='same'),
            layers.MaxPooling1D(2),
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(1, activation='sigmoid')
        ])

    else:
        model = models.Sequential([
            layers.Input(shape=(n_samples, 2)),
            layers.Conv1D(32, kernel_size=7, activation='relu', padding='same'),
            layers.Conv1D(32, kernel_size=3, activation='relu', padding='same'),
            layers.Dropout(0.33),
            layers.MaxPooling1D(3),
            layers.Conv1D(64, kernel_size=3, activation='relu', padding='same'),
            layers.Dropout(0.33),
            layers.MaxPooling1D(3),
            layers.Conv1D(64, kernel_size=3, activation='relu', padding='same'),
            layers.Dropout(0.33),
            layers.MaxPooling1D(3),
            layers.Conv1D(128, kernel_size=3, activation='relu', padding='same'),
            layers.Dropout(0.33),
            layers.MaxPooling1D(3),
            layers.Conv1D(128, kernel_size=3, activation='relu', padding='same'),
            layers.Dropout(0.33),
            layers.MaxPooling1D(3),
            layers.GlobalAveragePooling1D(),
            layers.Dense(1, activation='sigmoid')  
        ])

    # Model compilation
    model.compile(optimizer='adam', 
                loss='binary_crossentropy', 
                metrics=['accuracy'])

    print("Starting training...")
    # Using a reasonable batch_size to avoid saturating GPU VRAM
    model.fit(X, y, epochs=15, batch_size=64, validation_split=0.1, verbose=1)

    # Save
    model.save("/content/drive/MyDrive/PIE/CNN.keras")
    print("Model saved.")


def predict_cnn(model_path, file_path, save_path = "/content/drive/MyDrive/PIE/results_CNN.csv"):
    """! Loads a trained CNN model, makes predictions on the test data, and saves the results to a CSV file.
    @param model_path: Path to the saved CNN model (e.g., '/content/drive/MyDrive/PIE/CNN.keras').
    @param file_path: Path to the HDF5 file containing the test dataset.
    @param save_path: Path where the results CSV file will be saved (default is '/content/drive/MyDrive/PIE/results_CNN.csv').
    @return: None. The function saves the results to a CSV file and prints the first few rows of the results DataFrame."""

    # GPU detection test to accelerate predictions 
    device_name = tf.test.gpu_device_name()
    print(f"Device used: {device_name if device_name else 'CPU'}")

    # Loading the model (TensorFlow handles GPU automatically)
    model = load_model(model_path)

    # Loading test data (same function as for training)
    X, y, snr_vals, gp_vals, pn_vals = load_data_optimized(file_path)

    # Predictions
    print("Predictions in progress...")
    y_pred_cnn = model.predict(X, batch_size=64) # Using a batch_size for CUDA
    y_pred_final = (y_pred_cnn.flatten() > 0.5).astype(int)

    # Creating the DataFrame for the results
    df_results = pd.DataFrame({
        'SNR': snr_vals,
        'Gp': gp_vals,
        'PN_method': pn_vals,
        'true_label': y.astype(int),            
        'predicted_label': y_pred_final  
    })

    # Saving results to a CSV
    df_results.to_csv(save_path, index=False)

    print(f"Results saved in '{save_path}'")
    print(df_results.head())