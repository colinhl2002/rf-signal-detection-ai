"""! @Brief Implementation of a Transformer-based model coupled with a CNN feature extractor for DSSS signal detection. """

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
# - This implementation utilizes a Transformer Encoder architecture to capture long-range temporal dependencies in RF signals.
#
# Copyright (c) 2026 PIE MSXS03 Team.  All rights reserved.

##
# @file detect_Transformer.py
#
# @brief Transformer-based Deep Learning algorithm for DSSS signal detection.
#
# @section description_detect_transformer Description
# This script implements a sequence-to-sequence inspired architecture using PyTorch.
# It performs the following steps:
# - Custom Dataset (DSSSDataSet): Handles on-the-fly standardization and SNR-based filtering of HDF5 data.
# - Feature Extraction: Uses a 1D Convolutional layer to reduce the initial sequence length and extract local patterns.
# - Positional Encoding: Adds learnable embeddings to maintain temporal order within the attention layers.
# - Attention Mechanism: Uses a Multi-Head Attention (Transformer Encoder) to weight different parts of the signal.
# - Training Loop: Includes a validation phase per epoch and saves the best model based on validation loss.
# - Inference: Runs prediction batches on GPU/CPU and calculates global accuracy.
#
# @section libraries_detect_transformer Libraries/Modules
# - torch / torch.nn
#   - Core framework for the Transformer layers and tensor computations.
# - h5py
#   - Used for efficient loading of signal datasets.
# - tqdm
#   - Provides visual progress bars for training and inference epochs.
# - pandas
#   - Used for formatting final predictions and metadata into a structured CSV.
#
# @section notes_detect_transformer Notes
# - The model uses 'BCEWithLogitsLoss', meaning the final layer does not include a Sigmoid (handled internally for stability).
# - A Max Pooling operation is applied over the sequence dimension before the final classification head.
#
# @section author_detect_transformer Author(s)
# - Created by PIE MSXS03 Team on 2026 (more specifically Alexandre Guedj with the assistance of generative AI).
#
# Copyright (c) 2026 PIE MSXS03 Team.  All rights reserved.

import torch
import torch.nn as nn
import h5py
from torch.utils.data import Dataset, DataLoader
from tqdm.notebook import tqdm 
from torch.utils.data import random_split
import pandas as pd


class DSSSDataSet(Dataset):
    """! This class is responsible for loading the dataset from an HDF5 file, filtering it based on SNR, and providing access to the signals and their corresponding labels. It also standardizes the signals on-the-fly when accessed.
    @param file_path: The path to the HDF5 file containing the dataset.
    @param snr_min: The minimum SNR threshold for filtering the dataset. Signals with SNR below this threshold will be excluded, except for noise samples (label 0) which are
    always included.
    """

    def __init__(self, file_path, snr_min=-20):
        self.file_path = file_path
        print("Loading data into RAM...")
        with h5py.File(self.file_path, 'r') as f:
            all_snr = f['SNR'][:]
            labels = f['y'][:]
            # Keep if (SNR >= snr_min) OR if it is noise (Label 0)
            self.indices = [i for i, (s, l) in enumerate(zip(all_snr, labels)) if s >= snr_min or l == 0]
            self.signals = f['X'][self.indices] # Load only filtered data
            self.labels = f['y'][self.indices]
            self.snr = f['SNR'][self.indices]
            self.gp = f['Gp'][self.indices] if 'Gp' in f else np.zeros(len(self.indices))
            self.pn =f['PN_method'][self.indices] if 'PN_method' in f else np.zeros(len(self.indices))

        print(f"Done! {len(self.indices)} signals loaded.")
        
    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        signal = self.signals[idx]
        label = self.labels[idx]
        
        # Standardization (remains identical)
        signal = (signal - signal.mean()) / (signal.std() + 1e-8)
        
        return torch.from_numpy(signal).float(), torch.tensor(label).float()


class SignalTransformer(nn.Module):
    """! This class defines a Transformer-based neural network architecture for processing 1D signals. It consists of a convolutional layer for feature extraction, followed by a Transformer encoder for capturing temporal dependencies, and finally a classifier for binary classification.
    @param d_model: The dimensionality of the model (number of features after convolution).
    @param nhead: The number of attention heads in the Transformer encoder.
    @param num_layers: The number of layers in the Transformer encoder.
    @param seq_len: The maximum sequence length expected by the model, used for positional embedding.
    """

    def __init__(self, d_model=128, nhead=8, num_layers=4, seq_len=2000):
        super(SignalTransformer, self).__init__()
        
        self.feature_extractor = nn.Conv1d(2, d_model, kernel_size=15, stride=4, padding=7)
        self.norm = nn.LayerNorm(d_model) # Stabilization

        # Positional Embedding adapted to [batch, seq, feature] format
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, d_model))

        # Using batch_first=True here
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x: [batch, 2, 8000]
        x = self.feature_extractor(x)    # [batch, 64, 1600]
        x = x.transpose(1, 2)            # [batch, 1600, 64] -> batch_first format
        
        x = x + self.pos_embedding       
        x = self.transformer(x)          
        x = x.max(dim=1)[0]              # Max pooling over sequence (dim 1)
        return self.classifier(x)


def train_one_epoch(model, device,  loader, optimizer, criterion, epoch_num, num_epochs):
      """! This function performs one epoch of training for the given model. It iterates over the provided DataLoader, computes the loss, updates the model parameters, and tracks the training loss and accuracy. A progress bar is displayed to show real-time updates on the training process.
      @param model: The neural network model to be trained.
      @param device: The device (CPU or GPU) on which the model and data are located.
      @param loader: The DataLoader providing the training data batches.
      @param optimizer: The optimizer used for updating the model parameters.
      @param criterion: The loss function used to compute the training loss.
      @param epoch_num: The current epoch number (0-indexed) for display purposes.
      @param num_epochs: The total number of epochs for training, used for display purposes.
      @return: The average training loss for the epoch.
      """
      
      model.train()
      total_loss = 0
      correct = 0
      total = 0
      
      pbar = tqdm(loader, desc=f"Epoch {epoch_num+1}/{num_epochs} [Train]", leave=True)
      
      for signals, labels in pbar:
          signals, labels = signals.to(device), labels.to(device)
          target = labels.view(-1, 1) # Ensure shape [batch, 1]
          
          optimizer.zero_grad()
          outputs = model(signals)
          loss = criterion(outputs, target)
          
          loss.backward()
          torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
          optimizer.step()
          
          # Accuracy calculation
          # Since we use Logits, we apply a threshold at 0 (equivalent to 0.5 after Sigmoid)
          preds = (outputs > 0).float()
          correct += (preds == target).sum().item()
          total += labels.size(0)
          
          current_loss = loss.item()
          total_loss += current_loss
          
          # Dynamic display: Loss and Accuracy
          pbar.set_postfix({
              'loss': f"{current_loss:.4f}",
              'acc': f"{100 * correct / total:.2f}%"
          })
          
      return total_loss / len(loader)


def train_transformer(model, num_epochs=20) :
    """! This function orchestrates the training process for the SignalTransformer model. It loads the dataset, splits it into training and validation sets, creates DataLoaders, and iteratively trains the model while evaluating its performance on the validation set after each epoch. The best model based on validation loss is saved to disk.
    @param model: The SignalTransformer model to be trained.
    @param num_epochs: The number of epochs to train the model for.
    @return: None.
    """
    
    # 0. Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Full dataset creation
    train_dataset = DSSSDataSet("/content/drive/MyDrive/PIE/dsss_dataset_train.h5", snr_min=-20)

    # 2. Size definition (e.g., 80% train, 20% validation)
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size

    # 3. Random split
    train_ds, val_ds = random_split(train_dataset, [train_size, val_size])

    # 4. DataLoaders creation
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)

    # Initialization
    model = SignalTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    for epoch in range(num_epochs):
        # --- Training Phase (Now with progress bar) ---
        train_loss = train_one_epoch(model, device, train_loader, optimizer, criterion, epoch, num_epochs)
        
        # --- Validation Phase ---
        model.eval()
        val_loss = 0
        val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]", leave=False)
        
        with torch.no_grad():
            for signals, labels in val_pbar:
                signals, labels = signals.to(device), labels.to(device)
                outputs = model(signals)
                loss = criterion(outputs, labels.unsqueeze(1))
                val_loss += loss.item()
                val_pbar.set_postfix(val_loss=f"{loss.item():.4f}")
        
        avg_val_loss = val_loss / len(val_loader)
        
        # Summary
        print(f"✨ End of Epoch {epoch+1} | Train: {train_loss:.4f} | Val: {avg_val_loss:.4f}")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), "/content/drive/MyDrive/PIE/Transformer_model_dsss.pth")
            print(f"New record. Model saved.")


def predict_transformer(model_path, filepath, save_path="/content/drive/MyDrive/PIE/results_Transformer.csv") :
    """! This function performs inference using a trained SignalTransformer model. It loads the model, processes the test dataset, and generates predictions for each signal. The results, including the true labels and predicted labels, are saved to a CSV file for further analysis.
    @param model_path: The path to the saved model weights (e.g., .pth file).
    @param filepath: The path to the HDF5 file containing the test dataset.
    @param save_path: The path where the results CSV file will be saved.
    @return: None.
    """

    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Loading the model
    print(f"Loading model on {device}...")
    model = SignalTransformer().to(device)
    model.load_state_dict(torch.load(f"/content/drive/MyDrive/PIE/{model_path}", map_location=device))
    model.eval() 

    # Inference
    test_dataset = DSSSDataSet(filepath)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    all_preds = []
    all_labels = []

    print("Inference in progress...")
    # Adding tqdm here to wrap the loader
    with torch.no_grad():
        for signals, labels in tqdm(test_loader, desc="Prediction", unit="batch"):
            signals = signals.to(device)
            
            # Model output (logits)
            outputs = model(signals)
            
            # Conversion Logit -> Probability -> Class (0 or 1)
            # Note: (outputs > 0) is mathematically identical to torch.sigmoid(outputs) > 0.5
            preds = (outputs > 0).int().cpu().numpy()
            
            all_preds.extend(preds.flatten())
            all_labels.extend(labels.numpy())

    # Building results DataFrame
    df_results = pd.DataFrame({
        'SNR': test_dataset.snr,
        'Gp': test_dataset.gp,
        'PN_method': test_dataset.pn,
        'true_label': all_labels,
        'predicted_label': all_preds
    })

    # Accuracy calculation
    acc = (df_results['true_label'] == df_results['predicted_label']).mean()
    print(f"\n Analysis complete!")
    print(f" Global Accuracy: {acc*100:.2f}%")

    df_results.to_csv(save_path, index=False)
    print(f"Results saved in: {save_path}")


