import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import joblib
import pandas as pd
import os
import xgboost as xgb
import torch
import torch.nn as nn
from tensorflow import keras

# --- Local function imports ---
from library.func_generation import generate_dsss, generate_noise
from library.func_randomforest import add_signal_features
from library.func_xgboost import add_features
import library.func_energymethod as energy_method
import library.func_cyclo as cyclo

# --- Transformer Model Definition ---
class SignalTransformer(nn.Module):
    def __init__(self, d_model=128, nhead=8, num_layers=4, seq_len=1600):
        super(SignalTransformer, self).__init__()
        self.feature_extractor = nn.Conv1d(2, d_model, kernel_size=15, stride=4, padding=7)
        self.norm = nn.LayerNorm(d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, d_model))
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
        x = self.feature_extractor(x)    
        x = x.transpose(1, 2)            
        x = x + self.pos_embedding       
        x = self.transformer(x)          
        x = x.max(dim=1)[0]              
        return self.classifier(x)

# --- Configuration ---
st.set_page_config(page_title="DSSS Analyzer", layout="wide")
st.title("DSSS Signal Detector")

if 'signal' not in st.session_state:
    st.session_state.signal = None
if 'mode_signal' not in st.session_state:
    st.session_state.mode_signal = None

# --- Constants ---
FS = 2e6 
FC = 1e6
BIT_RATE = 10e3
NB_BITS = 32
PN_SIZE = 10

# --- Model Loading Functions ---
@st.cache_resource
def load_rf_model(path):
    return joblib.load(path) if os.path.exists(path) else None

@st.cache_resource
def load_xgb_model(path):
    if os.path.exists(path):
        model = xgb.XGBClassifier()
        model.load_model(path)
        return model
    return None

@st.cache_resource
def load_cnn_model(path):
    return keras.models.load_model(path) if os.path.exists(path) else None

@st.cache_resource
def load_transformer_model(path, seq_len):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignalTransformer(seq_len=seq_len).to(device)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        return model, device
    return None, device

# --- Sidebar ---
st.sidebar.header("Configuration")
method_detec = st.sidebar.selectbox(
    "Detection Method", 
    ["Random Forest", "XGBoost", "Energy", "Cyclostationarity", "CNN", "Transformer"]
)

st.sidebar.divider()
mode_choice = st.sidebar.radio("Source Type", ["DSSS", "Noise"])

# Conditional display of generation parameters
if mode_choice == "DSSS":
    snr_target = st.sidebar.slider("SNR (dB)", -25, 10, -15)
    gp_target = st.sidebar.select_slider("Spreading Factor - Gp", options=[10, 20, 40, 50, 100], value=40)
else:
    # Default values to avoid undefined variable errors
    snr_target = None
    gp_target = None

signal_length = int(NB_BITS * FS / BIT_RATE)

# --- STEP 1: GENERATION ---
st.subheader("1. Signal Generation")
if st.button("Generate Signal"):
    if mode_choice == "DSSS":
        st.session_state.signal = generate_dsss(snr_target, NB_BITS, PN_SIZE, gp_target, FS, FC, BIT_RATE)
    else:
        st.session_state.signal = generate_noise(signal_length)
    st.session_state.mode_signal = mode_choice

if st.session_state.signal is not None:
    L_plot = 500
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(st.session_state.signal[0][:L_plot], color="#1f77b4")
    ax.set_title(f"Channel I Visualization - Mode: {st.session_state.mode_signal}")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

    st.divider()

    # --- STEP 2: ANALYSIS ---
    st.subheader(f"2. Analysis via {method_detec}")
    
    if st.button("Run Analysis"):
        signal_input = st.session_state.signal.reshape(1, -1)
        prediction = None
        confiance = None

        # --- RF ---
        if method_detec == "Random Forest":
            model = load_rf_model("0_models/randomforest.joblib")
            if model:
                feature_names = model.feature_names_in_[:-2]
                sample_df = pd.DataFrame(signal_input, columns=feature_names)
                sample_df = add_signal_features(sample_df)
                prediction = model.predict(sample_df)[0]
                confiance = model.predict_proba(sample_df)[0][int(prediction)]

        # --- XGB ---
        elif method_detec == "XGBoost":
            model = load_xgb_model("0_models/XGBoost.keras")
            if model:
                feature_names = model.feature_names_in_[:-2]
                sample_df = pd.DataFrame(signal_input, columns=feature_names)
                sample_df = add_features(sample_df)
                prediction = model.predict(sample_df)[0]
                confiance = model.predict_proba(sample_df)[0][int(prediction)]

        # --- Energy ---
        elif method_detec == "Energy":
            threshold = energy_method.load_threshold("0_models/energy_model.json")
            if threshold is not None:
                signal_3d = signal_input.reshape(1, 2, -1)
                energies = energy_method.compute_energy(signal_3d)
                energie_measure = energies[0]
                prediction = int(energy_method.predict_labels(energies, threshold)[0])
                prob = 1 / (1 + np.exp(-(energie_measure - threshold) * 10))
                confiance = prob if prediction == 1 else (1 - prob)
                st.write(f"Measured energy: `{energie_measure:.4f}` (Threshold: `{threshold:.4f}`)")

        # --- Cyclostationarity ---
        elif method_detec == "Cyclostationarity":
            threshold = cyclo.load_threshold("0_models/cyclo_model.json")
            if threshold is not None:
                L = signal_input.shape[1] // 2
                I_component = signal_input[0, :L]
                Q_component = signal_input[0, L:]
                
                # Create a temporary DataFrame to match the library's expectations
                I_cols = {f'I_{i}': I_component[i] for i in range(L)}
                Q_cols = {f'Q_{i}': Q_component[i] for i in range(L)}
                row = pd.Series({**I_cols, **Q_cols})
                
                cyclo_value = cyclo.compute_cyclo(row)
                prediction = int(cyclo.predict_labels(np.array([cyclo_value]), threshold)[0])

                prob = 1 / (1 + np.exp(-(cyclo_value - threshold) * 10))
                confiance = prob if prediction == 1 else (1 - prob)
            
                st.write(f"Measured Cyclo Value: `{cyclo_value:.4f}` (Threshold: `{threshold:.4f}`)")

        # --- CNN (TensorFlow) ---
        elif method_detec == "CNN":
            model = load_cnn_model("0_models/CNN_heavy.keras")
            if model:
                # Preprocessing: (Batch, Length, Channels)
                L = signal_input.shape[1] // 2
                sig_reshaped = signal_input.reshape(1, 2, L)
                sig_cnn = np.transpose(sig_reshaped, (0, 2, 1)) 
                
                prob = model.predict(sig_cnn, verbose=0).flatten()[0]
                prediction = 1 if prob > 0.5 else 0
                confiance = prob if prediction == 1 else (1 - prob)
            else:
                st.error("CNN model not found.")

        # --- Transformer (PyTorch) ---
        elif method_detec == "Transformer":
            L = signal_input.shape[1] // 2
            calc_seq_len = L // 4 # stride 4 in Conv1d
            model, device = load_transformer_model("0_models/Transformer_model_dsss.pth", calc_seq_len)
            
            if model:
                # Preprocessing: [Batch, Channels, Length] + Normalization
                sig_tensor = signal_input.reshape(1, 2, -1)
                sig_tensor = (sig_tensor - sig_tensor.mean()) / (sig_tensor.std() + 1e-8)
                sig_tensor = torch.from_numpy(sig_tensor).float().to(device)
                
                with torch.no_grad():
                    output = model(sig_tensor)
                    prob = torch.sigmoid(output).item()
                    prediction = 1 if prob > 0.5 else 0
                    confiance = prob if prediction == 1 else (1 - prob)
            else:
                st.error("Transformer model not found.")

        # --- DISPLAY RESULTS ---
        if prediction is not None:
            col1, col2 = st.columns(2)
            with col1:
                if prediction == 1:
                    st.success("**RESULT: DSSS SIGNAL DETECTED**")
                else:
                    st.error("**RESULT: NOISE ONLY**")
            with col2:
                st.metric("Confidence", f"{confiance:.2%}")
                st.progress(float(confiance))