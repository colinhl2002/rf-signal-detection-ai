# PIE MSXS03 - AI for Radio Frequency Signal Detection

## Project Overview
This project focuses on the detection of Direct Sequence Spread Spectrum (DSSS) signals using both traditional signal processing benchmarks and modern Artificial Intelligence (AI) algorithms.

Developed for the PIE 2025 Supaero course, in collaboration with Dassault, the main objective is to implement, evaluate, and compare the performance of different detection methods under varying conditions:
* **Modulation:** QPSK
* **Signal-to-Noise Ratio (SNR):** From -20 dB to 0 dB.
* **Spreading Factors (Gp)** 40, 50, and 100
* **Pseudo-Noise (PN) Codes:** M-Sequences, Gold, Barker, and Kasami.

## Theoretical Background

### What is DSSS?
Direct Sequence Spread Spectrum (DSSS) intentionally spreads the signal bandwidth using a Pseudo-Noise (PN) sequence. This makes the signal highly resistant to jamming and interference, but also pushes the signal power below the noise floor, making it notoriously difficult for unauthorized receivers to detect.

### Why use AI?
Traditional detection methods rely on:
1. **Energy Detection:** Simple, but fails when SNR is very low (the signal is hidden in noise).
2. **Cyclostationary Detection:** Exploits hidden periodicities in the signal, but also fails when SNR is very low

By framing this as a Machine Learning classification problem, models like CNNs and XGBoost can automatically learn the hidden, non-linear features of the spread signal in severe noise conditions.

## Project Structure

The repository follows a strict, modular machine learning pipeline designed to separate data generation, model training, prediction, and evaluation.

```text
MSXS03-AI_Radio_Frequency_Signal_Detection/
│
├── README.md                          # This file
├── app.py                             # Interactive Streamlit UI
├── detecteur.ipynb                    # Standalone detection 
├── generate_dataset.ipynb             # Simulator to generate DSSS signals
├── metrics.ipynb                      # Evaluates predictions and plots ROC/Pd
├── 0_datasets/                        # Generated HDF5 datasets (git-ignored)
│   ├── dsss_dataset_train.h5          # Training dataset (80%)
│   └── dsss_dataset_test.h5           # Testing dataset (20%)
│
├── 0_models/                          # Trained models and calibrated thresholds
│   ├── Transformer_model_dsss.pth     #
│   ├── XGBoost.keras                  #
│   ├── energy_model.json              #
│   └── randomforest.joblib            #
│
├── 1_training/                        # Model training and calibration notebooks
│   ├── training_BNN.ipynb             #
│   ├── training_CNN.ipynb             #
│   ├── training_CNN_heavy.ipynb       #
│   ├── training_EnergyMethod.ipynb    #
│   ├── training_RandomForest.ipynb    #
│   ├── training_Transformers.ipynb    #
│   ├── training_XGBoost.ipynb         #
│   └── training_cyclo.ipynb           #
│
├── 2_detect/                          # Inference notebooks using test data
│   ├── detect_BNN.ipynb               #
│   ├── detect_CNN.ipynb               #
│   ├── detect_EnergyMethod.ipynb      #
│   ├── detect_RandomForest.ipynb      #
│   ├── detect_Transformers.ipynb      #
│   ├── detect_XGBoost.ipynb           #
│   └── detecteur_cyclo.ipynb #
│
├── 3_results/                         # Output CSV predictions for evaluation
│   └── (results_*.csv files)
│
├── docs/                              # Technical reports and documentation for the project
│   ├── html doc.zip
│   └── final_results.png
│
└── library/                           # Core modules and utility functions
    ├── fonctions_utiles.py            #
    ├── func_cnn.py                    #
    ├── func_cyclo.py                  #
    ├── func_energymethod.py           #
    ├── func_generation.py             #
    ├── func_randomforest.py           #
    ├── func_transformer.py            #
    └── func_xgboost.py                #
```
---
## Installation & Setup

### Prerequisites
* Python 3.9+ (or your specific version)
* CUDA-compatible GPU (Highly recommended for CNN and Transformer training)

### Step 1: Clone the Repository
```bash
git clone https://github.com/your-org/MSXS03-AI_Radio_Frequency_Signal_Detection.git
cd MSXS03-AI_Radio_Frequency_Signal_Detection
```

### Step 2: Install Dependencies
Create a virtual environment and install the required packages:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```


## How to Run the Pipeline

Follow these steps to replicate the experiments:

### 1. Dataset Generation
Run `generate_dataset.ipynb` to simulate the DSSS signals and background noise. 
* This populates the `0_datasets/` folder with the necessary `.h5` files.

### 2. Training & Calibration
Navigate to the `1_training/` folder and execute the training notebook for your desired method.
* The script will process the training data and save the trained model/threshold into `0_models/`.

### 3. Signal Detection
Navigate to the `2_detect/` folder and run the corresponding detection notebook.
* This script loads the test data and the model from `0_models/`, makes predictions, and saves the output as a `.csv` file to `3_results/`.

### 4. Evaluation & Metrics
Run `metrics.ipynb` from the root directory. Change the target detector variable inside the notebook to analyze different methods. The notebook reads the corresponding predictions from `3_results/` and automatically generates:
 * Standard Metrics: Confusion matrix, accuracy score, and detailed classification report.
 * Error Analysis: Error rates broken down by Pseudo-Noise sequence type (PN_method) and Spreading Factor (Gp).
 * Visualization: A curve plotting the Probability of Detection against the Signal-to-Noise Ratio.


## How to Run the App

Run 'app.py' from the root directory by using the command line :
```bash
streamlit run app.py
```
You can choose the detection method (Energy, Cyclo, Random Forest, XGBoost, Transformer, CNN), the signal type (Noise or DSSS), the SRN value, and the Gp value. 
 * Click on `Generate Signal` button to create a signal to test
 * Click on `Run Analysis` button to analyse the signal  
The result appears : **NOISE ONLY** or **DSSS SIGNAL DETECTED** tag (with the confidence level)


## Implemented Methods
1. **Benchmark**: Energy Method, Cyclostationary.
2. **Machine Learning**: Random Forest, XGBoost.
3. **Deep Learning**: CNN, Transformer.

## Key Results & Performance

<figure>
  <img src="docs/final_results.png" alt="Texte alternatif">
  <figcaption align="center"><b>Figure 1 :</b> Detection probability curves under different SNR ratios for all methods</figcaption>
</figure>

## Key Insights
Energy-based detection yields the lowest accuracy. Performance improves with Machine Learning (ML) methods, while AI-based techniques significantly outperform both. The Transformer-based approach proves most effective, maintaining stable detection rates until the signal-to-noise ratio drops below -13 dB.

## References & Citations

* <a name="ref1"></a> [1] Tevfik Yucek and Huseyin Arslan, "A Survey of Spectrum Sensing Algorithms for Cognitive Radio Applications", Journal of Signal Processing, 2025.
* <a name="ref2"></a> [2] G. Burel, C. Bouder and O. Berder, "Detection of Direct Sequence Spread Spectrum Transmissions without Prior Knowledge"
* <a name="ref3"></a> [3] A. NAFKHA, Cyclostationarity-based versus Eigenvalues-based algo for SS in cognitive radio system
* <a name="ref4"></a> [4] G Burel, Detection of DSSS transmissions without prior knowledge
* <a name="ref5"></a> [5] D ROQUE C POULLIAT, SNR-optimal SS for chipwise
* <a name="ref6"></a> [6] MDPI Sensor 2023, DSSS Signal detection based on CNN


## Contributors
* Alexandre
* Baptiste
* Colin
* João
* Robin

Thank **Jean Garnault**, Design Engineer in the Communication, Interoperability, and Networks department for **Dassault Aviation**, for his valuable guidance and insights throughout this project.

*Project developed for PIE 2025 Supaero.*
