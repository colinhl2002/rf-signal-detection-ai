#!/usr/bin/env python3
##
# @file func_generation.py
# @brief DSSS signal generation library for training and testing.
#
# @section description_gen Description
# This library provides a complete pipeline for generating synthetic datasets 
# of Direct Sequence Spread Spectrum (DSSS) signals. It includes:
# - Multiple PN sequence generators (M-sequence, Gold, Barker, Kasami).
# - Baseband spreading and QPSK modulation.
# - AWGN channel simulation with SNR control.
# - Data normalization and standardization for Deep Learning models.
#
# @section project_info Project Info
# Part of the PIE MSXS03 Project (2025-2026).
#


import h5py
import pandas as pd
import numpy as np

def m_sequence(length, taps):
    """Returns an M-sequence of length 'length' with values in {0, 1}."""
    state = np.ones(max(taps), dtype=int)
    seq = []
    for _ in range(length):
        out = state[-1]
        seq.append(out)
        feedback = np.mod(np.sum(state[np.array(taps)-1]), 2)
        state[1:] = state[:-1]
        state[0] = feedback
    return np.array(seq, dtype=int)

def gold_sequence(length, taps1, taps2):
    """Generates a Gold code by XORing two M-sequences {0, 1}."""
    s1 = m_sequence(length, taps1)
    s2 = m_sequence(length, taps2)
    return np.bitwise_xor(s1, s2)

def barker_sequence(length=13):
    """0/1 version of the Barker sequence."""
    barker_polar = np.array([1,1,1,1,1,-1,-1,1,1,-1,1,-1,1])
    barker_01 = (1 - barker_polar) // 2 
    rep = int(np.ceil(length / len(barker_01)))
    return np.tile(barker_01, rep)[:length]

def kasami_sequence(length=63):
    """0/1 version of the Kasami sequence."""
    base_polar = np.array([
        1,1,1,1,1,-1,1,1,1,-1,1,-1,-1,1,-1,1,1,-1,1,1,
        -1,-1,1,-1,-1,1,1,1,-1,1,-1,1,-1,-1,-1,1,1,-1,1,
        1,1,-1,-1,1,-1,1,1,-1,-1,-1,1,-1,-1,-1,1,1,1,1,
        -1,1,1,-1,-1,1,-1,1,-1
    ])
    base_01 = (1 - base_polar) // 2
    rep = int(np.ceil(length / len(base_01)))
    return np.tile(base_01, rep)[:length]

sequence_methods = [
    lambda l: m_sequence(l, taps=[7,1]),
    lambda l: m_sequence(l, taps=[7,3]),
    lambda l: gold_sequence(l, taps1=[7,1], taps2=[7,3]),
    lambda l: barker_sequence(l),
    lambda l: kasami_sequence(l),
]

method_names = [
    "M-sequence (7,1)",
    "M-sequence (7,3)",
    "Gold code (7,1)(7,3)",
    "Barker (13)",
    "Kasami (63)",
]

def random_pn_sequence(length):
    """
    Generates a purely random binary sequence {0, 1}.
    """
    return np.random.randint(0, 2, size=length)

def generate_dsss_signal_binary(nb_bits, pn_size, Gp, random_mode=True):
    """
    Generates a binary DSSS signal in baseband.

    nb_bits    : number of information bits
    pn_size    : length of the base PN sequence
    Gp         : spreading factor
    random_mode: If True, forces the use of a purely random PN sequence.
    """

    if Gp % pn_size != 0:
        raise ValueError("Gp doit être un multiple entier de pn_size")

    # Binary message generation {0,1}
    bits = np.random.choice([0, 1], nb_bits)

    # 2 & 3. Selection and generation of the base PN sequence
    if random_mode:
        pn_base = random_pn_sequence(pn_size)
        method_used = "Pure Random PN"
    else:
        # Random choice among structured methods (M-seq, Gold, Barker, Kasami)
        random_int = np.random.randint(0, len(sequence_methods))
        pn_base = sequence_methods[random_int](pn_size)
        method_used = method_names[random_int]

    # Repeat the PN for each bit (to reach the spreading factor Gp)
    pn_per_bit = np.tile(pn_base, Gp // pn_size)  # size = Gp

    # Construct the global PN sequence (for the entire message)
    pn_seq = np.tile(pn_per_bit, nb_bits)         # size = nb_bits * Gp

    # Spread the binary message (each bit is repeated Gp times)
    message_spread = np.repeat(bits, Gp)           # size = nb_bits * Gp

    # DSSS (Chip-by-chip XOR for binary {0,1})
    dsss_signal = np.bitwise_xor(message_spread, pn_seq)

    return dsss_signal, method_used


def generate_noise_signal(length):
    """Generates pure white Gaussian noise."""
    return np.random.randn(length)

def qpsk_modulate(bits, fs, fc, bit_rate, Gp, amplitude=1):
    """
    QPSK modulation of a bit sequence.
    
    bits      : array/list of 0s and 1s (must be even length!)
    fs        : sampling frequency (Hz)
    fc        : carrier frequency (Hz)
    bit_rate  : bit rate (bits/s)
    amplitude : amplitude of the modulated signal
    """

    bits = np.array(bits)

    # QPSK = 2 bits -> 1 symbol → symbol_rate = bit_rate*Gp / 2
    symbol_rate = bit_rate*Gp / 2
    Ts = 1 / symbol_rate
    samples_per_symbol = int(fs / symbol_rate)

    # Ensure an even number of bits
    if len(bits) % 2 != 0:
        bits = np.append(bits, 0)

    # Group bits into pairs
    bit_pairs = bits.reshape(-1, 2)

    # Mapping Gray QPSK :
    # 00 -> +1 +1
    # 01 -> -1 +1
    # 11 -> -1 -1
    # 10 -> +1 -1
    mapping = {
        (0,0): ( +1, +1),
        (0,1): ( -1, +1),
        (1,1): ( -1, -1),
        (1,0): ( +1, -1),
    }

    # Generate I/Q sequence
    I = np.array([mapping[tuple(b)][0] for b in bit_pairs])
    Q = np.array([mapping[tuple(b)][1] for b in bit_pairs])

    # Extend each symbol over samples_per_symbol
    I_up = np.repeat(I, samples_per_symbol)
    Q_up = np.repeat(Q, samples_per_symbol)

    # Time vector
    t = np.arange(len(I_up)) / fs

    # Quadrature carriers
    carrier_I = np.cos(2*np.pi*fc*t)
    carrier_Q = np.sin(2*np.pi*fc*t)

    # QPSK Modulation: s(t) = I*cos - Q*sin
    modulated_signal = amplitude * (I_up * carrier_I - Q_up * carrier_Q)

    return modulated_signal, I_up, Q_up, t


def add_awgn_noise(modulated_signal, SNR_dB):
    """  
    Adds Additive White Gaussian Noise (AWGN) to a modulated signal based on SNR.

    modulated_signal : numpy array, modulated BPSK signal
    SNR_dB           : signal-to-noise ratio in dB

    Returns:
        noisy_signal : modulated signal + noise
        noise        : the added noise
    """
    # Average signal power
    P_signal = np.mean(modulated_signal**2)
    # Calculate noise power to achieve target SNR
    P_noise = P_signal / (10**(SNR_dB / 10))
    # Gaussian noise generation
    noise = np.sqrt(P_noise) * np.random.randn(len(modulated_signal))
    # Noisy signal
    noisy_signal = modulated_signal + noise
    
    return noisy_signal, noise



def generate_dsss(SNR_dB, Nb_bits, pn_size, Gp, fs, fc, bit_rate):
        """
        Full generation of a standardized DSSS sample (I/Q).
        """

        dsss, method = generate_dsss_signal_binary(Nb_bits, pn_size, Gp)   
        _, Iup, Qup, _ = qpsk_modulate(
            dsss, fs, fc, bit_rate, Gp
        )
            
        I_noisy, _ = add_awgn_noise(Iup, SNR_dB)
        Q_noisy, _ = add_awgn_noise(Qup, SNR_dB)
            
        # Each element in all_samples is a (2, L) array
        I_Q_sample = np.stack((I_noisy, Q_noisy), axis=0) 

        # AMPLITUDE NORMALIZATION (max |I,Q| = 1)
        max_amp = np.max(np.abs(I_Q_sample))
        I_Q_sample = I_Q_sample / (max_amp + 1e-12)

        # Calculate mean / std over the entire dataset (excluding labels)
        with h5py.File('0_datasets/dsss_dataset_train.h5', 'r') as f:
            mean = f.attrs['mean']
            std = f.attrs['std']
        
        I_Q_sample = (I_Q_sample - mean) / std
        
        return I_Q_sample


def generate_noise(signal_length):
        """
        Full generation of a standardized pure noise sample (I/Q).
        """
        
        noise_I = generate_noise_signal(int(signal_length))
        noise_Q = generate_noise_signal(int(signal_length))

        noise_only = np.stack((noise_I, noise_Q), axis=0)

        # AMPLITUDE NORMALIZATION 
        max_amp = np.max(np.abs(noise_only))
        noise_only = noise_only / (max_amp + 1e-12)

        # Calculate mean / std over the entire dataset (excluding labels)
        with h5py.File('0_datasets/dsss_dataset_train.h5', 'r') as f:
            mean = f.attrs['mean']
            std = f.attrs['std']
    
        noise_only = (noise_only - mean) / (std)

        return noise_only