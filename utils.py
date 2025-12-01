import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os
import sys
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import glob
from scipy.io import loadmat
import re



def load_dataset_wifi(data_path, legacy_preamble_only=True):
    """ You can write your own dataset loading function here, e.g., load from csv, h5, etc."""
    data = np.load(data_path, allow_pickle=True)
    preamble = data['preamble'] # input data
    mac_addr = data['mac'] # as a string array (label)
    csi = data['csi']
    snr = data['snr']
    cfo = data['cfo']

    # drop the samples which have snr less than 20 db (typically we prefer the tranining set consist of high snr samples) [optional]
    # mask = snr >= 20
    # preamble = preamble[mask]
    # mac_addr = mac_addr[mask]
    # csi = csi[mask]
    # snr = snr[mask]
    # cfo = cfo[mask]

    # Convert MAC addresses to integer labels
    unique_macs = np.unique(mac_addr)
    mac_to_label = {mac: i for i, mac in enumerate(unique_macs)}
    labels = np.array([mac_to_label[mac] for mac in mac_addr])

    num_classes = len(unique_macs)
    print(f"\n{'='*60}")
    print(f"Dataset Statistics:")
    print(f"{'='*60}")
    print(f"Total Samples: {len(preamble)}")
    print(f"Number of Classes (MAC addresses): {num_classes}")
    print(f"Input shape: {preamble.shape}")
    print(f"\nSamples per Class (MAC Address):")
    print(f"{'-'*60}")
    
    # Count samples for each MAC address
    from collections import Counter
    mac_counts = Counter(mac_addr)
    
    # Sort by label index for consistent display
    sorted_macs = sorted(unique_macs, key=lambda x: mac_to_label[x])
    
    for i, mac in enumerate(sorted_macs):
        count = mac_counts[mac]
        percentage = 100.0 * count / len(preamble)
        print(f"  Class {i:2d} ({mac:17s}): {count:5d} samples ({percentage:5.2f}%)")
    
    print(f"{'='*60}\n")

    if legacy_preamble_only:
        preamble = preamble[:, :320]

    return preamble, labels, csi, snr, cfo



class SupervisedDataset(Dataset):
    """Custom Dataset with data augmentation"""

        ###################################################################################
        #######   Please include proprocessing and augmentation algorithms here!   ########
        ###################################################################################

    def __init__(self, data, labels, augment=False, noise_db_range=(20, 50), fixed_snr_db=None):
        # Keep complex numbers until iq_feature is applied
        if np.iscomplexobj(data):
            self.data = torch.from_numpy(data).to(torch.complex64)
        else:
            self.data = torch.from_numpy(data)
        
        self.labels = torch.from_numpy(labels).long()
        self.augment = augment
        self.noise_db_range = noise_db_range
        self.fixed_snr_db = fixed_snr_db
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        x = self.data[idx]
        y = self.labels[idx]
        
        # x = self.remove_dc_offset(x)
        # x = self.remove_cfo(x, self.cfo)

        if self.augment:
            if self.fixed_snr_db is not None:
                x = add_white_noise(x, snr_db=self.fixed_snr_db)
            else:
                x = add_white_noise(x, noise_db_range=self.noise_db_range)
        
            ###########################################
            #######   add mutipath here        #####$##
            ###########################################

        x = self.power_normalize(x)
        x = self.iq_feature(x)

        return x, y

    def power_normalize(self, signal):
        """Power normalize the signal"""
        # For complex signals, calculate power as |signal|^2
        if torch.is_complex(signal):
            power = torch.mean(torch.abs(signal) ** 2)
        else:
            power = torch.mean(signal ** 2)

        return signal / torch.sqrt(power)


    # def remove_dc_offset(self, signal):
    #     """Remove DC offset from the signal"""
    #     return signal - torch.mean(signal)

    # def remove_cfo(self, signal, cfo):
    #     """Remove CFO from the signal"""
    #     return signal * torch.exp(1j * 2 * np.pi * cfo * torch.arange(signal.size(1)))

    
    def iq_feature(self, signal):
        'Divide complex iq samples into real and imaginary parts (two channels)'
        signal_decoupled = torch.stack([signal.real, signal.imag], dim=0)
        return signal_decoupled


def add_white_noise(signal, noise_db_range=None, snr_db=None):
    """
    Add white noise with specified SNR
    
    Args:
        signal: Input signal (torch.Tensor, can be complex)
        noise_db_range: Tuple (min_snr, max_snr) for random SNR selection, or None
        snr_db: Fixed SNR value in dB, or None. If both are None, defaults to random range (20, 50)
    
    Returns:
        signal with added noise
    """
    # Determine SNR value
    if snr_db is not None:
        # Use fixed SNR
        snr_db = float(snr_db)
    elif noise_db_range is not None:
        # Randomly choose SNR in dB from range
        snr_db = np.random.uniform(noise_db_range[0], noise_db_range[1])
    else:
        # Default range if nothing specified
        snr_db = np.random.uniform(20, 50)
    
    # Calculate signal power
    # For complex signals, calculate power as |signal|^2
    if torch.is_complex(signal):
        signal_power = torch.mean(torch.abs(signal) ** 2)
    else:
        signal_power = torch.mean(signal ** 2)
    
    # Calculate noise power based on desired SNR
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    
    # Generate white noise
    # For complex signals, generate complex noise
    if torch.is_complex(signal):
        noise_real = torch.randn_like(signal.real) * torch.sqrt(noise_power / 2)
        noise_imag = torch.randn_like(signal.imag) * torch.sqrt(noise_power / 2)
        noise = torch.complex(noise_real, noise_imag)
    else:
        noise = torch.randn_like(signal) * torch.sqrt(noise_power)
    
    return signal + noise