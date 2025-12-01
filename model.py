import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    Simple CNN for WiFi Radio Frequency Fingerprinting
    Input: (batch_size, 2, 320) - 2 channels (I/Q), 320 samples (LSTF + LLTF)
    """
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv1d(in_channels=2, out_channels=32, kernel_size=5, padding=2)
        
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, padding=2)
        
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        
        # Calculate the flattened size after convolutions
        # 320 -> 160 -> 80 -> 40
        self.flatten_size = 40960  # for wifi
        # self.flatten_size = 6144  # for ble
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.flatten_size, 256)
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(256, num_classes)
    
    def forward(self, x):
        # x shape: (batch_size, 2, 320)
        x = F.relu(self.conv1(x))
        # x = self.pool1(x)
        
        x = F.relu(self.conv2(x))
        # x = self.pool2(x)
        
        x = F.relu(self.conv3(x))
        # x = self.pool3(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        # x = self.dropout(x)
        x = self.fc2(x)
        
        return x

