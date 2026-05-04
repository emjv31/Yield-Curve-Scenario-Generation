import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore') 
# stats & ML
import torch
import torch.nn as nn
import torch.nn.functional as F
import random


# Function that set the seeds to ensure reproducibility of the results. It is required because in the GAN we generate random noise
def set_seed(seed= 342):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed) # PyTorch CPU seed
    torch.cuda.manual_seed_all(seed) # PyTorch GPU seed
    # control thant cudnn behaves consistently across runs
    torch.backends.cudnn.deterministic = True # Make PyTorch deterministic
    torch.backends.cudnn.benchmark = False

set_seed(342)

##########
### cGAN-CNN ARCHITECTURE 
#########
# Define the generator and the discriminator
# Implementation with the support of chatGPT I am not an expert of GenAI and I do not have relevant working experience with this
# This can be improved, or at least some experiments with different configurations can be performed.

class Generator(nn.Module):
    def __init__(self, noise_dim, cond_dim, seq_len, n_features=3, hidden_channels = 32):
        super().__init__()
        self.seq_len = seq_len
        self.n_features = n_features
        self.input_dim = noise_dim + cond_dim

        self.fc = nn.Linear(self.input_dim, hidden_channels * (seq_len // 2))  # e.g., 32*5 = 160

        self.net = nn.Sequential(
            nn.ConvTranspose1d(hidden_channels, n_features, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def forward(self, noise, cond):
        x = torch.cat([noise, cond], dim=1)
        x = self.fc(x)                              # shape (B_size, n_kernels * (seq_len//2))
        x = x.view(x.size(0), -1, self.seq_len // 2)  # (B_size, n_kernels, seq_len//2)
        x = self.net(x)                            # (B_size, n_features, seq_len)
        return x.permute(0, 2, 1)                  # (B_size, seq_len, n_features)



#### 
# DISCRIMINATOR 
### 

class Discriminator(nn.Module):
    def __init__(self, seq_len, cond_dim, n_features = 3, hidden_channels=64):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(n_features, hidden_channels // 2, kernel_size=4, stride=2, padding=1),  # shape (B, C//2, ~5)
            nn.LeakyReLU(0.2),
            nn.Conv1d(hidden_channels // 2, hidden_channels, kernel_size=4, stride=2, padding=1),  # shape (B, C, ~3)
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool1d(1)  # Output (B, C, 1)
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_channels + cond_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x, cond):
        x = x.permute(0, 2, 1)  
        x = self.cnn(x)                # (B, C, 1)
        x = x.view(x.size(0), -1)      # (B, C)
        x = torch.cat([x, cond], dim=1)
        return self.fc(x)


## PRE-TRAINING 
        
# Helper function designed to create a batch of training samples where each sample includes:
# - a sequence of synthetic financial data (i.e. filtered PCA components of yield data over 10 days)
# -  conditioning info: market regime indicator (as a one-hot encoded vector) and the latest (latent) market 
#   state (from Kalman-filtered PCA components)

#The function will be called at each training step to by both the discriminator and generator. Crucial to generate realistic, 
# regime-dependent time series - it enables conditional learning based on market regimes (e.g. num_regimes) and latent states (e.g. sequences). 

# Input: num_regimes 
#        sequences

# Output: X_real, data seq used to train the discriminator 
#         cond, conditioning variables/info used by generator and discr.

def prepare_batch(sequences, num_regimes, batch_size=64):
    batch = random.sample(sequences, batch_size)
    X_real, cond = [], []

    for seq, kalman_state, regime in batch:
        # generated sequences
        X_real.append(seq)
        # conditioning info
        regime_onehot = F.one_hot(torch.tensor(regime), num_classes=num_regimes).float()
        kalman_tensor = torch.tensor(kalman_state, dtype=torch.float32)
        full_cond = torch.cat([kalman_tensor, regime_onehot])
        cond.append(full_cond)

    X_real = torch.tensor(np.array(X_real), dtype=torch.float32) 
    cond = torch.stack(cond)
    return X_real, cond
