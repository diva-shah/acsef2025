import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, rdFingerprintGenerator
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split

class MoleculeDataset(Dataset):
    def __init__(self, smiles_list, fp_size=2048, radius=2):
        self.fingerprints = []
        for smiles in smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
            fp = mfpgen.GetFingerprint(mol)
            arr = np.zeros((fp_size,))
            DataStructs.ConvertToNumpyArray(fp, arr)
            self.fingerprints.append(arr)
        
    def __len__(self):
        return len(self.fingerprints)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.fingerprints[idx])

class MolecularVAERL(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=512, latent_dim=256):
        super(MolecularVAERL, self).__init__()
        
        # VAE Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim // 2)
        )
        
        self.fc_mu = nn.Linear(hidden_dim // 2, latent_dim)
        self.fc_var = nn.Linear(hidden_dim // 2, latent_dim)
        
        # VAE Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
        
        # RL Components
        self.actor = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
        
        self.critic = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_var(h)
    
    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        recon = self.decode(z)
        action = self.actor(z)
        value = self.critic(z)
        return recon, mu, log_var, action, value

def vae_rl_loss(recon_x, x, mu, log_var, action, value, reward, beta=1.0, lambda_rl=0.5):
    # VAE loss
    BCE = F.binary_cross_entropy(recon_x, x, reduction='sum')
    KLD = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    vae_loss = BCE + beta * KLD
    
    # RL loss
    advantage = reward - value.detach()
    actor_loss = -torch.mean(advantage * action)
    critic_loss = F.mse_loss(value, reward)
    rl_loss = actor_loss + critic_loss
    
    # Combined loss
    total_loss = vae_loss + lambda_rl * rl_loss
    return total_loss
