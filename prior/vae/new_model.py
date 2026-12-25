import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, rdFingerprintGenerator
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split

class MolecularRNNVAE(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=512, latent_dim=256, rnn_hidden_dim=256):
        super(MolecularRNNVAE, self).__init__()
        
        # VAE Encoder with RNN
        self.encoder_cnn = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.2)
        )
        
        self.encoder_rnn = nn.GRU(
            input_size=hidden_dim,
            hidden_size=rnn_hidden_dim,
            num_layers=2,
            bidirectional=True,
            batch_first=True
        )
        
        # Latent space projections
        self.fc_mu = nn.Linear(rnn_hidden_dim * 2, latent_dim)
        self.fc_var = nn.Linear(rnn_hidden_dim * 2, latent_dim)
        
        # Decoder with RNN
        self.decoder_rnn = nn.GRU(
            input_size=latent_dim,
            hidden_size=rnn_hidden_dim,
            num_layers=2,
            batch_first=True
        )
        
        self.decoder_fc = nn.Sequential(
            nn.Linear(rnn_hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
        
        # RL Components
        self.actor_rnn = nn.GRU(
            input_size=latent_dim,
            hidden_size=rnn_hidden_dim,
            num_layers=2,
            batch_first=True
        )
        
        self.critic_rnn = nn.GRU(
            input_size=latent_dim,
            hidden_size=rnn_hidden_dim,
            num_layers=2,
            batch_first=True
        )
        
        self.actor_fc = nn.Linear(rnn_hidden_dim, input_dim)
        self.critic_fc = nn.Linear(rnn_hidden_dim, 1)
        
        # Additional parameters
        self.sequence_length = 128
        self.temperature = 1.0
        
    def encode(self, x):
        h = self.encoder_cnn(x)
        h = self.prepare_sequence(h)
        h, _ = self.encoder_rnn(h)
        h = h[:, -1, :]
        return self.fc_mu(h), self.fc_var(h)
    
    def prepare_sequence(self, x):
        """Prepare input for RNN processing"""
        return x.unsqueeze(1).repeat(1, self.sequence_length, 1)
    
    def reparameterize(self, mu, log_var):
        """Sample from latent space with temperature"""
        std = torch.exp(0.5 * log_var) * self.temperature
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def pre_rnn_projection(self, z):
        """Project tensor to correct dimensions before RNN processing"""
        if not hasattr(self, 'pre_rnn_proj'):
            self.pre_rnn_proj = nn.Sequential(
                nn.Linear(256, 512),  # Match input dimension
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(512, 256)  # Project to RNN input size
            ).to(z.device)
            
        # Handle input shape
        z = z.view(-1, 256)  # Ensure correct input shape
        projected = self.pre_rnn_proj(z)
        return projected

    def decode(self, z):
        """Enhanced RNN decoder with proper dimension handling"""
        # Project z to correct dimension
        if not hasattr(self, 'pre_rnn_projection'):
            self.pre_rnn_projection = nn.Sequential(
                nn.Linear(256, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Linear(512, 256)
            ).to(z.device)
        
        # Project and prepare sequence
        z_projected = self.pre_rnn_projection(z)
        z_seq = self.prepare_sequence(z_projected)
        
        # Process through RNN layers
        h = z_seq
        hidden_states = []
        
        # Ensure consistent dimensions
        batch_size = z_seq.size(0)
        seq_len = z_seq.size(1)
        hidden_dim = self.decoder_rnn.hidden_size
        
        # Get all hidden states
        h_out, _ = self.decoder_rnn(h)
        hidden_states = h_out.view(batch_size, seq_len, hidden_dim)
        
        # Take final hidden state
        output = self.decoder_fc(hidden_states[:, -1, :])
        
        return output



    
    def forward(self, x):
        """Forward pass with sequence processing"""
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        recon = self.decode(z)
        
        # Process through RL components
        action = self.process_action(z)
        value = self.process_value(z)
        
        return recon, mu, log_var, action, value
    
    def process_action(self, z):
        """Process latent vector through actor network"""
        z = self.prepare_sequence(z)
        h, _ = self.actor_rnn(z)
        return torch.sigmoid(self.actor_fc(h[:, -1, :]))
    
    def process_value(self, z):
        """Process latent vector through critic network"""
        z = self.prepare_sequence(z)
        h, _ = self.critic_rnn(z)
        return self.critic_fc(h[:, -1, :])
    
    def set_temperature(self, temp):
        """Adjust sampling temperature"""
        self.temperature = temp
    
    def calculate_sequence_loss(self, recon_batch, seq_data, vocab):
        """Calculate sequence-based loss for RNN component"""
        batch_size = recon_batch.size(0)
        seq_len = seq_data.size(1)  # Get sequence length
        vocab_size = len(vocab)
        
        # Create projection layer if not exists
        if not hasattr(self, 'seq_projection'):
            self.seq_projection = nn.Linear(recon_batch.size(-1), vocab_size).to(recon_batch.device)
        
        # Project reconstruction to match vocabulary size
        recon_logits = self.seq_projection(recon_batch)  # [batch_size, vocab_size]
        
        # Reshape tensors to match dimensions
        recon_logits = recon_logits.unsqueeze(1).repeat(1, seq_len, 1)  # [batch_size, seq_len, vocab_size]
        seq_data = seq_data[:batch_size]  # Ensure matching batch size
        
        # Flatten for cross entropy
        recon_logits = recon_logits.reshape(-1, vocab_size)  # [batch_size * seq_len, vocab_size]
        seq_data = seq_data.reshape(-1)  # [batch_size * seq_len]
        
        return F.cross_entropy(
            recon_logits,
            seq_data,
            ignore_index=0  # Ignore padding
        )


        
    def calculate_advantage(self, value, reward):
        """Calculate advantage for RL component"""
        return reward - value.detach()

    def convert_to_bitvector(self, fp_array):
        """Convert numpy array to RDKit bit vector"""
        if len(fp_array.shape) > 1:
            fp_array = fp_array.flatten()
        
        bit_vec = DataStructs.ExplicitBitVect(2048)
        for i in range(min(len(fp_array), 2048)):
            if fp_array[i] >= 0.5:
                bit_vec.SetBit(i)
        return bit_vec


def vae_rl_loss(recon_x, x, mu, log_var, action, value, reward):
    """Calculate combined VAE and RL loss"""
    # Reconstruction loss
    recon_loss = F.binary_cross_entropy(recon_x, x, reduction='sum')
    
    # KL divergence
    kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
    
    # Actor-Critic loss
    advantage = reward - value.detach()
    actor_loss = -(advantage * torch.log(action + 1e-10)).mean()
    critic_loss = F.mse_loss(value, reward)
    
    return recon_loss + kl_loss + actor_loss + critic_loss