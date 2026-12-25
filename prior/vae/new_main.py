import torch
import torch.nn as nn
import torch.nn.functional as F
import rdkit
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, rdFingerprintGenerator
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from new_conversion import RNNMoleculeGenerator
from new_model import MolecularRNNVAE
import pickle

ADAGRASIB_SMILES = "CN1CCC[C@H]1COC2=NC3=C(CCN(C3)C4=CC=CC5=C4C(=CC=C5)Cl)C(=N2)N6CCN([C@H](C6)CC#N)C(=O)C(=C)F"
PRETRAIN_PATH = "./dataset/pretrain_cleaned.smi" 
FINETUNE_PATH = "./dataset/finetune_cleaned.smi"

class MoleculeDataset(Dataset):
    def __init__(self, smiles_list, fp_size=2048, radius=2, max_seq_length=128):
        self.fingerprints = []
        self.sequences = []
        self.max_seq_length = max_seq_length
        
        # Create global vocabulary first
        self.vocab = self._create_global_vocabulary(smiles_list)
        
        for smiles in smiles_list:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                mol.UpdatePropertyCache(strict=False)
                Chem.GetSymmSSSR(mol)  # Initialize ring info
                Chem.AssignStereochemistry(mol)
                # Generate fingerprint
                mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
                fp = mfpgen.GetFingerprint(mol)
                arr = np.zeros((fp_size,))
                DataStructs.ConvertToNumpyArray(fp, arr)
                self.fingerprints.append(arr)
                
                # Generate padded sequence
                seq = self._smiles_to_sequence(smiles)
                padded_seq = self._pad_sequence(seq)
                self.sequences.append(padded_seq)

    def _create_global_vocabulary(self, smiles_list):
        """Create a global vocabulary from all SMILES"""
        vocab = set()
        for smiles in smiles_list:
            vocab.update(set(smiles))
        vocab = sorted(list(vocab))
        return {c: i for i, c in enumerate(['<PAD>'] + vocab)}

    def _smiles_to_sequence(self, smiles):
        """Convert SMILES to numerical sequence using global vocabulary"""
        return torch.tensor([self.vocab.get(c, self.vocab['<PAD>']) for c in smiles])

    def _pad_sequence(self, seq):
        """Pad or truncate sequence to max_seq_length"""
        if len(seq) > self.max_seq_length:
            return seq[:self.max_seq_length]
        return F.pad(seq, (0, self.max_seq_length - len(seq)), value=self.vocab['<PAD>'])

    def __len__(self):
        return len(self.fingerprints)

    def __getitem__(self, idx):
        return torch.FloatTensor(self.fingerprints[idx]), self.sequences[idx]


# class MolecularRNNVAE(nn.Module):
#     def __init__(self, input_dim=2048, hidden_dim=512, latent_dim=256, rnn_hidden_dim=256):
#         super(MolecularRNNVAE, self).__init__()
        
#         # RNN Encoder
#         self.rnn_encoder = nn.GRU(
#             input_size=input_dim,
#             hidden_size=rnn_hidden_dim,
#             num_layers=2,
#             bidirectional=True,
#             batch_first=True
#         )
        
#         # VAE Encoder
#         self.encoder = nn.Sequential(
#             nn.Linear(rnn_hidden_dim * 2, hidden_dim),
#             nn.ReLU(),
#             nn.BatchNorm1d(hidden_dim),
#             nn.Dropout(0.2)
#         )
        
#         # Latent space
#         self.fc_mu = nn.Linear(hidden_dim, latent_dim)
#         self.fc_var = nn.Linear(hidden_dim, latent_dim)
        
#         # RNN Decoder
#         self.rnn_decoder = nn.GRU(
#             input_size=latent_dim,
#             hidden_size=rnn_hidden_dim,
#             num_layers=2,
#             batch_first=True
#         )
        
#         # Output layers
#         self.decoder = nn.Sequential(
#             nn.Linear(rnn_hidden_dim, hidden_dim),
#             nn.ReLU(),
#             nn.BatchNorm1d(hidden_dim),
#             nn.Linear(hidden_dim, input_dim),
#             nn.Sigmoid()
#         )
        
#         # RL Components
#         self.actor = nn.Sequential(
#             nn.Linear(latent_dim, hidden_dim),
#             nn.ReLU(),
#             nn.Linear(hidden_dim, input_dim),
#             nn.Sigmoid()
#         )
        
#         self.critic = nn.Sequential(
#             nn.Linear(latent_dim, hidden_dim),
#             nn.ReLU(),
#             nn.Linear(hidden_dim, 1)
#         )

#     def encode(self, x):
#         # RNN encoding
#         x = x.unsqueeze(1).repeat(1, 32, 1)  # Add sequence dimension
#         rnn_out, _ = self.rnn_encoder(x)
#         rnn_out = rnn_out[:, -1, :]  # Take last hidden state
        
#         # VAE encoding
#         h = self.encoder(rnn_out)
#         return self.fc_mu(h), self.fc_var(h)

#     def decode(self, z):
#         # RNN decoding
#         z = z.unsqueeze(1).repeat(1, 32, 1)  # Add sequence dimension
#         rnn_out, _ = self.rnn_decoder(z)
#         rnn_out = rnn_out[:, -1, :]  # Take last hidden state
        
#         # VAE decoding
#         return self.decoder(rnn_out)

#     def reparameterize(self, mu, log_var):
#         std = torch.exp(0.5 * log_var)
#         eps = torch.randn_like(std)
#         return mu + eps * std

#     def forward(self, x):
#         mu, log_var = self.encode(x)
#         z = self.reparameterize(mu, log_var)
#         recon = self.decode(z)
#         action = self.actor(z)
#         value = self.critic(z)
#         return recon, mu, log_var, action, value

# def calculate_sequence_loss(recon_batch, data):
#     """Calculate sequence-based loss for RNN component"""
#     return F.cross_entropy(recon_batch.view(-1, recon_batch.size(-1)), 
#                          data.view(-1), reduction='mean')

# def calculate_advantage(value, reward):
#     """Calculate advantage for RL component"""
#     return reward - value.detach()

def train_rnn_vae(model, train_loader, optimizer, device, epochs):
    model.train()
    print("Epochs starting...")
    for epoch in range(epochs):
        total_loss = 0
        t = len(train_loader) - 1
        x = -1
        for batch_idx, (data, seq_data) in enumerate(train_loader):
            x += 1
            print(f"Epoch: {epoch}; Loop {x} of {t}")
            data, seq_data = data.to(device).float(), seq_data.to(device).long()
            optimizer.zero_grad()
            batch_size = data.size(0)
            seq_data = seq_data[:batch_size]  # Ensure matching batch size
            
            # Forward pass with RNN components
            recon_batch, mu, log_var, action, value = model(data)
            
            # Calculate losses
            # print("Calculating losses...")
            recon_loss = F.binary_cross_entropy(recon_batch, data)
            kl_loss = -0.5 * torch.sum(1 + log_var - mu.pow(2) - log_var.exp())
            seq_loss = model.calculate_sequence_loss(recon_batch, seq_data, get_vocabulary())
            # print("Losses Calculated.")
            
            
            # RL components
            # print("Calculating other metrics (reward, advantage, etc)")
            reward = torch.ones_like(value)  # Placeholder reward
            advantage = model.calculate_advantage(value, reward)
            actor_loss = -torch.mean(advantage * action)
            critic_loss = F.mse_loss(value, reward)
            # print("Calculating other metrics completed")
            
            # Combined loss
            loss = recon_loss + kl_loss + 0.5 * seq_loss + 0.1 * (actor_loss + critic_loss)
            
            # print("Updating weights/biases based on loss and optimizing steps")
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f'Epoch {epoch}: Average loss = {total_loss/len(train_loader.dataset):.4f}')

def write_analogs_to_file(generated_smiles, filename='generated_analogs.smi'):
    with open(filename, 'w') as f:
        for smiles in generated_smiles:
            f.write(f"{smiles}\n")
    print(f"Generated analogs written to {filename}")

def evaluate_molecules(smiles_list, reference_smiles):
    valid_count = 0
    lipinski_count = 0
    novelty_count = 0
    similarities = []
    
    ref_mol = Chem.MolFromSmiles(reference_smiles)
    ref_mol.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(ref_mol)  # Initialize ring info
    Chem.AssignStereochemistry(ref_mol)
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    ref_fp = mfpgen.GetFingerprint(ref_mol)
    
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            valid_count += 1
            
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)  # Initialize ring info
            Chem.AssignStereochemistry(mol)
            # Lipinski's Rule of 5
            mw = Descriptors.ExactMolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd = Descriptors.NumHDonors(mol)
            hba = Descriptors.NumHAcceptors(mol)
            
            if mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10:
                lipinski_count += 1
            
            # Tanimoto similarity
            mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
            fp = mfpgen.GetFingerprint(mol)
            similarity = DataStructs.TanimotoSimilarity(ref_fp, fp)
            similarities.append(similarity)

            # Ensure molecular novelty
            finetune_smi = load_smiles_from_smi(FINETUNE_PATH)
            pretrain_smi = load_smiles_from_smi(PRETRAIN_PATH) 

            if (smiles not in finetune_smi) and (smiles not in pretrain_smi):
                novelty_count += 1

    
    return {
        'valid_ratio': valid_count/len(smiles_list),
        'lipinski_ratio': lipinski_count/len(smiles_list),
        'avg_similarity': np.mean(similarities),
        'novel_molecules': novelty_count/len(smiles_list)
    }

def load_smiles_from_smi(file_path):
    """Load SMILES strings from .smi file"""
    smiles_list = []
    with open(file_path, 'r') as f:
        for line in f:
            # Remove whitespace and newline characters
            smiles = line.strip()
            if smiles:  # Check if line is not empty
                smiles_list.append(smiles)
    return smiles_list

def generate_analogs(model, seed_smiles, mol_gen, n_samples=1000, temperature=1.0):
    model.eval()
    mol = Chem.MolFromSmiles(seed_smiles)

    if mol is None:
        return set()
    
    mol.UpdatePropertyCache(strict=False)
    Chem.GetSymmSSSR(mol)  # Initialize ring info
    Chem.AssignStereochemistry(mol)

    # Generate Fingerprint
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    fp = mfpgen.GetFingerprint(mol)
    arr = np.zeros((2048,))
    DataStructs.ConvertToNumpyArray(fp, arr)
    seed_fp = torch.FloatTensor(arr).to(device)
    
    valid_smiles = set()
    with torch.no_grad():
        while len(valid_smiles) < n_samples:
            mu, log_var = model.encode(seed_fp.unsqueeze(0))
            z = reparameterize_with_temperature(mu, log_var, temperature)
            decoded = model.decode(z)
            
            # Use decoded fingerprint to generate molecule
            mol = mol_gen.generate_molecule_from_latent(decoded)  
            # print(f"Generated mol in generate_analogs: {mol}")          
            if mol:
                mol.UpdatePropertyCache(strict=False)
                Chem.GetSymmSSSR(mol)  # Initialize ring info
                Chem.AssignStereochemistry(mol)
                generated_smiles = Chem.MolToSmiles(mol)
                if generated_smiles and validate_and_sanitize_molecule(generated_smiles):
                    atoms = list(range(mol.GetNumAtoms()))
                    np.random.shuffle(atoms)
                    random_smiles = Chem.MolToSmiles(mol, canonical=False, isomericSmiles=True, rootedAtAtom=atoms[0])
                    valid_smiles.add(random_smiles)
            print(f"Valid Smiles Set: {valid_smiles}")
            print(f"Generated {len(valid_smiles)} valid molecules")
    
    return valid_smiles


def reparameterize_with_temperature(mu, log_var, temperature=1.0):
    """Sample from latent space with temperature control"""
    std = torch.exp(0.5 * log_var) * temperature
    eps = torch.randn_like(std)
    return mu + eps * std

def smiles_to_sequence(smiles, vocab=None):
    """Convert SMILES to numerical sequence using global vocabulary"""
    if vocab is None:
        # Create vocabulary from SMILES string
        unique_chars = set(smiles)
        vocab = {c: i for i, c in enumerate(['<PAD>'] + sorted(list(unique_chars)))}
    return [vocab.get(c, vocab['<PAD>']) for c in smiles]

def sequence_to_smiles(sequence, vocab):
    """Convert numerical sequence back to SMILES using global vocabulary"""
    inv_vocab = {v: k for k, v in vocab.items()}
    try:
        # Filter out padding tokens
        valid_indices = [idx for idx in sequence if idx != vocab['<PAD>']]
        smiles = ''.join([inv_vocab[idx.item()] for idx in valid_indices])
        return smiles
    except:
        return None


def get_vocabulary():
    """Create comprehensive vocabulary for SMILES encoding"""
    # Common organic atoms
    common_atoms = ['C', 'N', 'O', 'S', 'F', 'H', 'P', 'Cl', 'Br', 'I']
    # Less common but important atoms
    rare_atoms = ['Si', 'B', 'Se', 'K', 'Na', 'Li', 'Al', 'Fe']
    # Special characters for bonds and structure
    special_chars = ['(', ')', '[', ']', '=', '#', '@', '+', '-', '/', '\\', '.', ':', '~']
    # Numbers for ring closures and multipliers
    numbers = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '0']
    # Stereochemistry indicators
    stereo = ['@H', '@@', '@@@', '//', '\\\\']
    # Charge and multiplicity markers
    charges = ['+', '++', '+++', '-', '--', '---']
    # Special tokens
    special_tokens = ['<PAD>', '<START>', '<END>', '<UNK>']
    # Combine all tokens
    all_tokens = (special_tokens + common_atoms + rare_atoms + 
                 special_chars + numbers + stereo + charges)
    
    # Create vocabulary dictionary with indices
    vocab = {token: idx for idx, token in enumerate(all_tokens)}
    
    return vocab


def validate_and_sanitize_molecule(smiles):
    """Validate and sanitize generated molecule"""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(mol)  # Initialize ring info
        Chem.SanitizeMol(mol)
        return mol
    except:
        return None
    

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize RNN-VAE model
    model = MolecularRNNVAE(
        input_dim=2048,
        hidden_dim=512,
        latent_dim=256,
        rnn_hidden_dim=256
    ).to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    
    # Pretrain on diverse molecules
    # pretrain_data = load_smiles_from_smi(PRETRAIN_PATH)
    # pretrain_dataset = MoleculeDataset(pretrain_data)
    # pretrain_loader = DataLoader(pretrain_dataset, batch_size=32, shuffle=True)
    
    # CHANGE EPOCH VALUES FOR PRETRAINING AND FINETUNING

    # print("Starting pretraining...")
    # train_rnn_vae(model, pretrain_loader, optimizer, device, epochs=5)
    
    # # # Finetune on G12C inhibitors
    # finetune_data = load_smiles_from_smi(FINETUNE_PATH)
    # finetune_dataset = MoleculeDataset(finetune_data)
    # finetune_loader = DataLoader(finetune_dataset, batch_size=32, shuffle=True)
    
    # print("Starting finetuning...")
    # train_rnn_vae(model, finetune_loader, optimizer, device, epochs=10)
    
    # pickle.dump(model, open("trained_model", 'wb'))
    model = pickle.load(open("trained_model", 'rb'))
    # Generate and evaluate analogs with multiple temperature values
    mol_gen = RNNMoleculeGenerator(model=model, radius=3, fp_size=2048)
    all_generated_smiles = set()
    for temp in [0.8, 1.0, 1.2]:
        print(f"Generating molecules with temperature {temp}...")
        generated_batch = generate_analogs(model, ADAGRASIB_SMILES, mol_gen, 
                                        n_samples=333, temperature=temp)
        all_generated_smiles.update(generated_batch)
    
    # Write results
    write_analogs_to_file(all_generated_smiles)
    results = evaluate_molecules(all_generated_smiles, ADAGRASIB_SMILES)
    
    # Print comprehensive results
    print("\nGeneration Results:")
    print(f"Total molecules generated: {len(all_generated_smiles)}")
    print(f"Valid molecules: {results['valid_ratio']*100:.2f}%")
    print(f"Lipinski compliant: {results['lipinski_ratio']*100:.2f}%")
    print(f"Average Tanimoto similarity: {results['avg_similarity']:.3f}")
    print(f"Novel Molecules: {results['novel_molecules']*100:.2f}%")
