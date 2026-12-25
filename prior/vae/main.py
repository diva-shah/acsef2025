from vae_model import MolecularVAERL, MoleculeDataset, vae_rl_loss
from conversion import MoleculeGenerator
import torch
import torch.optim as optim
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, rdFingerprintGenerator
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader


# Constants
ADAGRASIB_SMILES = "CN1CCC[C@H]1COC2=NC3=C(CCN(C3)C4=CC=CC5=C4C(=CC=C5)Cl)C(=N2)N6CCN([C@H](C6)CC#N)C(=O)C(=C)F"
PRETRAIN_PATH = "vae/dataset/pretrain_cleaned.smi" 
FINETUNE_PATH = "vae/dataset/finetune_cleaned.smi"

def train_vae(model, train_loader, optimizer, device, epochs, mol_gen):
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, data in enumerate(train_loader):
            data = data.to(device)
            optimizer.zero_grad()
            recon_batch, mu, log_var, action, value = model(data)
            reward = mol_gen.calculate_reward(recon_batch, mol_gen.generate_fingerprint(ADAGRASIB_SMILES))
            loss = vae_rl_loss(recon_x=recon_batch, x=data, mu=mu, action=action, value=value, log_var=log_var, reward=reward)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f'Epoch {epoch}: Average loss = {total_loss/len(train_loader.dataset):.4f}')

def generate_analogs(model, seed_smiles, mol_gen, n_samples=1000):
    model.eval()
    mol = Chem.MolFromSmiles(seed_smiles)
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    fp = mfpgen.GetFingerprint(mol)
    arr = np.zeros((2048,))
    DataStructs.ConvertToNumpyArray(fp, arr)
    seed_fp = torch.FloatTensor(arr).to(device)
    
    valid_smiles = set()
    with torch.no_grad():
        while len(valid_smiles) < n_samples:
            mu, log_var = model.encode(seed_fp.unsqueeze(0))
            z = model.reparameterize(mu, log_var)
            decoded = model.decode(z)
            
            # Convert decoded fingerprint to SMILES (implement your method)
            ref_smi = load_smiles_from_smi(FINETUNE_PATH)
            adagrasib_fp = mol_gen.generate_fingerprint(Chem.MolFromSmiles(ADAGRASIB_SMILES))
            generated_smiles = mol_gen.fp_to_smiles(decoded, reference_smiles=ref_smi, target_fp = adagrasib_fp)  # You need to implement this
            
            if generated_smiles is not None:
                mol = Chem.MolFromSmiles(generated_smiles)
                if mol is not None:
                    valid_smiles.add(generated_smiles)
    
    return valid_smiles

def evaluate_molecules(smiles_list, reference_smiles):
    valid_count = 0
    lipinski_count = 0
    novelty_count = 0
    similarities = []
    
    ref_mol = Chem.MolFromSmiles(reference_smiles)
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=2048)
    ref_fp = mfpgen.GetFingerprint(ref_mol)
    
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            valid_count += 1
            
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

def write_analogs_to_file(generated_smiles, filename='generated_analogs.smi'):
    with open(filename, 'w') as f:
        for smiles in generated_smiles:
            f.write(f"{smiles}\n")
    print(f"Generated analogs written to {filename}")

if __name__ == "__main__":
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Initialize model
    model = MolecularVAERL().to(device)
    optimizer = optim.Adam(model.parameters())

    mol_gen = MoleculeGenerator(radius=3, fp_size=2048)
    
    # Pretrain
    # pretrain_data = load_smiles_from_smi(PRETRAIN_PATH)
    # pretrain_dataset = MoleculeDataset(pretrain_data)
    # pretrain_loader = DataLoader(pretrain_dataset, batch_size=32, shuffle=True)
    # train_vae(model, pretrain_loader, optimizer, device, epochs=50)
    
    # # Finetune
    # finetune_data = load_smiles_from_smi(FINETUNE_PATH)
    # finetune_dataset = MoleculeDataset(finetune_data)
    # finetune_loader = DataLoader(finetune_dataset, batch_size=32, shuffle=True)
    # train_vae(model, finetune_loader, optimizer, device, epochs=20)
    
    # Generate and evaluate analogs
    generated_smiles = generate_analogs(model, ADAGRASIB_SMILES, mol_gen)
    write_analogs_to_file(generated_smiles=generated_smiles)
    results = evaluate_molecules(generated_smiles, ADAGRASIB_SMILES)
    
    print(f"Results:")
    print(f"Valid molecules: {results['valid_ratio']*100:.2f}%")
    print(f"Lipinski compliant: {results['lipinski_ratio']*100:.2f}%")
    print(f"Average Tanimoto similarity: {results['avg_similarity']:.3f}")
    print(f"Novel Molecules: {results['novel_molecules']*100:.3f}")
