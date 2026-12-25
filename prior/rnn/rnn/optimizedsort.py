import torch
import sys
import os
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator, DataStructs, MACCSkeys
from tqdm import tqdm

# sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../rnn-property/rnn')))
# from refiner import MoleculeOptimizer
from refiner_og_2 import MoleculeOptimizer
def lipinski_rule(mol):
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    h_donors = Descriptors.NumHDonors(mol)
    h_acceptors = Descriptors.NumHAcceptors(mol)
    return mw <= 500 and logp <= 5 and h_donors <= 5 and h_acceptors <= 10

def compute_tanimoto(smiles, reference_fp, morgan_generator):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        fp = morgan_generator.GetFingerprint(mol)
        tanimoto = DataStructs.TanimotoSimilarity(fp, reference_fp)
        return tanimoto
    except Exception:
        return None
    
def compute_tanimoto_2(mol1, mol2):
    if mol1 is None or mol2 is None:
            return 0.0
        
    mol1.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol1)

    mol2.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol2)
    
    maccs_sim = DataStructs.TanimotoSimilarity(
        MACCSkeys.GenMACCSKeys(mol1),
        MACCSkeys.GenMACCSKeys(mol2)
    )
    
    return maccs_sim

if __name__ == "__main__":

    input_file = "rnn/rnn/output/sampled_molecules/sampled_molecules-reinforced-finetuned.out"
    output_file_verbose = "rnn/rnn/output/references/organized_verbose_3.out"
    output_file = "rnn/rnn/output/references/organized_3.out"

    reference_smiles = "CN1CCC[C@H]1COC2=NC3=C(CCN(C3)C4=CC=CC5=C4C(=CC=C5)Cl)C(=N2)N6CCN([C@H](C6)CC#N)C(=O)C(=C)F"
    optimizer = MoleculeOptimizer(reference_smiles)

    highest_tanimoto = 0
    best_smiles = None
    lipinski_count = 0
    total_tanimoto = 0
    valid_smiles_count = 0
    optimized = {}

    with open(input_file, "r") as f:
        smiles_list = f.readlines()

    for smiles in tqdm(smiles_list):
        smiles = smiles.strip()
        bmol = Chem.MolFromSmiles(smiles)
        tanimoto = compute_tanimoto_2(bmol, Chem.MolFromSmiles(reference_smiles))
        # optimized_smiles, tanimoto = optimizer.optimize_molecule(smiles)
        optimized[smiles] = tanimoto
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue

        if lipinski_rule(mol):
            lipinski_count += 1

        total_tanimoto += tanimoto
        valid_smiles_count += 1
        if tanimoto > highest_tanimoto:
            highest_tanimoto = tanimoto
            best_smiles = smiles

    sorted_optimzed = sorted(optimized.items(), key=lambda x: x[1], reverse=True)
    with open(output_file_verbose, "w") as f:
        for smiles, tanimoto in sorted_optimzed:
            f.write(f"{tanimoto:.4f} -- {smiles}\n")
    with open(output_file, "w") as f:
        for smiles, tanimoto in sorted_optimzed:
            f.write(f"{smiles}\n") 

    avg_tanimoto = total_tanimoto / valid_smiles_count if valid_smiles_count > 0 else 0

    print(f"SMILES with the highest Tanimoto similarity: {best_smiles} (Similarity: {highest_tanimoto:.4f})")
    print(f"Number of SMILES that passed Lipinski's rule: {lipinski_count}")
    print(f"Average Tanimoto similarity of valid SMILES: {avg_tanimoto:.4f}")