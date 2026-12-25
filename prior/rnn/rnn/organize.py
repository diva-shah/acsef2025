from tqdm import tqdm
from rdkit import Chem
from rdkit.Chem import DataStructs, Descriptors, rdFingerprintGenerator, MACCSkeys
def compute_tanimoto(mol1, mol2):
    if mol1 is None or mol2 is None:
            return 0.0
        
    mol1.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol1)

    mol2.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol2)
    # Multiple fingerprint types for better comparison
    # morgan_sim = DataStructs.TanimotoSimilarity(
    #     AllChem.GetMorganFingerprintAsBitVect(mol1, 2, 2048),
    #     AllChem.GetMorganFingerprintAsBitVect(mol2, 2, 2048)
    # )
    
    maccs_sim = DataStructs.TanimotoSimilarity(
        MACCSkeys.GenMACCSKeys(mol1),
        MACCSkeys.GenMACCSKeys(mol2)
    )
    
    # Property-based similarity
    # prop_sim = self.calculate_property_similarity(mol1, mol2)
    
    # Weighted combination
    return maccs_sim

if __name__ == "__main__":
    input_file = "rnn/rnn/output/final/final-optimized.out"
    output_file_plain = "rnn/rnn/output/final/final-optimized.out"
    output_file = "rnn/rnn/output/final/final-optimized_verbose.out"

    reference_smiles = "CN1CCC[C@H]1COC2=NC3=C(CCN(C3)C4=CC=CC5=C4C(=CC=C5)Cl)C(=N2)N6CCN([C@H](C6)CC#N)C(=O)C(=C)F"
    reference_mol = Chem.MolFromSmiles(reference_smiles)
    
    morgan_generator = rdFingerprintGenerator.GetMorganGenerator(radius=2)
    reference_fp = morgan_generator.GetFingerprint(reference_mol)

    smiles_similarity = {}

    with open(input_file, "r") as f:
        smiles_list = f.readlines()

    for smiles in tqdm(smiles_list):
        smiles = smiles.strip()
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue

        sim = compute_tanimoto(mol, reference_mol)
        smiles_similarity[smiles] = sim
        print(f"{smiles} -- {sim:.4f}")
    smiles_similarity = sorted(smiles_similarity.items(), key=lambda x: x[1], reverse=True)    
    smiles_list = list(smiles_similarity)
    with open(output_file, "w") as f:
        for smiles, sim in smiles_list:
            f.write(f"{sim:.4f} -- {smiles}\n")
    with open(output_file_plain, "w") as f:
        for smiles, sim in smiles_list:
            f.write(f"{smiles}\n")
