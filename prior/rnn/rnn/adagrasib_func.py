from rdkit import Chem
from rdkit.Chem import AllChem, MACCSkeys, DataStructs
# import requests

def replace_functional_groups(smiles, replacement_map):
    """
    Replaces functional groups in the molecule based on the provided replacement map while preserving specified groups.
    
    Args:
        smiles (str): Input SMILES string of the molecule.
        replacement_map (dict): Dictionary mapping functional group SMARTS to a list of replacement groups.
        preserve_groups (list): List of SMARTS patterns for groups to preserve.

    Returns:
        list: List of SMILES strings for all valid combinations.
    """
    # Parse the input molecule
    print('1')
    mol = Chem.MolFromSmiles(smiles)
    mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol)
    if mol is None:
        raise ValueError("Invalid SMILES string provided.")
    # Verify that preserve groups exist in the molecule
    # for group in preserve_groups:
    #     group_mol = Chem.MolFromSmarts(group)
    #     group_mol.UpdatePropertyCache(strict=False)
    #     Chem.SanitizeMol(group_mol)
    #     if group_mol and not mol.HasSubstructMatch(group_mol):
    #         raise ValueError(f"Preserve group {group} not found in the molecule.")

    # Generate combinations for replacements
    results = set()  # Use a set to avoid duplicate SMILES
    def recursive_replace(current_mol, current_map):
        if not current_map:
            # If no replacements remain, add the current molecule to results
            print('2')
            current_mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(current_mol)

            current_smiles = Chem.MolToSmiles(current_mol)

            if is_valid_molecule(current_smiles):
                results.add(Chem.MolToSmiles(current_mol))
            # results.add(Chem.MolToSmiles(current_mol))
            return
        
        # Get the next group and replacements
        group, replacements = current_map.popitem()
        group_mol = Chem.MolFromSmarts(group)
        
        
        group_mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(group_mol)
        
        current_mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(current_mol)

        if not current_mol.HasSubstructMatch(group_mol):
            # Skip if the group doesn't exist in the molecule
            print('4')
            current_mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(current_mol)
            recursive_replace(current_mol, dict(current_map))
            return
        
        # Apply each replacement
        for replacement in replacements:
            # try:
                print('5')
                replacement_mol = Chem.MolFromSmarts(replacement)
                replacement_mol.UpdatePropertyCache(strict=False)
                Chem.SanitizeMol(replacement_mol)
                
                if current_mol is None or group_mol is None or replacement_mol is None:
                    raise ValueError("One or more input molecules are invalid.")

                if not group_mol or not replacement_mol:
                    raise ValueError("Invalid SMARTS patterns provided.")
                
                print('6')
                modified_mol = Chem.EditableMol(current_mol)
                modified_mol = AllChem.ReplaceSubstructs(
                    current_mol, group_mol, replacement_mol, replaceAll=True
                )[0]

                modified_mol = connect_fragments(modified_mol)
                print('7')
                Chem.Kekulize(modified_mol, clearAromaticFlags=True)
    
                # Reperceive aromaticity properly
                Chem.SetAromaticity(modified_mol, 
                    Chem.AromaticityModel.AROMATICITY_MDL)
                # modified_mol = connect_fragments(modified_mol)
                Chem.Kekulize(modified_mol, clearAromaticFlags=True)
                modified_mol.UpdatePropertyCache(strict=False)
                Chem.SanitizeMol(modified_mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_KEKULIZE)
                recursive_replace(modified_mol, dict(current_map))
            # except:
            #     continue

        # Proceed without replacing this group
        print('8')
        current_mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(current_mol)
        recursive_replace(current_mol, dict(current_map))

    mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol)
    recursive_replace(mol, dict(replacement_map))
    return list(results)

def is_valid_molecule(smiles):
    """Check if molecule is valid and has reasonable properties"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False    
    mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol)
    # Update property cache
    for atom in mol.GetAtoms():
        atom.UpdatePropertyCache(strict=False)

    mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol)
    return True

def is_smiles_novel(smiles):
    """Check if molecule exists in chemical databases"""
    try:
        # Query PubChem database

        # url = f'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{smiles}/cids/JSON'
        # response = requests.get(url)
        
        smiles_file = "rnn-property/rnn/dataset/pretrain_cleaned.smi"
        with open(smiles_file, "r") as f:
            smiles_list_pt = f.readlines()

        smiles_file = "rnn-property/rnn/dataset/finetune_cleaned.smi"
        with open(smiles_file, "r") as f:
            smiles_list_ft = f.readlines()
        if smiles not in smiles_list_pt and smiles not in smiles_list_ft:
            return True
        return False
    except:
        return False
    

def connect_fragments(mol):
    if mol is None:
        return None
    
    # Get SMILES representation
    smiles = Chem.MolToSmiles(mol)
    
    # If no disconnected fragments, return original molecule
    if '.' not in smiles:
        return mol
        
    # Connect fragments with single bonds
    fragments = smiles.split('.')
    print(f"FRAGMENTS: {fragments}")
    connected_smiles = fragments[0]
    for fragment in fragments[1:]:
        connected_smiles += '=' + fragment
        
    # Create new molecule from connected SMILES
    new_mol = Chem.MolFromSmiles(connected_smiles, sanitize=False)
    
    if new_mol is not None:
        try:
            Chem.SanitizeMol(new_mol)
            return new_mol
        except:
            return None
    return None


def calculate_similarity_maccs(mol1, mol2):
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

def calculate_similarity_morgan(mol1, mol2):
        if mol1 is None or mol2 is None:
            return 0.0
        
        mol1.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol1)

        mol2.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol2)
        # Multiple fingerprint types for better comparison
        morgan_sim = DataStructs.TanimotoSimilarity(
            AllChem.GetMorganFingerprintAsBitVect(mol1, 2, 2048),
            AllChem.GetMorganFingerprintAsBitVect(mol2, 2, 2048)
        )
        return morgan_sim

# Define groups to preserve 
# preserve_groups = ["C(=O)", "C(=C)F", "C#N", "c1ccc(Cl)cc1", "C(=O)C(=C)F"]

# Define replacement map for functional groups
# replacement_map = {
#     "[NX3;H2]": ["[NX3;H1]", "[NX3](C)(C)", "[NX3;H2][C]"],
#     "[OD2]([#6])[#6]": ["[SD2]([#6])[#6]", "[OD1][#6]", "[OD2]([#6])[F]"],
#     "[C]=[N]": ["[C]=[O]", "[C]=[S]", "[N]=[N]"],
#     "[NX3][C](=O)": ["[NX3][C](=S)", "[NX3][C](=O)[C]", "[OX2][C](=O)"],
#     "[C]#[N]": ["[C]#[C]", "[C](=O)N", "[C](F)(F)F"],
#     "c1ccccc1": ["c1cccnc1", "c1ccc(cc1)F", "C1CCCCC1"],
#     "c1ccccc1[Cl]": ["c1ccccc1[F]", "c1ccccc1[Br]", "c1ccccc1[CF3]"],
# }
replacement_map = {
    "[NX3;H2]": ["[NX3;H1]", "[NX3](C)(C)", "[NX3;H2][C]"],
    "[OD2]([#6])[#6]": ["[SD2]([#6])[#6]", "[OD1][#6]"],
    "[C]=[N]": ["[C]=[O]", "[C]=[S]", "[N]=[N]"],
    "[NX3][C](=O)": ["[NX3][C](=S)", "[NX3][C](=O)[C]", "[OX2][C](=O)"],
    "[C]#[N]": ["[C]#[C]", "[C](=O)N"],
    "c1ccccc1": ["c1cccnc1", "C1CCCCC1"],
    "c1ccccc1[Cl]": ["c1ccccc1[Br]"]
}


# Input SMILES
smiles = "CN1CCC[C@H]1COC2=NC3=C(CCN(C3)C4=CC=CC5=C4C(=CC=C5)Cl)C(=N2)N6CCN([C@H](C6)CC#N)C(=O)C(=C)F"
reference_mol = Chem.MolFromSmiles(smiles)

# Generate replacements
try:
    modified_smiles_list = replace_functional_groups(smiles, replacement_map)
    print(f"Generated {len(modified_smiles_list)} unique combinations.")
    for idx, modified_smiles in enumerate(modified_smiles_list, start=1):
        print(f"{idx}: {modified_smiles}")
except ValueError as e:
    print(f"Error: {e}")

mol1 = Chem.MolFromSmiles("C=C(F)C(=O)N1CCN(c2nc(OC[C@@H]3CCCN3C)nc3c2CCN(c2cccc4cccc(Cl)c24)C3)C[C@@H]1CC(F)(F)F")

print(calculate_similarity_maccs(mol1, reference_mol))
print(calculate_similarity_morgan(mol1, reference_mol))