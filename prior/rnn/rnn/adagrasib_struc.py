import rdkit
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import Draw
from rdkit.Chem import MACCSkeys
from rdkit.Chem import Descriptors, DataStructs
import random

class ScaffoldBasedGenerator:
    def __init__(self, base_scaffold, target_smiles):
        self.scaffold = Chem.MolFromSmarts(base_scaffold)
        self.target = Chem.MolFromSmiles(target_smiles)
        self.fragment_library = self._initialize_fragments()
        
    def _initialize_fragments(self):
        return {
            '[#8,#7,#16]': ['O', 'N', 'S', 'NH', 'NCH3'],
            '[#6,#7]': ['C', 'N', 'CH2', 'CH', 'NH'],
            '[#6]': ['CH2', 'CH3', 'CF3', 'CCl', 'CBr'],
            '[#7]': ['NH', 'N', 'NCH3', 'NC(=O)', 'NCCH3']
        }
    
    def get_scaffold(self, mol):
        """Extract the most effective scaffold pattern based on the passed molecule."""
        core_patterns = [
            "[#6,#7]1[#6,#7][#6][#6]([#6,#7][#6,#7]1)[#6][#8,#7,#16][#6]2=[#7][#6]~[#6]~[#6][#7][#6]~2",
            "[#6,#7]1[#6][#6][#6]([#6][#6]1)[#6][#8,#7][#6]2=[#7][#6]~[#6]~[#6]~[#6]~2",
            "[#6]1[#6][#6][#6]([#6][#6]1)[#6][#8][#6]2=[#7][#6]3=[#6]([#6][#6][#7])[#6](=[#7]2)[#7]",
            "[#7]1[#6][#6]([#6][#6]1)[#6][#8][#6]2=[#7][#6]3=[#6]([#6][#6][#7])[#6](=[#7]2)[#7]",
            "[#6,#7]1:[#6,#7]:[#6,#7]:[#6,#7]:[#6,#7]:1",  # General aromatic ring
            "[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]2:[#6]:[#6]:[#6]:[#6]:[#6]:2:1",  # Naphthalene-like
            "[#6]1:[#6]:[#6]:[#6]:[#6]2:[#6]([#8]):[#6]([#7]):[#6]:[#6]:2:1",  # Substituted naphthalene
            "[#7]1:[#6]:[#6]:[#6]:[#6]:[#6]2:[#6]:[#6]:[#6]:[#6]:[#7]:2:1",  # Quinoline-like
            "[#7]1:[#6]:[#6]:[#6]2:[#6]:[#6]:[#6]:[#6]:[#6]:2:[#6]:1",  # Isoquinoline-like
            "[#7]1:[#6]:[#6]:[#6]:[#6]:[#6]2:[#8]:[#6]:[#6]:[#6]:[#7]:2:1",  # Oxygen-substituted quinoline
            "[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]2:[#6]([#8]):[#6]([#6]):[#6]:[#6]:2:1",  # Benzofuran-like
            "[#6]1:[#6]:[#6]:[#6]:[#6]2:[#6]([#8]):[#6]:[#6]:[#6]:[#8]:2:1",  # Extended oxygen-substituted benzofuran
            "[#6]1:[#6]:[#6]:[#6]2:[#6]:[#6]:[#6]:[#6]:[#6]:2:[#6]3:[#6]:[#6]:[#6]:[#6]:[#6]:3:1",  # Phenanthrene-like
            "[#7]1:[#6]:[#6]:[#6]2:[#6]:[#6]:[#6]3:[#6]:[#6]:[#6]:[#6]:[#6]:3:[#6]:2:[#6]:1",  # Tricyclic quinoline-like
            "[#6]1:[#6]:[#6]:[#6]2:[#6]:[#6]:[#6]:[#6]:[#6]:2:[#6]3:[#8]:[#6]:[#6]:[#6]:[#6]:3:1",  # Oxygen-fused tricyclic system
        ]

        # Evaluate the molecule's features
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)

        # Feature extraction
        num_atoms = mol.GetNumAtoms()
        num_rings = mol.GetRingInfo().NumRings()
        mol_weight = Descriptors.MolWt(mol)
        aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
        
        # Scaffold selection based on molecular properties
        best_score = -1
        best_pattern = None

        for pattern in core_patterns:
            try:
                scaffold = Chem.MolFromSmarts(pattern)
                if mol.HasSubstructMatch(scaffold):
                    # Calculate effectiveness score based on matching features
                    match = mol.GetSubstructMatch(scaffold)
                    score = (
                        len(match) / num_atoms * 0.4 +  # Proportion of matching atoms
                        num_rings * 0.3 +               # Preference for multi-ring systems
                        aromatic_atoms / num_atoms * 0.3  # Aromaticity match
                    )

                    # Update the best pattern if the score is higher
                    if score > best_score:
                        best_score = score
                        best_pattern = pattern
            except:
                continue

        # Default to the first pattern if no match is found
        return best_pattern or core_patterns[0]

    
        
    def fill_scaffold(self):
        # Initial scaffold with wildcard bonds
        working_smiles = "[#6,#7]1[#6,#7][#6][#6]([#6,#7][#6,#7]1)[#6][#8,#7,#16][#6]2=[#7][#6]#[#6]#[#6][#7][#6]=2"
        
        # Bond replacement patterns
        bond_choices = ['', '=', '#']  # Empty string represents single bond
        
        # First replace atom wildcards
        for pattern, replacements in self.fragment_library.items():
            if pattern in working_smiles:
                working_smiles = working_smiles.replace(
                    pattern, 
                    random.choice(replacements)
                )
        
        # # Replace tilde bonds with appropriate choices
        # while '~' in working_smiles:
        #     # For aromatic systems, prefer single or double bonds
        #     if 'c' in working_smiles or 'n' in working_smiles:
        #         working_smiles = working_smiles.replace('~', random.choice(['', '=']), 1)
        #     else:
        #         # For aliphatic systems, allow all bond types
        #         working_smiles = working_smiles.replace('~', random.choice(bond_choices), 1)
        
        # try:
        #     # Validate the resulting SMILES
        #     mol = Chem.MolFromSmiles(working_smiles)
        #     if mol is not None:
        #         Chem.SanitizeMol(mol)
        #         return Chem.MolToSmiles(mol)
        # except:
        #     # If validation fails, return a simpler version with single bonds
        #     return working_smiles.replace('~', '')
        
        return working_smiles

    
    def generate_analog(self, num_attempts=10):
        best_analog = None
        best_similarity = 0
        
        for _ in range(num_attempts):
            try:
                filled_scaffold = self.fill_scaffold()
                mol = Chem.MolFromSmiles(filled_scaffold)
                
                if mol is None:
                    continue
                    
                # Calculate similarity
                target_fps = MACCSkeys.GenMACCSKeys(self.target)
                analog_fps = MACCSkeys.GenMACCSKeys(mol)
                similarity = DataStructs.TanimotoSimilarity(target_fps, analog_fps)
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_analog = mol
                    
            except Exception as e:
                continue
                
        return best_analog

def optimize_properties(mol):
    """Optimize drug-like properties"""
    params = {
        'MW': (300, 600),
        'LogP': (-0.4, 5.6),
        'TPSA': (20, 130),
        'RotBonds': (0, 10)
    }
    
    mw = Descriptors.ExactMolWt(mol)
    logp = Descriptors.MolLogP(mol)
    tpsa = Descriptors.TPSA(mol)
    rotbonds = Descriptors.NumRotatableBonds(mol)
    
    return all([
        params['MW'][0] <= mw <= params['MW'][1],
        params['LogP'][0] <= logp <= params['LogP'][1],
        params['TPSA'][0] <= tpsa <= params['TPSA'][1],
        params['RotBonds'][0] <= rotbonds <= params['RotBonds'][1]
    ])

if __name__ == "__main__":
    base_scaffold = "[#6,#7]1[#6,#7][#6][#6]([#6,#7][#6,#7]1)[#6][#8,#7,#16][#6]2=[#7][#6]~[#6]~[#6][#7][#6]~2"
    target = "CN1CCC[C@H]1COC2=NC3=C(CCN(C3)C4=CC=CC5=C4C(=CC=C5)Cl)C(=N2)N6CCN([C@H](C6)CC#N)C(=O)C(=C)F"
    
    generator = ScaffoldBasedGenerator(base_scaffold, target)
    analog = generator.generate_analog()
    
    if analog and optimize_properties(analog):
        print(Chem.MolToSmiles(analog))
