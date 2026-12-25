import itertools
from rdkit import Chem
import random
from rdkit.Chem import AllChem, DataStructs, MACCSkeys
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, MACCSkeys, Descriptors
import random
import numpy as np
import requests

class MoleculeOptimizer:
    def __init__(self, adagrasib_smiles):
        self.parent_smiles = adagrasib_smiles
        self.parent_mol = Chem.MolFromSmiles(adagrasib_smiles)
        self.core_scaffold = self.get_core_scaffold(self.parent_mol)
        self.operations = {
            'modify_functional_groups': self.modify_functional_groups,
            'substitute_atom': self.substitute_atom,
            'modify_bond': self.modify_bond,
            'adjust_stereochemistry': self.adjust_stereochemistry
        }

    def make_analogs(self, num_analogs=1):
        """Generate analogs through systematic combinations of operations"""
        parent_mol = Chem.MolFromSmiles(self.parent_smiles)
        parent_mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(parent_mol)
        
        base_operations = [
            'modify_functional_groups',
            'substitute_atom',
            'modify_bond',
            'adjust_stereochemistry',
            'add_fragment'
            'add_acrylamide_warhead'
        ]
        
        # Generate all possible combinations of operations
        operation_combinations = []
        for r in range(1, len(base_operations) + 1):
            combinations = list(itertools.combinations(base_operations, r))
            operation_combinations.extend(combinations)
        
        analogs = []
        seen_smiles = set()
        
        for operation_set in operation_combinations:
            current_mol = Chem.Mol(parent_mol)
            
            try:
                # Apply sequence of operations
                for operation in operation_set:
                    new_mol = self.apply_operation(current_mol, operation, parent_mol)
                    if new_mol is None:
                        continue
                        
                    similarity_maccs = self.calculate_similarity_maccs(new_mol, parent_mol)
                    similarity_morgan = self.calculate_similarity_morgan(new_mol, parent_mol)
                    # if similarity_morgan >= 0.6:
                    current_mol = new_mol
                    print(f"SMILES: {Chem.MolToSmiles(current_mol)}; MACCS: {similarity_maccs}; Morgan: {similarity_morgan}")
                
                final_smiles = Chem.MolToSmiles(current_mol)
                
                # Check validity, novelty, and uniqueness
                if (self.is_valid_molecule(final_smiles) and 
                    self.is_smiles_novel(final_smiles) and 
                    final_smiles not in seen_smiles):
                    
                    analogs.append({
                        'smiles': final_smiles,
                        'operations': operation_set,
                        'similarity_maccs': self.calculate_similarity_maccs(current_mol, parent_mol),
                        'similarity_morgan': self.calculate_similarity_morgan(current_mol, parent_mol)
                    })
                    seen_smiles.add(final_smiles)
                    
                    print(f"Operations: {operation_set}")
                    print(f"Similarity: {similarity_morgan:.3f}, {similarity_maccs:.3f}")
                    print(f"SMILES: {final_smiles}\n")
                
                if len(analogs) >= num_analogs:
                    break
                    
            except:
                continue
        
        # Sort by similarity
        analogs.sort(key=lambda x: x['similarity'], reverse=True)
        return analogs[:num_analogs]

    def apply_operation(self, mol, operation, target_mol):
        """Apply selected operation while maintaining chemical validity"""
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(mol)

            target_mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(target_mol)
            if operation == 'substitute_atom':
                new_mol = self.substitute_atom(mol)
            elif operation == 'add_fragment':
                new_mol = self.add_fragment(mol)
            elif operation == 'modify_bond':
                new_mol = self.modify_bond(mol)
            elif operation == 'adjust_stereochemistry':
                new_mol = self.adjust_stereochemistry(mol)
            else:
                return mol
            
            # Verify chemical validity and similarity improvement
            if new_mol is None:
                return mol
                
            new_mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(new_mol)  # Clean up molecule
            return new_mol
        except:
            return mol
    def get_core_scaffold(self, mol):
        """Extract essential pharmacophoric elements while allowing structural flexibility"""
        # Define multiple possible core patterns with varying flexibility
        core_patterns = [
            # Pattern 1: Most flexible core - maintains key connection points
            "[#6,#7]1[#6,#7][#6][#6]([#6,#7][#6,#7]1)[#6][#8,#7,#16][#6]2=[#7][#6]~[#6]~[#6][#7][#6]~2",
            
            # Pattern 2: Preserves bicyclic system with flexible substituents
            "[#6,#7]1[#6][#6][#6]([#6][#6]1)[#6][#8,#7][#6]2=[#7][#6]~[#6]~[#6]~[#6]~2",
            
            # Pattern 3: Maintains key binding regions with flexible linkers
            "[#6]1[#6][#6][#6]([#6][#6]1)[#6][#8][#6]2=[#7][#6]3=[#6]([#6][#6][#7])[#6](=[#7]2)[#7]"
        ]
        
        # Select pattern based on molecule size and complexity
        mol_size = len(mol.GetAtoms())
        if mol_size < 30:
            return core_patterns[0]  # More flexible for smaller molecules
        elif mol_size < 40:
            return core_patterns[1]  # Balanced flexibility
        else:
            return core_patterns[2]  # More rigid for larger molecules

    
    def modify_functional_groups(self, mol):
        """Strategic functional group modifications with expanded options"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        
        modifications = {
            'C(=O)C(=C)F': ['C(=O)C(=C)Cl', 'C(=O)C(=C)Br', 'C(=O)C#C', 'C(=O)C(=C)CF3'],  # Warhead variants
            'CC#N': ['CC(=O)N', 'CCS(=O)(=O)N', 'CC(F)(F)F', 'CC(=O)NH2', 'CCF'],  # Nitrile replacements
            'OC': ['NC', 'SC', 'O[CH3]', 'OCF3', 'OCCl'],  # Ether modifications
            'Cl': ['F', 'Br', 'CF3', 'OCF3', 'SF5'],  # Halogen exchanges
            'C(=O)O': ['C(=O)NH2', 'C(=O)NHCH3', 'C(=O)N(CH3)2', 'S(=O)(=O)NH2'],  # Acid modifications
            'CN': ['CF', 'CCl', 'CBr', 'C[Si](C)(C)C', 'CP(=O)(OH)2'],  # C-N bond modifications
            '[OH]': ['F', 'NH2', 'SH', 'SeH', 'PH2'],  # Hydroxyl replacements
            'c1ccccc1': ['c1ccncc1', 'c1cnccn1', 'c1cncnc1', 'C1CCCCC1'],  # Ring modifications
            'N(C)C': ['N(CF3)C', 'N(CCl)C', 'N(CO)C', 'N(CS)C'],  # N-alkyl modifications
            'S(=O)(=O)': ['P(=O)(O)', 'C(=O)C(=O)', 'B(O)O']  # Sulfonyl replacements
        }
        
        # Track applied modifications
        applied_mods = set()
        
        for old_group, new_groups in modifications.items():
            pattern = Chem.MolFromSmarts(old_group)
            if pattern and mol.HasSubstructMatch(pattern):
                # Filter out previously used modifications
                available_mods = [mod for mod in new_groups if mod not in applied_mods]
                if available_mods:
                    new_group = random.choice(available_mods)
                    new_pattern = Chem.MolFromSmarts(new_group)
                    if new_pattern:
                        mol = Chem.ReplaceSubstructs(mol, pattern, new_pattern)[0]
                        applied_mods.add(new_group)
        
        return mol

    def check_similarity(self, mol):
        """Ensure modified molecule maintains similarity to adagrasib"""
        similarity = DataStructs.TanimotoSimilarity(
            MACCSkeys.GenMACCSKeys(mol),
            MACCSkeys.GenMACCSKeys(self.parent_mol)
        )
        return similarity > 0.85  # Threshold for analog classification
    
    def is_valid_modification(self, mol):
        """Validate modified molecule"""
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(mol)
            
            # Check core scaffold preservation
            core_pattern = Chem.MolFromSmarts(self.core_scaffold)
            if not mol.HasSubstructMatch(core_pattern):
                return False
                
            # Check warhead presence
            warhead_pattern = Chem.MolFromSmarts('C(=O)C=C')
            if not mol.HasSubstructMatch(warhead_pattern):
                return False
                
            return self.check_similarity(mol)
        except:
            return False
        
    def is_valid_molecule(self, smiles):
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

    def is_smiles_novel(self, smiles):
        """Check if molecule exists in chemical databases"""
        try:
            # Query PubChem database

            url = f'https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/{smiles}/cids/JSON'
            response = requests.get(url)
            
            smiles_file = "rnn-property/rnn/dataset/pretrain_cleaned.smi"
            with open(smiles_file, "r") as f:
                smiles_list_pt = f.readlines()

            smiles_file = "rnn-property/rnn/dataset/finetune_cleaned.smi"
            with open(smiles_file, "r") as f:
                smiles_list_ft = f.readlines()
            if response.status_code == 200 and smiles not in smiles_list_pt and smiles not in smiles_list_ft:
                return True
            return False
        except:
            return False
    def substitute_atom(self, mol):
        """Replace atoms while maintaining valid chemistry"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        editable_mol = Chem.EditableMol(mol)
        atoms = mol.GetAtoms()
        
        # Common bioisostere replacements
        replacements = {
            'C': ['N', 'O', 'S', 'P', 'B'],
            'N': ['C', 'P', 'B'],
            'O': ['N', 'S', 'Se'],
            'S': ['O', 'Se', 'P'],
            'Cl': ['F', 'Br', 'I'],
            'F': ['Cl', 'Br', 'I'],
            'Br': ['F', 'Cl', 'I'],
            'I': ['F', 'Cl', 'Br'],
            'P': ['N', 'As', 'S'],
            'B': ['C', 'N', 'P'],
            'Se': ['S', 'O', 'Te']
        }
        
        for atom in atoms:
            symbol = atom.GetSymbol()
            atom.UpdatePropertyCache(strict=False)
            current_valence = atom.GetTotalValence()
            if symbol in replacements:
                new_atom = random.choice(replacements[symbol])
                max_valence = {
                    'O': 2,
                    'N': 3,
                    'C': 4,
                    'S': 6,
                    'F': 1,
                    'Cl': 1,
                    'Br': 1,
                    'I': 1,
                    'P': 5,
                    'B': 3,
                    'Se': 6,
                    'As': 5,
                    'Te': 6
                }.get(new_atom, 4)
            else:
                return mol
            if current_valence <= max_valence:
                idx = atom.GetIdx()
                new_atom = Chem.Atom(new_atom)
                editable_mol.ReplaceAtom(idx, new_atom)
                idx = atom.GetIdx()
                editable_mol.ReplaceAtom(idx, Chem.Atom(new_atom))
            else:
                return mol
        try:
            new_mol = editable_mol.GetMol()
            Chem.SanitizeMol(new_mol)
            return new_mol
        except:
            return mol
        

    def add_fragment(self, mol):
        """Add common medicinal chemistry fragments"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        fragments = {
            'amide': '*C(=O)N',
            'trifluoro': '*C(F)(F)F',
            'methoxy': '*OMe',
            'nitrile': '*CN',
            'fluoro': '*F',
            'chloro': '*Cl',
            'sulfonamide': '*S(=O)(=O)N',
            'morpholine': '*N1CCOCC1',
            'piperazine': '*N1CCNCC1',
            'pyridine': '*c1ccncc1',
            'cyclopropyl': '*C1CC1'
        }
        
        editable_mol = Chem.EditableMol(mol)
        atoms = editable_mol.GetAtoms()
        
        # Add fragment at valid position
        for atom in atoms:
            atom.UpdatePropertyCache(strict=False)
            if atom.GetDegree() < atom.GetImplicitValence():
                fragment_smiles = random.choice(list(fragments.values()))
                fragment = Chem.MolFromSmiles(fragment_smiles)
                if fragment:
                    combo = Chem.CombineMols(mol, fragment)
                    return Chem.AddHs(combo)
        
        return mol

    def modify_bond(self, mol):
        """Modify bond orders and types"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        editable_mol = Chem.EditableMol(mol)
        bonds = mol.GetBonds()
        
        for bond in bonds:
            # Only modify if chemically feasible
            if bond.GetBondType() == Chem.BondType.SINGLE:
                if self.can_form_double_bond(bond):
                    editable_mol.RemoveBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
                    editable_mol.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), 
                                    Chem.BondType.DOUBLE)
        
        return editable_mol.GetMol()
    
    def can_form_double_bond(self, bond):
        """Check if double bond formation is chemically valid"""
        begin_atom = bond.GetBeginAtom()
        end_atom = bond.GetEndAtom()

        begin_atom.UpdatePropertyCache(strict=False)
        end_atom.UpdatePropertyCache(strict=False)
        return (begin_atom.GetImplicitValence() >= 2 and 
                end_atom.GetImplicitValence() >= 2)
    
    def adjust_stereochemistry(self, mol):
        """Modify stereochemistry of chiral centers"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        Chem.AssignStereochemistry(mol, force=True)
        chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
        
        for atom_idx, current_chirality in chiral_centers:
            atom = mol.GetAtomWithIdx(atom_idx)
            if current_chirality == 'R':
                atom.InvertChirality()
        
        return mol
    
    def calculate_similarity_maccs(self, mol1, mol2):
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

    def calculate_similarity_morgan(self, mol1, mol2):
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



if __name__ == "__main__": 
    # C=C(F)C(=O)N1CCN(c2nc(OC[C@@H]3CCCN3C)nc3c2CCN(c2cccc4cccc(Cl)c24)C3)C[C@@H]1CC#N
    reference_smiles = "CN1CCC[C@H]1COC2=NC3=C(CCN(C3)C4=CC=CC5=C4C(=CC=C5)Cl)C(=N2)N6CCN([C@H](C6)CC#N)C(=O)C(=C)F"
    reference_mol = Chem.MolFromSmiles(reference_smiles)
    smiles_to_optimize = "CN1CCC[C@H]1COC2=NC3=C(CCN(C3)C4=CC=CC5=C4C(=CC=C5)Cl)C(=N2)N6CCN([C@H](C6)CC#N)C(=O)C(=C)F"
    optimizer = MoleculeOptimizer(reference_smiles)
    analogs = optimizer.make_analogs()
    for analog in analogs:
        mol = Chem.MolFromSmiles(analog)
        maccs = optimizer.calculate_similarity_maccs(mol, reference_mol)
        morgan = optimizer.calculate_similarity_morgan(mol, reference_mol)
        print(f"Morgan: {morgan}; MACCS: {maccs}; {analog}")