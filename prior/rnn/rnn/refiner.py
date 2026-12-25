from rdkit import Chem
import random
from rdkit.Chem import AllChem, DataStructs, MACCSkeys
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, MACCSkeys, Descriptors
import random
import numpy as np
import requests

class MoleculeOptimizer:
    def __init__(self, target_smiles, min_similarity=0.6):
        self.target_mol = Chem.MolFromSmiles(target_smiles)
        self.min_similarity = min_similarity
        self.operations = {
            'substitute_atom': self.substitute_atom,
            'add_fragment': self.add_fragment,
            'modify_bond': self.modify_bond,
            'adjust_stereochemistry': self.adjust_stereochemistry,
            'modify_ring': self.modify_ring,
            'add_acrylamide_warhead': self.add_acrylamide_warhead,
            'modify_functional_groups': self.modify_functional_groups
        }
        
    def optimize_molecule(self, input_smiles, max_iterations=15):
        current_mol = Chem.MolFromSmiles(input_smiles)
        best_mol = current_mol
        best_similarity = self.calculate_similarity(current_mol, self.target_mol)
        
        for iteration in range(max_iterations):
            # Update Temperature
            temperature = max(0.01, 1.0 - iteration/max_iterations)

            # Select and apply operation
            operation = self.select_operation(current_mol, self.target_mol)
            # print(f"Operation: {operation}")
            if operation is None:
                continue
            new_mol = self.apply_operation(current_mol, operation, self.target_mol)
            new_mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(new_mol)
            new_smiles = Chem.MolToSmiles(new_mol)
            valid = self.is_valid_molecule(new_smiles)
            novel = self.is_smiles_novel(new_smiles)
            # while not novel:
            #     new_mol = self.make_unique(current_mol)
                # print(f"WHILE LOOP NEW MOL: {new_mol}")
            new_similarity = self.calculate_similarity(new_mol, self.target_mol)
            if new_mol is None or not valid or not novel:
                # print(f"NEW MOL: {new_mol}; NEW SMILES: {new_smiles}; NEW SIMILARITY: {new_similarity}; VALID: {valid}; NOVEL: {novel}")
                continue
                
            # Calculate new similarity
            new_similarity = self.calculate_similarity(new_mol, self.target_mol)
            # print(f"New SMILES: {new_smiles} (Similarity: {new_similarity:.4f})")
            # Accept only if improvement
            # if self.accept_modification(new_similarity, best_similarity, temperature):
            current_mol = new_mol
            if new_similarity > best_similarity:
                best_mol = new_mol
                best_similarity = new_similarity
                    
            # Early stopping if similarity is high enough
            if best_similarity >= 0.9:
                break
                
        return Chem.MolToSmiles(best_mol), best_similarity
    def accept_modification(self, new_similarity, best_similarity, temperature):
        if new_similarity > best_similarity:
            return True
        probability = np.exp((new_similarity - best_similarity) / temperature)
        return random.random() < probability
    
    def select_operation(self, mol, target_mol):
        """Strategically select modification operation based on detailed structural analysis"""
        if mol is None:
            return None
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)

        
        # Analyze structural differences
        mol_props = self.analyze_structure(mol)
        target_props = self.analyze_structure(target_mol)
        
        # Calculate structural priorities
        priorities = self.calculate_structural_priorities(mol, target_mol, mol_props, target_props)
        
        # Select operations based on priorities
        valid_ops = []
        weights = []
        
        valid_ops.extend(['substitute_atom', 'modify_bond'])
        weights.extend([0.3, 0.3])

        # Core structure modifications
        if priorities['core_difference'] > 0.3:
            valid_ops.extend(['modify_ring', 'substitute_atom'])
            weights.extend([priorities['core_difference']] * 2)
        
        # Functional group handling
        if priorities['missing_functionalities'] > 0:
            valid_ops.extend(['add_fragment', 'modify_functional_groups'])
            weights.extend([0.8, 0.6])  # Prioritize adding missing groups
            
        # Stereochemistry optimization
        if priorities['stereo_mismatch']:
            valid_ops.append('adjust_stereochemistry')
            weights.append(0.7 if priorities['stereo_critical'] else 0.3)
        
        # Warhead consideration
        if priorities['needs_warhead']:
            valid_ops.append('add_acrylamide_warhead')
            weights.append(0.9)  # High priority for warhead
        
        # Bond order optimization
        if priorities['bond_mismatch']:
            valid_ops.append('modify_bond')
            weights.append(0.4)
        
        # Normalize weights
        if valid_ops:
            weights = np.array(weights) / sum(weights)
            return np.random.choice(valid_ops, p=weights)
        
        # Fallback to default operations
        return self.get_default_operation(mol)

    def calculate_structural_priorities(self, mol, target_mol, mol_props, target_props):
        """Calculate priorities for different structural modifications"""
        priorities = {
            'core_difference': 0.0,
            'missing_functionalities': 0,
            'stereo_mismatch': False,
            'stereo_critical': False,
            'needs_warhead': False,
            'bond_mismatch': False
        }
        
        # Analyze core structure
        mol.UpdatePropertyCache(strict=False)
        target_mol.UpdatePropertyCache(strict=False)

        Chem.SanitizeMol(mol)
        Chem.SanitizeMol(target_mol)

        # mol.GetRingInfo().initialize()
        # target_mol.GetRingInfo().initialize()

        Chem.GetSymmSSSR(mol)
        Chem.GetSymmSSSR(target_mol)

        mol_rings = mol.GetRingInfo().AtomRings()
        target_rings = target_mol.GetRingInfo().AtomRings()
        priorities['core_difference'] = abs(len(mol_rings) - len(target_rings)) / max(len(target_rings), 1)
        
        # Analyze functional groups
        mol_groups = set(mol_props.get('functional_groups', []))
        target_groups = set(target_props.get('functional_groups', []))
        priorities['missing_functionalities'] = len(target_groups - mol_groups)
        
        # Analyze stereochemistry
        mol_stereo = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
        target_stereo = Chem.FindMolChiralCenters(target_mol, includeUnassigned=True)
        priorities['stereo_mismatch'] = len(mol_stereo) != len(target_stereo)
        priorities['stereo_critical'] = any(center[1] != '?' for center in target_stereo)
        
        # Check warhead need
        target_smiles = Chem.MolToSmiles(target_mol)
        priorities['needs_warhead'] = 'C(=O)C=C' in target_smiles and 'C(=O)C=C' not in Chem.MolToSmiles(mol)
        
        # Analyze bond orders
        mol_bonds = set(bond.GetBondType() for bond in mol.GetBonds())
        target_bonds = set(bond.GetBondType() for bond in target_mol.GetBonds())
        priorities['bond_mismatch'] = mol_bonds != target_bonds
        
        return priorities

    def get_default_operation(self, mol):
        """Fallback operation selection"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)

        if len(mol.GetAtoms()) > 3:
            return 'substitute_atom'

        for atom in mol.GetAtoms():
            atom.UpdatePropertyCache(strict=False)
        if any(atom.GetDegree() < atom.GetImplicitValence() for atom in mol.GetAtoms()):
            return 'add_fragment'
        return 'modify_bond'

    def analyze_structure(self, mol):
        """Analyze molecular structure for operation selection"""
        props = {
            'atom_diff': 0.0,
            'missing_groups': False,
            'ring_diff': 0,
            'stereo_diff': 0
        }
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        # mol.GetRingInfo().initialize()
        Chem.GetSymmSSSR(mol)

        # Analyze atom composition
        atom_dict = {}
        for atom in mol.GetAtoms():
            symbol = atom.GetSymbol()
            atom_dict[symbol] = atom_dict.get(symbol, 0) + 1
        props['atom_dict'] = atom_dict
        
        # Analyze functional groups
        target_groups = {
            'amide': '[NX3][CX3](=[OX1])',
            'acrylamide': '[NX3][CX3](=[OX1])[CX3]=[CX2]',
            'trifluoro': '[CX4]([FX1])([FX1])[FX1]',
            'nitrile': '[NX1]#[CX2]',
            'halogen': '[F,Cl,Br,I]',
            'ether': '[OX2]([CX4])[CX4]',
            'amine': '[NX3;H2,H1;!$(NC=O)]',
            'aromatic': 'c1ccccc1',
            'heterocycle': '[r5,r6]'
        }
        mol_groups = []
        for name, smarts in target_groups.items():
            pattern = Chem.MolFromSmarts(smarts)
            if pattern is not None and mol.HasSubstructMatch(pattern):
                mol_groups.append(name)
            props['missing_groups'] = len(target_groups) != len(mol_groups)
        
        # Analyze rings
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        # mol.GetRingInfo().initialize()
        Chem.GetSymmSSSR(mol)
        props['ring_diff'] = len(mol.GetRingInfo().AtomRings())
        
        # Analyze stereochemistry
        props['stereo_diff'] = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
        
        return props

    def calculate_operation_weights(self, valid_ops, mol_props, target_props):
        """Calculate weights for each operation based on structural analysis"""
        weights = []
        total_diff = sum(abs(mol_props[k] - target_props[k]) for k in mol_props if isinstance(mol_props[k], (int, float)))
        
        for op in valid_ops:
            if op == 'substitute_atom':
                weight = mol_props['atom_diff'] / total_diff if total_diff > 0 else 1
            elif op in ['add_fragment', 'modify_functional_groups']:
                weight = 0.3 if mol_props['missing_groups'] else 0.1
            elif op == 'modify_ring':
                weight = mol_props['ring_diff'] / total_diff if total_diff > 0 else 1
            elif op == 'adjust_stereochemistry':
                weight = mol_props['stereo_diff'] / total_diff if total_diff > 0 else 1
            else:
                weight = 0.1
            weights.append(weight)
        
        # Normalize weights
        weights = np.array(weights) / sum(weights)
        return weights

    def calculate_similarity(self, mol1, mol2):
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
    
    def calculate_property_similarity(self, mol1, mol2):
        mol1.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol1)

        mol2.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol2)
        props1 = self.calculate_properties(mol1)
        props2 = self.calculate_properties(mol2)
        
        if not props1 or not props2:
            return 0.0
            
        differences = []
        for key in props1:
            if key in props2:
                diff = abs(props1[key] - props2[key]) / max(abs(props1[key]), abs(props2[key]), 1)
                differences.append(1 - min(diff, 1))
                
        return np.mean(differences) if differences else 0.0

    def calculate_properties(self, mol):
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(mol)
            return {
                'mw': Descriptors.ExactMolWt(mol),
                'polararea': Descriptors.TPSA(mol),
                'complexity': Descriptors.BertzCT(mol),
                'xlogp': Descriptors.MolLogP(mol),
                'heavycnt': Descriptors.HeavyAtomCount(mol),
                'hbonddonor': Descriptors.NumHDonors(mol),
                'hbondacc': Descriptors.NumHAcceptors(mol),
                'rotbonds': Descriptors.NumRotatableBonds(mol),
                'exactmass': Descriptors.ExactMolWt(mol),
                'monoisotopicmass': Descriptors.ExactMolWt(mol),
                'charge': Chem.GetFormalCharge(mol),
                'covalentunitcnt': len(Chem.GetMolFrags(mol)),
                'isotopeatomcnt': sum(1 for atom in mol.GetAtoms() if atom.GetIsotope() != 0),
                'totalatomstereocnt': Chem.rdMolDescriptors.CalcNumAtomStereoCenters(mol),
                'definedatomstereocnt': Chem.rdMolDescriptors.CalcNumAtomStereoCenters(mol),
                'undefinedatomstereocnt': (Chem.rdMolDescriptors.CalcNumAtomStereoCenters(mol) - 
                                        Chem.rdMolDescriptors.CalcNumAtomStereoCenters(mol)),
                'totalbondstereocnt': sum(1 for bond in mol.GetBonds() if bond.GetStereo() != Chem.rdchem.BondStereo.STEREONONE),
                'definedbondstereocnt': sum(1 for bond in mol.GetBonds() if bond.GetStereo() in 
                                        [Chem.rdchem.BondStereo.STEREOE, Chem.rdchem.BondStereo.STEREOZ]),
                'undefinedbondstereocnt': sum(1 for bond in mol.GetBonds() if bond.GetStereo() == Chem.rdchem.BondStereo.STEREOANY)
            }
        except:
            return None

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
                
            # if self.calculate_similarity(new_mol, target_mol) < self.calculate_similarity(mol, target_mol):
            #     return mol
            new_mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(new_mol)  # Clean up molecule
            return new_mol
        except:
            return mol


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
            'Se': ['S', 'O', 'Te'],
            'Si': ['C', 'Ge', 'B']
        }
        
        for atom in atoms:
            symbol = atom.GetSymbol()
            atom.UpdatePropertyCache(strict=False)
            current_valence = atom.GetTotalValence()
            if symbol in replacements:
                for new_atom in replacements[symbol]:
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
                        'Te': 6,
                        'Si': 4,
                        'Ge': 4,
                        'Al': 3,
                        'Sb': 5,
                        'CN': 1,
                        'CF3': 1,
                        'OH': 1,
                        'NH2': 1
                    }.get(new_atom, 4)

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
            # print("SUCCESS")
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
                    # print("SUCCESS")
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
        # print("SUCCESS")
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
            # print(f"ADJUST STEREO ATOM: {atom}; CURRENT CHIRALITY: {current_chirality}")
            # if current_chirality == 'R':
            atom.InvertChirality()
        
        return mol

    def modify_ring(self, mol):
        """Modify ring sizes and types"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        # mol.GetRingInfo().initialize()
        Chem.GetSymmSSSR(mol)
        Chem.KekulizeIfPossible(mol, clearAromaticFlags=True)
        rings = mol.GetRingInfo().AtomRings()
        if not rings:
            return mol
            
        editable_mol = Chem.EditableMol(mol)
        ring = random.choice(rings)
        
        # Expand or contract ring
        if len(ring) == 6:  # Convert 6-membered to 5-membered
            editable_mol.RemoveBond(ring[0], ring[5])
        elif len(ring) == 5:  # Convert 5-membered to 6-membered
            editable_mol.AddBond(ring[0], ring[4], Chem.BondType.SINGLE)
        # print("SUCCESS")
        return editable_mol.GetMol()

    def add_acrylamide_warhead(self, mol):
        """Add acrylamide warhead for cysteine targeting"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        editable_mol = Chem.EditableMol(mol)
        atoms = editable_mol.GetAtoms()
        
        # Find suitable attachment points
        for atom in atoms:
            atom.updatePropertyCache(strict=False)
            if atom.GetDegree() < atom.GetImplicitValence():
                # Add acrylamide warhead
                warhead = Chem.MolFromSmiles('*C(=O)C=C')
                combo = Chem.CombineMols(mol, warhead)
                # print("SUCCESS")
                return Chem.AddHs(combo)
        return mol

    def modify_functional_groups(self, mol):
        """Strategic functional group modifications"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        modifications = {
            'C(=O)O': ['C(=O)N', 'CN', 'C(=O)NH2'],
            'C(F)(F)F': ['CCl', 'CBr', 'CF'],
            'OC': ['NC', 'SC', 'O[CH3]'],
            'C(=O)N': ['C(=O)NC=C', 'S(=O)(=O)N'],
            'CN': ['C(=O)N', 'CS', 'CF'],
            '[OH]': ['F', 'Cl', 'NH2'],
            'c1ccccc1': ['c1ccncc1', 'c1cnccc1', 'c1ccnnc1']
        }
        
        for old_group, new_groups in modifications.items():
            pattern = Chem.MolFromSmarts(old_group)
            if pattern and mol.HasSubstructMatch(pattern):
                new_group = random.choice(new_groups)
                new_pattern = Chem.MolFromSmarts(new_group)
                if new_pattern:
                    # print("SUCCESS")
                    mol = Chem.ReplaceSubstructs(mol, pattern, new_pattern)[0]
        return mol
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
        
    def make_unique(self, mol):
        """Quick modifications to make molecule unique while maintaining drug-likeness"""
        operations = [
            # Bioisostere replacements
            ('substitute_atom', {'old': 'C', 'new': ['N', 'O', 'S']}),
            ('substitute_atom', {'old': 'O', 'new': ['S', 'NH']}),
            ('substitute_atom', {'old': 'F', 'new': ['Cl', 'Br']}),
            
            # Add medicinal chemistry fragments
            ('add_fragment', {'fragment': '*C(F)(F)F'}),  # Trifluoromethyl
            ('add_fragment', {'fragment': '*OMe'}),       # Methoxy
            ('add_fragment', {'fragment': '*CN'}),        # Methylamine
            ('add_fragment', {'fragment': '*S(=O)(=O)N'}), # Sulfonamide
            
            # Ring modifications
            ('add_fragment', {'fragment': '*c1cnccc1'}),  # Pyridine
            ('add_fragment', {'fragment': '*N1CCOCC1'}),  # Morpholine
            ('add_fragment', {'fragment': '*C1CC1'}),     # Cyclopropyl
            
            # Bond order changes
            ('modify_bond', {'type': 'single_to_double'}),
            ('modify_bond', {'type': 'double_to_single'}),
            
            # Functional group transformations
            ('modify_functional_groups', {'old': 'C(=O)O', 'new': ['C(=O)NH2', 'C(=O)N(C)C']}),
            ('modify_functional_groups', {'old': 'CN', 'new': ['C(=O)N', 'CS', 'CF']}),
            ('modify_functional_groups', {'old': '[OH]', 'new': ['F', 'NH2', 'SH']})
        ]
        
        # Try operations in random order
        random.shuffle(operations)
        
        for operation, params in operations:
            new_mol = self.apply_quick_modification(mol, operation, params)
            # print(f"MAKE UNIQUE NEW MOL: {new_mol}")

            if new_mol is None:
                continue
                
            new_smiles = Chem.MolToSmiles(new_mol)
            # print(f"MAKE UNIQUE NEW SMILES: {new_smiles}")
            if self.is_smiles_novel(new_smiles) and self.is_valid_molecule(new_smiles):
                # Check if modification maintains drug-likeness
                # if self.check_drug_likeness(new_mol):
                return new_mol
        
        return mol

    def check_drug_likeness(self, mol):
        """Check if molecule maintains drug-like properties"""
        try:
            mw = Descriptors.ExactMolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd = Descriptors.NumHDonors(mol)
            hba = Descriptors.NumHAcceptors(mol)
            tpsa = Descriptors.TPSA(mol)
            rotatable = Descriptors.NumRotatableBonds(mol)
            
            return (150 < mw < 500 and
                    -2 < logp < 5 and
                    hbd <= 5 and
                    hba <= 10 and
                    tpsa < 140 and
                    rotatable <= 10)
        except:
            return False


    def apply_quick_modification(self, mol, operation, params):
        """Apply quick modifications to make molecule unique"""
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(mol)
            
            if operation == 'add_fragment':
                editable_mol = Chem.EditableMol(mol)
                for atom in mol.GetAtoms():
                    atom.UpdatePropertyCache(strict=False)
                    if atom.GetDegree() < atom.GetImplicitValence():
                        fragment = Chem.MolFromSmiles(params['fragment'])
                        if fragment:
                            combo = Chem.CombineMols(mol, fragment)
                            new_mol = Chem.AddHs(combo)
                            if self.is_valid_molecule(Chem.MolToSmiles(new_mol)):
                                return new_mol
                            
            elif operation == 'modify_bond':
                editable_mol = Chem.EditableMol(mol)
                for bond in mol.GetBonds():
                    if bond.GetBondType() == Chem.BondType.SINGLE:
                        begin_atom = bond.GetBeginAtom()
                        end_atom = bond.GetEndAtom()
                        begin_atom.UpdatePropertyCache(strict=False)
                        end_atom.UpdatePropertyCache(strict=False)
                        if begin_atom.GetImplicitValence() >= 2 and end_atom.GetImplicitValence() >= 2:
                            editable_mol.RemoveBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
                            editable_mol.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), 
                                            Chem.BondType.DOUBLE)
                            new_mol = editable_mol.GetMol()
                            if self.is_valid_molecule(Chem.MolToSmiles(new_mol)):
                                return new_mol
                            
            elif operation == 'substitute_atom':
                editable_mol = Chem.EditableMol(mol)
                max_valence = {
                    'O': 2, 'N': 3, 'C': 4, 'S': 6,
                    'F': 1, 'Cl': 1, 'Br': 1, 'P': 5
                }
                for atom in mol.GetAtoms():
                    if atom.GetSymbol() == params['old']:
                        atom.UpdatePropertyCache(strict=False)
                        current_valence = atom.GetTotalValence()
                        if current_valence <= max_valence.get(params['new'], 4):
                            idx = atom.GetIdx()
                            editable_mol.ReplaceAtom(idx, Chem.Atom(params['new']))
                            new_mol = editable_mol.GetMol()
                            if self.is_valid_molecule(Chem.MolToSmiles(new_mol)):
                                return new_mol
                                
            elif operation == 'modify_functional_groups':
                pattern = Chem.MolFromSmarts(params['old'])
                new_pattern = Chem.MolFromSmarts(params['new'])
                if pattern and new_pattern and mol.HasSubstructMatch(pattern):
                    try:
                        new_mol = Chem.ReplaceSubstructs(mol, pattern, new_pattern)[0]
                        Chem.SanitizeMol(new_mol)
                        if self.is_valid_molecule(Chem.MolToSmiles(new_mol)):
                            return new_mol
                    except:
                        return None
            # print("TRY NONE")
            return None
            
        except:
            # print("EXCEPT NONE")
            return None


if __name__ == "__main__":
    reference_smiles = "CN1CCC[C@H]1COC2=NC3=C(CCN(C3)C4=CC=CC5=C4C(=CC=C5)Cl)C(=N2)N6CCN([C@H](C6)CC#N)C(=O)C(=C)F"
    smiles_to_optimize = "CC(C)C1CN(C2=NC(C(C)C)=C3C(=C2C#N)CC(C)(C)OC3)CCN1C(=O)CC4=C(Cl)C=CC=C4Cl"
    optimized, score = MoleculeOptimizer(reference_smiles).optimize_molecule(smiles_to_optimize)
    print(f"Optimized SMILES: {optimized} (Similarity: {score:.4f})")