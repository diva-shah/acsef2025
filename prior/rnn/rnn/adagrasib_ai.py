import itertools
from rdkit import Chem
import random
from rdkit.Chem import AllChem, DataStructs, MACCSkeys, Descriptors
import numpy as np
import requests

class MoleculeOptimizer:
    def __init__(self, adagrasib_smiles):
        self.parent_smiles = adagrasib_smiles
        self.parent_mol = Chem.MolFromSmiles(adagrasib_smiles)
        self.core_scaffold = self.get_core_scaffold(self.parent_mol)
        self.modification_rules = self.define_chemical_rules()
        
    def define_chemical_rules(self):
        """Define chemical modification rules based on medicinal chemistry knowledge"""
        return {
            'warhead_variations': {
                'probability': 0.8,
                'patterns': ['*C(=O)C=C', '*C(=O)C(=C)F', '*C(=O)C(=C)Cl', '*C(=O)C(=C)Br', '*C(=O)C(=C)CF3', '*C(=O)C#C'],
                'required': True
            },
            'core_scaffold': {
                'probability': 0.9,
                'pattern': self.core_scaffold,
                'required': True
            },
            'functional_groups': {
                'probability': 0.7,
                'max_modifications': 3,
                'required': False
            },
            'add_fragments': {
                'probability': 0.6,
                'patterns': ['*C(F)(F)F', '*OMe', '*CN', '*F', '*Cl', '*S(=O)(=O)N', 
                            '*N1CCOCC1', '*N1CCNCC1', '*c1ccncc1', '*C1CC1'],
                'max_additions': 2,
                'required': False
            },
            'adjust_stereochemistry': {
                'probability': 0.5,
                'centers': ['C@', 'C@@'],
                'preserve_activity': True,
                'required': False
            },
            'modify_bond': {
                'probability': 0.4,
                'allowed_changes': {
                    'single_to_double': True,
                    'double_to_single': True,
                    'aromatic_to_single': True
                },
                'preserve_rings': True,
                'required': False
            }
        }


    def make_analogs(self, num_analogs=1):
        """Generate analogs using simulated annealing with uncertainty"""
        analogs = []
        seen_fingerprints = set()
        temperature = 1.0
        
        # while len(analogs) < num_analogs:
        for _ in range(num_analogs):
            current_mol = Chem.Mol(self.parent_mol)
            modifications_applied = []
            
            for operation in self.modification_rules.keys():
                # operation = self.select_operation_with_uncertainty(current_mol)
                new_mol = self.apply_operation(current_mol, operation)
                new_smiles = Chem.MolToSmiles(new_mol)
                print(new_smiles)
                new_mol.UpdatePropertyCache(strict=False)
                Chem.SanitizeMol(new_mol)
                if new_mol and self.accept_modification(current_mol, new_mol, temperature):
                    current_mol = new_mol
                    modifications_applied.append(operation)
            
            fp = AllChem.GetMorganFingerprintAsBitVect(current_mol, 2, 2048)
            fp_str = DataStructs.BitVectToFPSText(fp)
            
            if fp_str not in seen_fingerprints:
                seen_fingerprints.add(fp_str)
                smiles = Chem.MolToSmiles(current_mol)
                if self.is_valid_molecule(smiles) and self.is_smiles_novel(smiles):
                    analogs.append({
                        'smiles': smiles,
                        'modifications': modifications_applied,
                        'similarity': self.calculate_similarity_morgan(current_mol, self.parent_mol)
                    })
            
            temperature *= 0.95

        return sorted(analogs, key=lambda x: x['similarity'], reverse=True)

    def select_operation_with_uncertainty(self, mol):
        """Select modification operation based on current molecular state"""
        operation_scores = {}
        
        for operation in ['modify_functional_groups', 'substitute_atom', 'modify_bond', 'adjust_stereochemistry','add_acrylamide_warhead', 'add_fragment']:
            base_score = self.modification_rules.get(operation, {}).get('probability', 0.5)
            uncertainty_penalty = self.calculate_modification_uncertainty(mol, operation)
            novelty_bonus = 1 - self.calculate_similarity_morgan(mol, self.parent_mol)
            
            operation_scores[operation] = base_score * (1 + novelty_bonus - uncertainty_penalty)
        
        return max(operation_scores.items(), key=lambda x: x[1])[0]

    def calculate_modification_uncertainty(self, mol, modification):
        """Calculate uncertainty score for proposed modification"""
        uncertainty_scores = {
            'structural_stability': self.assess_structure_stability(mol),
            'synthetic_feasibility': self.estimate_synthetic_feasibility(mol),
            'novelty_score': 1 - self.calculate_similarity_morgan(mol, self.parent_mol)
        }

        # Modification-specific adjustments
        modification_weights = {
            'modify_functional_groups': {'structural_stability': 0.4, 'synthetic_feasibility': 0.4, 'novelty_score': 0.2},
            'substitute_atom': {'structural_stability': 0.3, 'synthetic_feasibility': 0.5, 'novelty_score': 0.2},
            'modify_bond': {'structural_stability': 0.5, 'synthetic_feasibility': 0.3, 'novelty_score': 0.2},
            'adjust_stereochemistry': {'structural_stability': 0.6, 'synthetic_feasibility': 0.2, 'novelty_score': 0.2},
            'add_fragment': {'structural_stability': 0.3, 'synthetic_feasibility': 0.4, 'novelty_score': 0.3},
            'add_acrylamide_warhead': {'structural_stability': 0.2, 'synthetic_feasibility': 0.5, 'novelty_score': 0.3}
        }

        # Get weights for the modification type
        weights = modification_weights.get(modification, {'structural_stability': 0.33, 
                                                        'synthetic_feasibility': 0.33, 
                                                        'novelty_score': 0.34})

        # Weighted average of uncertainty scores
        weighted_uncertainty = sum(
            weights[key] * value for key, value in uncertainty_scores.items()
        )
        
        return weighted_uncertainty

    def accept_modification(self, current_mol, new_mol, temperature):
        """Accept/reject modification using Bayesian uncertainty"""
        current_score = self.calculate_modification_uncertainty(current_mol, None)
        new_score = self.calculate_modification_uncertainty(new_mol, None)
        
        if new_score > current_score:
            return True
        
        acceptance_probability = np.exp((new_score - current_score) / temperature)
        return random.random() < acceptance_probability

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
        
    def get_core_scaffold(self, mol):
        """Extract essential pharmacophoric elements while allowing structural flexibility"""
        # Define multiple possible core patterns with varying flexibility
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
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
        
        index = random.randint(0, len(core_patterns))
        return core_patterns[index]  
        
    def apply_operation(self, mol, operation):
        """Apply selected operation while maintaining chemical validity"""
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(mol)

            if operation == 'substitute_atom':
                new_mol = self.substitute_atom(mol)
            elif operation == 'add_fragment':
                new_mol = self.add_fragment(mol)
            elif operation == 'modify_bond':
                new_mol = self.modify_bond(mol)
            elif operation == 'adjust_stereochemistry':
                new_mol = self.adjust_stereochemistry(mol)
            elif operation == 'modify_functional_groups':
                new_mol = self.modify_functional_groups(mol)
            elif operation == 'add_acrylamide_warhead':
                new_mol = self.add_acrylamide_warhead(mol)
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
                    if not self.check_valence(combo):
                        continue
                    if combo is None:
                        continue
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
    def assess_structure_stability(self, mol):
        """Assess structural stability of molecule"""
        if mol is None:
            return 0.0
            
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(mol)
            
            stability_scores = {
                'ring_stability': self._check_ring_stability(mol),
                'bond_stability': self._check_bond_stability(mol),
                'atom_valence': self._check_atom_valence(mol),
                'strain': self._check_molecular_strain(mol)
            }
            
            return np.mean(list(stability_scores.values()))
        except:
            return 0.0

    def _check_ring_stability(self, mol):
        """Check stability of ring systems"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        ring_info = mol.GetRingInfo()
        ring_sizes = [len(ring) for ring in ring_info.AtomRings()]
        
        if not ring_sizes:
            return 1.0
            
        # Penalize unstable ring sizes
        unstable_sizes = [3, 7, 8, 9]
        stable_count = sum(1 for size in ring_sizes if size not in unstable_sizes)
        return stable_count / len(ring_sizes)

    def _check_bond_stability(self, mol):
        """Check stability of bond configurations"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        unstable_count = 0
        total_bonds = mol.GetNumBonds()
        
        for bond in mol.GetBonds():
            if bond.GetBondType() == Chem.BondType.DOUBLE:
                if bond.IsInRing():
                    unstable_count += 0.5
            elif bond.GetBondType() == Chem.BondType.TRIPLE:
                unstable_count += 1
                
        return max(0, 1 - (unstable_count / total_bonds))

    def _check_atom_valence(self, mol):
        """Check validity of atom valences"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        valid_count = 0
        for atom in mol.GetAtoms():
            atom.UpdatePropertyCache(strict=False)
            if atom.GetImplicitValence() >= 0:
                valid_count += 1
                
        return valid_count / mol.GetNumAtoms()

    def _check_molecular_strain(self, mol):
        """Estimate molecular strain"""
        try:
            # Check for highly strained systems
            mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(mol)
            ring_info = mol.GetRingInfo()
            if ring_info.NumRings() > 4:
                return 0.5
            
            # Check for bridged systems
            if any(len(ring) < 6 for ring in ring_info.AtomRings()):
                return 0.7
                
            return 1.0
        except:
            return 0.0

    def estimate_synthetic_feasibility(self, mol):
        """Estimate synthetic accessibility of molecule"""
        if mol is None:
            return 0.0
            
        try:
            feasibility_scores = {
                'complexity': self._assess_complexity(mol),
                'symmetry': self._assess_symmetry(mol),
                'functional_groups': self._assess_functional_groups(mol),
                'ring_complexity': self._assess_ring_complexity(mol)
            }
            
            return np.mean(list(feasibility_scores.values()))
        except:
            return 0.0

    def _assess_complexity(self, mol):
        """Assess molecular complexity"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        num_atoms = mol.GetNumAtoms()
        num_bonds = mol.GetNumBonds()
        num_rings = mol.GetRingInfo().NumRings()
        
        complexity_score = 1.0 - (num_atoms + num_bonds + 3*num_rings) / 100
        return max(0, min(1, complexity_score))

    def _assess_symmetry(self, mol):
        """Assess molecular symmetry"""
        try:
            # More symmetric molecules are generally easier to synthesize
            mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(mol)
            symmetry_classes = len(set(Chem.CanonicalRankAtoms(mol)))
            return symmetry_classes / mol.GetNumAtoms()
        except:
            return 0.5

    def _assess_functional_groups(self, mol):
        """Assess synthetic accessibility of functional groups"""
        difficult_groups = [
            'C(=O)C(=C)F',  # acrylamide warhead
            'B(O)O',        # boronic acid
            'P(=O)(O)O',    # phosphonic acid
            'S(=O)(=O)O'    # sulfonic acid
        ]
        
        penalty = 0
        for group in difficult_groups:
            pattern = Chem.MolFromSmarts(group)
            if pattern and mol.HasSubstructMatch(pattern):
                penalty += 0.2
                
        return max(0, 1 - penalty)

    def _assess_ring_complexity(self, mol):
        """Assess synthetic accessibility of ring systems"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        ring_info = mol.GetRingInfo()
        if ring_info.NumRings() == 0:
            return 1.0
            
        # Penalize complex ring systems
        spiro_penalty = 0.3 if any(len(ring) > 7 for ring in ring_info.AtomRings()) else 0
        fused_penalty = 0.2 * (ring_info.NumRings() - 1)
        
        return max(0, 1 - (spiro_penalty + fused_penalty))

    def add_acrylamide_warhead(self, mol):
        """Add acrylamide warhead or variations forcefully to molecule"""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        
        warhead_variations = {
            'classic': '*C(=O)C=C',
            'fluorinated': '*C(=O)C(=C)F', 
            'chlorinated': '*C(=O)C(=C)Cl',
            'brominated': '*C(=O)C(=C)Br',
            'trifluoro': '*C(=O)C(=C)CF3',
            'alkyne': '*C(=O)C#C'
        }
        for name, p in warhead_variations:
            pattern = Chem.MolFromSmarts(p)
            if mol.HasSubstructMatch(pattern):
                return mol
        # Try to find suitable attachment point
        for atom in mol.GetAtoms():
            atom.UpdatePropertyCache(strict=False)
            if atom.GetDegree() < atom.GetImplicitValence():
                # Try each warhead variation
                for warhead_type, warhead_smiles in warhead_variations.items():
                    try:
                        warhead = Chem.MolFromSmiles(warhead_smiles)
                        if warhead:
                            combo = Chem.CombineMols(mol, warhead)
                            new_mol = Chem.AddHs(combo)
                            
                            if not self.check_valence(new_mol):
                                continue

                            if new_mol is None:
                                continue

                            Chem.SanitizeMol(new_mol)
                            # Verify warhead presence
                            if new_mol.HasSubstructMatch(Chem.MolFromSmarts('C(=O)C=C')):
                                return new_mol
                    except:
                        continue
        
        # If no attachment point found, replace existing group
        try:
            pattern = Chem.MolFromSmarts('[*]C(=O)[*]')
            if pattern and not mol.HasSubstructMatch(pattern):
                warhead = Chem.MolFromSmiles('C(=O)C(=C)F')
                new_mol = Chem.ReplaceSubstructs(mol, pattern, warhead)[0]
                Chem.SanitizeMol(new_mol)
                return new_mol
            return mol
        except:
            pass
            
        return mol
    
    def check_valence(self,mol):
        """Check if all atoms in the molecule satisfy valence constraints."""
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
        for atom in mol.GetAtoms():
            if atom.GetExplicitValence() > atom.GetTotalValence():
                return False
        return True

if __name__ == "__main__": 
    # C=C(F)C(=O)N1CCN(c2nc(OC[C@@H]3CCCN3C)nc3c2CCN(c2cccc4cccc(Cl)c24)C3)C[C@@H]1CC#N
    reference_smiles = "CN1CCC[C@H]1COC2=NC3=C(CCN(C3)C4=CC=CC5=C4C(=CC=C5)Cl)C(=N2)N6CCN([C@H](C6)CC#N)C(=O)C(=C)F"
    reference_mol = Chem.MolFromSmiles(reference_smiles)
    optimizer = MoleculeOptimizer(reference_smiles)
    analogs = optimizer.make_analogs()
    for analog in analogs:
        mol = Chem.MolFromSmiles(analog)
        maccs = optimizer.calculate_similarity_maccs(mol, reference_mol)
        morgan = optimizer.calculate_similarity_morgan(mol, reference_mol)
        print(f"Morgan: {morgan}; MACCS: {maccs}; {analog}")