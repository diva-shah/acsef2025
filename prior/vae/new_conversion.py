"""conversion"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, rdFingerprintGenerator
import numpy as np
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split
from rdkit.Chem.EnumerateStereoisomers import EnumerateStereoisomers, StereoEnumerationOptions

class RNNMoleculeGenerator:
    def __init__(self, model, radius=3, fp_size=2048):
        self.model = model
        self.fp_generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
        self.generated_smiles = set()
        self.min_similarity = 0.4
        self.max_attempts = 100
        self.diversity_threshold = 0.3
        
        # Initialize pharmacophore patterns
        self.pharmacophore_patterns = {
            'h_donor': ['[OH]', '[NH]', '[NH2]'],
            'h_acceptor': ['[O]', '[N]', '[S]'],
            'aromatic': ['c1ccccc1', 'c1ccncc1', 'c1cncnc1'],
            'basic': ['[NH2]', '[NH]', '[N]'],
            'acidic': ['[OH]', '[COOH]', '[SO3H]']
        }
    
    def generate_fingerprint(self, mol):
        """Generate Morgan fingerprint for molecule"""
        if mol is None:
            return None
        return self.fp_generator.GetFingerprint(mol)

    def apply_property_modifications(self, mol, target_fp):
        """Apply property-guided modifications to molecule"""
        try:
            # Get current properties
            current_fp = self.generate_fingerprint(mol)
            diff_bits = self._get_different_bits(current_fp, target_fp)
            
            # Apply modifications based on property differences
            for bit_idx in diff_bits[:3]:  # Limit modifications
                mol.UpdatePropertyCache(strict=False)
                Chem.GetSymmSSSR(mol)  # Initialize ring info
                Chem.AssignStereochemistry(mol)
                mol = self._modify_based_on_bit(mol, bit_idx)
                if mol is None:
                    break
            return mol
        except:
            return None

    def get_fragments_from_fp(self, fp):
        """Extract molecular fragments from fingerprint"""
        fragments = []
        try:
            # Convert fingerprint to array
            fp_array = np.zeros((len(fp),))
            DataStructs.ConvertToNumpyArray(fp, fp_array)
            
            # Get common fragments
            fragment_smarts = [
                'c1ccccc1',  # benzene
                'C1CCCCC1',  # cyclohexane
                'c1ccncc1',  # pyridine
                'CN',        # methylamine
                'CC(=O)O'    # acetic acid
            ]
            
            # Select fragments based on fingerprint
            for i, smart in enumerate(fragment_smarts):
                if fp_array[i % len(fp_array)] > 0.5:
                    frag = Chem.MolFromSmarts(smart)
                    if frag:
                        fragments.append(frag)
            return fragments
        except:
            return []

    def join_fragments(self, frag1, frag2):
        """Join two molecular fragments"""
        try:
            combo = Chem.CombineMols(frag1, frag2)
            # Add bond between fragments
            editable_mol = Chem.EditableMol(combo)
            editable_mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(editable_mol)  # Initialize ring info
            Chem.AssignStereochemistry(editable_mol)
            editable_mol.AddBond(0, frag1.GetNumAtoms(), Chem.BondType.SINGLE)
            return editable_mol.GetMol()
        except:
            return None

    def get_base_scaffold(self, fp):
        """Get base scaffold for pharmacophore addition"""
        scaffolds = {
            'benzene': 'c1ccccc1',
            'pyridine': 'c1ccncc1',
            'cyclohexane': 'C1CCCCC1',
            'piperidine': 'C1CCNCC1'
        }
        
        # Select scaffold based on fingerprint pattern
        fp_array = np.zeros((len(fp),))
        DataStructs.ConvertToNumpyArray(fp, fp_array)
        idx = np.argmax(fp_array[:4])
        scaffold_smiles = list(scaffolds.values())[idx]
        return Chem.MolFromSmiles(scaffold_smiles)

    def add_pharmacophores(self, mol, fp):
        """Add pharmacophore groups to molecule"""
        if mol is None:
            return None
        mol.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(mol)  # Initialize ring info
        Chem.AssignStereochemistry(mol)
        pharmacophores = self.predict_pharmacophores(fp)
        for group, position in pharmacophores:
            mol = self._add_pharmacophore_group(mol, group, position)
            if mol is None:
                break
        return mol

    def predict_pharmacophores(self, fp):
        """Predict pharmacophore positions from fingerprint"""
        pharmacophores = []
        fp_array = np.zeros((len(fp),))
        DataStructs.ConvertToNumpyArray(fp, fp_array)
        
        for pattern_type, patterns in self.pharmacophore_patterns.items():
            if fp_array[hash(pattern_type) % len(fp_array)] > 0.5:
                position = np.random.randint(0, 3)
                pharmacophores.append((patterns[0], position))
        return pharmacophores

    def combine_scaffold_pharmacophores(self, scaffold, pharmacophores):
        """Combine scaffold with pharmacophore groups"""
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)  # Initialize ring info
            Chem.AssignStereochemistry(mol)
            mol = Chem.Mol(scaffold)
            for group, position in pharmacophores:
                mol = self._add_pharmacophore_group(mol, group, position)
                if mol is None:
                    break
            return mol
        except:
            return None

    def predict_modifications(self, mol, fp):
        """Predict molecular modifications"""
        modifications = []
        fp_array = np.zeros((len(fp),))
        DataStructs.ConvertToNumpyArray(fp, fp_array)
        
        # Predict modification types and positions
        for i in range(min(3, mol.GetNumAtoms())):
            if fp_array[i] > 0.5:
                mod_type = ['add', 'remove', 'modify'][i % 3]
                modifications.append((mod_type, i))
        return modifications

    def add_group(self, mol, position):
        """Add functional group at position"""
        try:
            editable_mol = Chem.EditableMol(mol)
            editable_mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)  # Initialize ring info
            Chem.AssignStereochemistry(mol)
            atom_idx = position % mol.GetNumAtoms()
            editable_mol.AddAtom(Chem.Atom(6))  # Add carbon
            editable_mol.AddBond(atom_idx, mol.GetNumAtoms(), Chem.BondType.SINGLE)
            return editable_mol.GetMol()
        except:
            return None

    def remove_group(self, mol, position):
        """Remove group at position"""
        try:
            editable_mol = Chem.EditableMol(mol)
            editable_mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(editable_mol)  # Initialize ring info
            Chem.AssignStereochemistry(editable_mol)
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)  # Initialize ring info
            Chem.AssignStereochemistry(mol)
            atom_idx = position % mol.GetNumAtoms()
            if mol.GetAtomWithIdx(atom_idx).GetDegree() == 1:
                editable_mol.RemoveAtom(atom_idx)
                return editable_mol.GetMol()
            return mol
        except:
            return None

    def modify_group(self, mol, position):
        """Modify group at position"""
        try:
            editable_mol = Chem.EditableMol(mol)
            editable_mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(editable_mol)  # Initialize ring info
            Chem.AssignStereochemistry(editable_mol)
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)  # Initialize ring info
            Chem.AssignStereochemistry(mol)
            atom_idx = position % mol.GetNumAtoms()
            atom = mol.GetAtomWithIdx(atom_idx)
            if atom.GetAtomicNum() == 6:  # If carbon
                new_atom = Chem.Atom(7)  # Change to nitrogen
                editable_mol.ReplaceAtom(atom_idx, new_atom)
            return editable_mol.GetMol()
        except:
            return None

    def _get_different_bits(self, fp1, fp2):
        """Helper function to find different bits between fingerprints"""
        diff_bits = []
        for i in range(fp1.GetNumBits()):
            if fp1.GetBit(i) != fp2.GetBit(i):
                diff_bits.append(i)
        return diff_bits

    def _modify_based_on_bit(self, mol, bit_idx):
        """Helper function to modify molecule based on bit difference"""
        try:
            editable_mol = Chem.EditableMol(mol)
            editable_mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(editable_mol)  # Initialize ring info
            Chem.AssignStereochemistry(editable_mol)
            atom_idx = bit_idx % mol.GetNumAtoms()
            atom = mol.GetAtomWithIdx(atom_idx)
            
            if atom.GetDegree() < 4:
                editable_mol.AddAtom(Chem.Atom(6))
                editable_mol.AddBond(atom_idx, mol.GetNumAtoms(), Chem.BondType.SINGLE)
            return editable_mol.GetMol()
        except:
            return None

    def _add_pharmacophore_group(self, mol, group, position):
        """Helper function to add pharmacophore group"""
        try:
            combo = Chem.CombineMols(mol, Chem.MolFromSmarts(group))
            editable_mol = Chem.EditableMol(combo)
            editable_mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(editable_mol)  # Initialize ring info
            Chem.AssignStereochemistry(editable_mol)
            editable_mol.AddBond(position % mol.GetNumAtoms(), mol.GetNumAtoms(), 
                                Chem.BondType.SINGLE)
            return editable_mol.GetMol()
        except:
            return None


    def generate_molecule_from_latent(self, z, temperature=1.0):
        # print("inside generate_molecule_from_latent")
        with torch.no_grad():
            for temp in [temperature * t for t in [0.8, 1.0, 1.2]]:
                z_temp = z * temp
                output = self.model.decode(z_temp)
                fp_array = output.cpu().numpy()
                bit_vec = self.convert_to_bitvector(fp_array)
                
                for _ in range(self.max_attempts):
                    mol = self.generate_from_fingerprint(bit_vec)
                    if mol and self.validate_molecule(mol):
                        print(f"mol generated from generate_molecule_from_latent: {mol}")
                        mol.UpdatePropertyCache(strict=False)
                        Chem.GetSymmSSSR(mol)  # Initialize ring info
                        Chem.AssignStereochemistry(mol)
                        smiles = Chem.MolToSmiles(mol)
                        if self.ensure_diversity(smiles):
                            return mol
        return None

    def convert_to_bitvector(self, fp_array):
        """Convert numpy array to RDKit bit vector"""
        if len(fp_array.shape) > 1:
            fp_array = fp_array.flatten()
        
        bit_vec = DataStructs.ExplicitBitVect(256)
        for i in range(min(len(fp_array), 256)):
            if fp_array[i] >= 0.5:
                bit_vec.SetBit(i)
        return bit_vec
    
    def unified_molecular_generation(self, fp):
        """Enhanced molecular generation combining multiple approaches"""
        try:
            # Initialize weights for different components
            weights = {
                'scaffold': 0.4,
                'fragment': 0.3,
                'pharmacophore': 0.2,
                'hybrid': 0.1
            }
            
            # Get base structure
            base_mol = self._get_base_structure(fp, weights)
            if base_mol is None:
                return None
                
            # Initialize properties
            base_mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(base_mol)
            Chem.AssignStereochemistry(base_mol)
            
            # Add structural complexity
            modified_mol = self._enhance_complexity(base_mol, fp)
            if modified_mol is None:
                return base_mol
                
            # Add pharmacophoric features
            enhanced_mol = self._add_key_features(modified_mol, fp)
            if enhanced_mol is None:
                return modified_mol
                
            # Final optimization
            return self.optimize_molecule(enhanced_mol, fp)
        except:
            return None

    def _get_base_structure(self, fp, weights):
        """Get optimal base structure using weighted approach"""
        try:
            # Try scaffold approach first
            scaffold = self.get_scaffold_from_fp(fp)
            if scaffold and np.random.random() < weights['scaffold']:
                return scaffold
                
            # Try fragment assembly
            fragments = self._get_hierarchical_fragments(fp)
            if len(fragments) >= 2 and np.random.random() < weights['fragment']:
                return self._build_hierarchical_molecule(fragments)
                
            # Default to base scaffold
            return self.get_base_scaffold(fp)
        except:
            return None

    def _enhance_complexity(self, mol, fp):
        """Add structural complexity to molecule"""
        try:
            # Add rings based on fingerprint
            mol = self._optimize_ring_systems(mol, fp)
            if mol is None:
                return None
                
            # Add connecting groups
            mol = self._add_connecting_groups(mol, fp)
            if mol is None:
                return None
                
            # Add branches
            return self._add_branching(mol, fp)
        except:
            return None

    def _add_key_features(self, mol, fp):
        """Add pharmacophoric and functional features"""
        try:
            # Predict and add pharmacophores
            pharmacophores = self.predict_pharmacophores(fp)
            mol = self.add_targeted_pharmacophores(mol, pharmacophores, fp)
            if mol is None:
                return None
                
            # Add functional groups
            mol = self._optimize_functional_groups(mol, fp)
            if mol is None:
                return None
                
            return mol
        except:
            return None

    def _add_branching(self, mol, fp):
        """Add branching patterns to molecule"""
        try:
            branching_patterns = {
                'alkyl': ['C', 'CC', 'CCC'],
                'functional': ['CO', 'CN', 'CF'],
                'cyclic': ['c1ccccc1', 'C1CCCC1']
            }
            
            modified_mol = Chem.Mol(mol)
            fp_array = np.zeros((len(fp),))
            DataStructs.ConvertToNumpyArray(fp, fp_array)
            
            for pattern_type, patterns in branching_patterns.items():
                if fp_array[hash(pattern_type) % len(fp_array)] > 0.5:
                    pattern = np.random.choice(patterns)
                    pattern_mol = Chem.MolFromSmarts(pattern)
                    if pattern_mol:
                        attach_points = self._get_attachment_points(modified_mol)
                        if attach_points:
                            modified_mol = self._connect_fragments(modified_mol, pattern_mol, attach_points[0])
            
            return modified_mol
        except:
            return None


    def generate_from_fingerprint(self, fp):
        """Generate molecule from fingerprint with enhanced validation"""
        try:
            # Try all approaches with proper error handling
            approaches = [
                self.unified_molecular_generation
            ]
            
            for approach in approaches:
                # Apply weighted probability for each approach
                mol = approach(fp)
                if mol:
                    # Validate and sanitize
                    mol.UpdatePropertyCache(strict=False)
                    Chem.GetSymmSSSR(mol)
                    Chem.AssignStereochemistry(mol)
                    Chem.SanitizeMol(mol, sanitizeOps=Chem.SANITIZE_ALL^Chem.SANITIZE_KEKULIZE)
                    
                    # Check validity
                    if self.validate_molecule(mol):
                        return mol
            
            # Fallback to basic scaffold if all approaches fail
            return self.get_base_scaffold(fp)
        except:
            return None

    def scaffold_based_generation(self, fp):
        """Enhanced scaffold-based generation with better error handling"""
        try:
            scaffold = self.get_scaffold_from_fp(fp)
            if scaffold is None:
                return None
                
            # Initialize properties
            scaffold.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(scaffold)
            Chem.AssignStereochemistry(scaffold)
            
            # Apply modifications with validation
            modified = self.apply_rnn_modifications(scaffold, fp)
            if modified is None:
                return scaffold
                
            # Optimize with fallback
            optimized = self.optimize_molecule(modified, fp)
            return optimized if optimized else modified
        except:
            return None

    def get_scaffold_from_fp(self, fp):
        """Get scaffold with enhanced robustness"""
        try:
            # Convert bit vector to array
            fp_array = np.zeros((len(fp),))
            DataStructs.ConvertToNumpyArray(fp, fp_array)
            
            # Enhanced scaffold selection
            scaffold_smarts = [
                'c1ccccc1',         # benzene
                'c1ccncc1',         # pyridine
                'C1CCCCC1',         # cyclohexane
                'c1ccccn1',         # pyridine
                'C1CCNCC1',         # piperidine
                'c1cccnc1',         # pyridine
                'C1CCOC1',          # tetrahydrofuran
                'c1cnccn1'          # pyrimidine
            ]
            
            # Get multiple significant bits
            significant_indices = np.where(fp_array > 0.5)[0]
            if len(significant_indices) == 0:
                return Chem.MolFromSmarts(scaffold_smarts[0])
                
            # Try multiple scaffolds
            for idx in significant_indices[:3]:
                scaffold_idx = idx % len(scaffold_smarts)
                mol = Chem.MolFromSmarts(scaffold_smarts[scaffold_idx])
                if mol:
                    mol.UpdatePropertyCache(strict=False)
                    Chem.GetSymmSSSR(mol)
                    Chem.AssignStereochemistry(mol)
                    return mol
                    
            return Chem.MolFromSmarts(scaffold_smarts[0])
        except:
            return None


    def optimize_molecule(self, mol, target_fp, max_iterations=10, similarity_threshold=0.7):
        """Optimize molecule to match target fingerprint properties with enhanced validation"""
        if mol is None:
            return None
            
        try:
            # Initialize properties
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)
            Chem.AssignStereochemistry(mol)
            
            # Calculate initial properties
            current_fp = self.generate_fingerprint(mol)
            best_similarity = DataStructs.TanimotoSimilarity(current_fp, target_fp)
            best_mol = Chem.Mol(mol)
            
            # Optimization iterations with different strategies
            for iteration in range(max_iterations):
                # Try different optimization strategies
                strategies = [
                    (self._optimize_functional_groups, 0.4),
                    (self._optimize_ring_systems, 0.3),
                    (self._optimize_chain_length, 0.2),
                    (self._optimize_stereochemistry, 0.1)
                ]
                
                for strategy, probability in strategies:
                    if np.random.random() < probability:
                        modified_mol = strategy(Chem.Mol(best_mol), target_fp)
                        if modified_mol is None:
                            continue
                            
                        # Validate and calculate similarity
                        if self._validate_optimization(modified_mol):
                            new_fp = self.generate_fingerprint(modified_mol)
                            new_similarity = DataStructs.TanimotoSimilarity(new_fp, target_fp)
                            
                            # Update if better
                            if new_similarity > best_similarity:
                                best_similarity = new_similarity
                                best_mol = Chem.Mol(modified_mol)
                                
                # Check convergence
                if best_similarity >= similarity_threshold:
                    break
                    
            return best_mol if self.validate_molecule(best_mol) else mol
            
        except Exception as e:
            return mol

    def _optimize_functional_groups(self, mol, target_fp):
        """Optimize functional groups based on fingerprint differences"""
        try:
            # Get target features
            target_features = self._extract_functional_features(target_fp)
            current_features = self._extract_functional_features(self.generate_fingerprint(mol))
            
            # Identify missing features
            missing_features = target_features - current_features
            extra_features = current_features - target_features
            
            modified_mol = Chem.Mol(mol)
            
            # Add missing groups
            for feature in missing_features:
                modified_mol = self._add_functional_group(modified_mol, feature)
                if modified_mol is None:
                    return None
                    
            # Remove extra groups
            for feature in extra_features:
                modified_mol = self._remove_functional_group(modified_mol, feature)
                if modified_mol is None:
                    return None
                    
            return modified_mol
        except:
            return None

    def _optimize_ring_systems(self, mol, target_fp):
        """Optimize ring systems based on fingerprint patterns"""
        try:
            # Analyze ring systems
            current_rings = Chem.GetSymmSSSR(mol)
            target_rings = self._predict_ring_count(target_fp)
            
            modified_mol = Chem.Mol(mol)
            
            if len(current_rings) < target_rings:
                # Add rings
                modified_mol = self._add_ring_system(modified_mol)
            elif len(current_rings) > target_rings:
                # Remove rings
                modified_mol = self._remove_ring_system(modified_mol)
                
            return modified_mol
        except:
            return None

    def _optimize_chain_length(self, mol, target_fp):
        """Optimize chain lengths based on fingerprint patterns"""
        try:
            # Predict optimal chain length
            target_length = self._predict_chain_length(target_fp)
            current_length = self._get_longest_chain(mol)
            
            modified_mol = Chem.Mol(mol)
            
            if current_length < target_length:
                modified_mol = self._extend_chain(modified_mol)
            elif current_length > target_length:
                modified_mol = self._shorten_chain(modified_mol)
                
            return modified_mol
        except:
            return None

    def _optimize_stereochemistry(self, mol, target_fp):
        """Optimize stereochemistry based on fingerprint patterns"""
        try:
            modified_mol = Chem.Mol(mol)
            
            # Enumerate possible stereoisomers
            isomers = list(EnumerateStereoisomers(modified_mol))
            
            # Find best matching isomer
            best_similarity = 0
            best_isomer = None
            
            for isomer in isomers:
                isomer_fp = self.generate_fingerprint(isomer)
                similarity = DataStructs.TanimotoSimilarity(isomer_fp, target_fp)
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_isomer = isomer
                    
            return best_isomer if best_isomer else modified_mol
        except:
            return None

    def _validate_optimization(self, mol):
        """Validate optimized molecule"""
        try:
            if mol is None:
                return False
                
            # Update properties
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)
            Chem.AssignStereochemistry(mol)
            
            # Check basic properties
            if not self._check_valence_states(mol):
                return False
            if not self._check_ring_connectivity(mol):
                return False
            if not self._check_atom_types(mol):
                return False
                
            return True
        except:
            return False

    def _extract_functional_features(self, fp):
        """Extract functional group features from fingerprint"""
        features = set()
        fp_array = np.zeros((len(fp),))
        DataStructs.ConvertToNumpyArray(fp, fp_array)
        
        # Map bits to functional groups
        feature_mapping = {
            'hydroxyl': [1, 2, 3],
            'amino': [4, 5, 6],
            'carbonyl': [7, 8, 9],
            'carboxyl': [10, 11, 12]
        }
        
        for feature, bits in feature_mapping.items():
            if any(fp_array[bit] > 0.5 for bit in bits):
                features.add(feature)
                
        return features

    def _predict_ring_count(self, fp):
        """Predict optimal number of rings from fingerprint"""
        fp_array = np.zeros((len(fp),))
        DataStructs.ConvertToNumpyArray(fp, fp_array)
        return max(1, int(np.sum(fp_array > 0.5) / 20))

    def _predict_chain_length(self, fp):
        """Predict optimal chain length from fingerprint"""
        fp_array = np.zeros((len(fp),))
        DataStructs.ConvertToNumpyArray(fp, fp_array)
        return max(2, int(np.sum(fp_array > 0.5) / 10))



    def fragment_based_generation(self, fp):
        """Enhanced fragment-based generation with hierarchical components"""
        try:
            # Get base fragments with hierarchy
            fragments = self._get_hierarchical_fragments(fp)
            if len(fragments) < 2:
                return None
                
            # Initialize properties for base fragments
            for frag in fragments:
                frag.UpdatePropertyCache(strict=False)
                Chem.GetSymmSSSR(frag)
                Chem.AssignStereochemistry(frag)
            
            # Build molecule hierarchically
            mol = self._build_hierarchical_molecule(fragments)
            if mol is None:
                return None
                
            # Add connecting groups
            mol = self._add_connecting_groups(mol, fp)
            if mol is None:
                return None
                
            return self.optimize_molecule(mol, fp)
        except:
            return None

    def _get_hierarchical_fragments(self, fp):
        """Get fragments organized in hierarchical structure"""
        fragments = []
        try:
            fp_array = np.zeros((len(fp),))
            DataStructs.ConvertToNumpyArray(fp, fp_array)
            
            # Hierarchical fragment templates
            fragment_hierarchy = {
                'core': [
                    'c1ccccc1',         # benzene
                    'C1CCCCC1',         # cyclohexane
                    'c1ccncc1',         # pyridine
                    'C1CCNCC1'          # piperidine
                ],
                'linkers': [
                    'CC(=O)N',          # amide
                    'CNC(=O)',          # reverse amide
                    'COC',              # ether
                    'CN'                # amine
                ],
                'substituents': [
                    'F', 'Cl', 'Br',    # halogens
                    'OC', 'NC',         # hydroxy, amino
                    'C(=O)O', 'CN'      # acid, nitrile
                ]
            }
            
            # Select fragments based on fingerprint patterns
            for category, templates in fragment_hierarchy.items():
                selected = self._select_fragments_from_category(templates, fp_array)
                fragments.extend(selected)
                
            return fragments
        except:
            return []

    def _build_hierarchical_molecule(self, fragments):
        """Build molecule hierarchically from fragments"""
        try:
            if not fragments:
                return None
                
            # Start with core fragment
            mol = fragments[0]
            
            # Add fragments hierarchically
            for i in range(1, len(fragments)):
                # Get attachment points
                attach_points = self._get_attachment_points(mol)
                if not attach_points:
                    continue
                    
                # Add fragment with proper connection
                mol = self._connect_fragments(mol, fragments[i], attach_points[0])
                if mol is None:
                    continue
                    
                # Update properties after each addition
                mol.UpdatePropertyCache(strict=False)
                Chem.GetSymmSSSR(mol)
                Chem.AssignStereochemistry(mol)
                
            return mol
        except:
            return None

    def _add_connecting_groups(self, mol, fp):
        """Add connecting groups between fragments"""
        try:
            connecting_groups = [
                ('C(=O)N', 0.3),    # amide
                ('COC', 0.2),       # ether
                ('CNC', 0.2),       # amine
                ('CC(=O)', 0.3)     # ketone
            ]
            
            modified_mol = Chem.Mol(mol)
            
            # Add connecting groups based on probability
            for group, prob in connecting_groups:
                if np.random.random() < prob:
                    group_mol = Chem.MolFromSmarts(group)
                    if group_mol:
                        modified_mol = self._insert_connecting_group(modified_mol, group_mol)
                        
            return modified_mol
        except:
            return None

    def _select_fragments_from_category(self, templates, fp_array):
        """Select fragments from category based on fingerprint"""
        selected = []
        for template in templates:
            if np.random.random() < 0.3:  # Probability threshold
                mol = Chem.MolFromSmarts(template)
                if mol:
                    selected.append(mol)
        return selected

    def _get_attachment_points(self, mol):
        """Get valid attachment points for fragment connection"""
        points = []
        for atom in mol.GetAtoms():
            if atom.GetDegree() < 3 and atom.GetSymbol() in ['C', 'N', 'O']:
                points.append(atom.GetIdx())
        return points

    def _connect_fragments(self, mol1, mol2, attach_point):
        """Connect two fragments at specified attachment point"""
        try:
            combo = Chem.CombineMols(mol1, mol2)
            editable_mol = Chem.EditableMol(combo)
            editable_mol.AddBond(attach_point, mol1.GetNumAtoms(), Chem.BondType.SINGLE)
            return editable_mol.GetMol()
        except:
            return None


    def pharmacophore_based_generation(self, fp):
        """Generate molecule using pharmacophore-based approach"""
        try:
            # Get base scaffold with initialization
            base_mol = self.get_base_scaffold(fp)
            if base_mol is None:
                return None
                
            # Initialize properties
            base_mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(base_mol)
            Chem.AssignStereochemistry(base_mol)
            
            # Add pharmacophores with validation
            pharmacophores = self.predict_pharmacophores(fp)
            modified = self.add_pharmacophores(base_mol, pharmacophores)
            if modified is None:
                return base_mol
                
            # Optimize final structure
            optimized = self.optimize_molecule(modified, fp)
            return optimized if optimized else modified
        except:
            return None

    def hybrid_generation(self, fp):
        """Generate molecule using hybrid approach combining scaffold and pharmacophores"""
        try:
            # Generate scaffold first
            scaffold = self.scaffold_based_generation(fp)
            if scaffold is None:
                return None
                
            # Initialize properties
            scaffold.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(scaffold)
            Chem.AssignStereochemistry(scaffold)
            
            # Add pharmacophores
            pharmacophores = self.predict_pharmacophores(fp)
            modified = self.add_targeted_pharmacophores(scaffold, pharmacophores, fp)
            if modified is None:
                return scaffold
                
            # Final optimization
            optimized = self.optimize_molecule(modified, fp)
            return optimized if optimized else modified
        except:
            return None

    def add_targeted_pharmacophores(self, mol, pharmacophores, fp):
        """Add pharmacophores with position targeting based on fingerprint"""
        try:
            modified_mol = Chem.Mol(mol)
            
            # Calculate optimal positions
            positions = self._calculate_attachment_positions(modified_mol, fp)
            
            for (group, _), position in zip(pharmacophores, positions):
                # Add group with property updates
                modified_mol = self._add_pharmacophore_group(modified_mol, group, position)
                if modified_mol is None:
                    break
                    
                # Update properties after each addition
                modified_mol.UpdatePropertyCache(strict=False)
                Chem.GetSymmSSSR(modified_mol)
                Chem.AssignStereochemistry(modified_mol)
                
            return modified_mol
        except:
            return None

    def _calculate_attachment_positions(self, mol, fp):
        """Calculate optimal positions for pharmacophore attachment"""
        try:
            positions = []
            fp_array = np.zeros((len(fp),))
            DataStructs.ConvertToNumpyArray(fp, fp_array)
            
            # Find significant bits for position targeting
            significant_indices = np.where(fp_array > 0.5)[0]
            
            for idx in significant_indices[:3]:
                position = idx % mol.GetNumAtoms()
                atom = mol.GetAtomWithIdx(position)
                
                # Check if position is suitable for attachment
                if atom.GetDegree() < 4 and atom.GetAtomicNum() == 6:
                    positions.append(position)
                    
            return positions if positions else [0]
        except:
            return [0]


    def apply_rnn_modifications(self, mol, fp):
        mol.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(mol)  # Initialize ring info
        Chem.AssignStereochemistry(mol)
        modifications = self.predict_modifications(mol, fp)
        # modifications.UpdatePropertyCache(strict=False)
        for mod_type, position in modifications:
            if mod_type == 'add':
                mol = self.add_group(mol, position)
            elif mod_type == 'remove':
                mol = self.remove_group(mol, position)
            elif mod_type == 'modify':
                mol = self.modify_group(mol, position)
                
            if not mol:
                break
        return mol

    # def validate_molecule(self, mol):
    #     if mol is None:
    #         return False
            
    #     try:
    #         Chem.SanitizeMol(mol)
    #         if not self.check_chemical_validity(mol):
    #             return False
    #         if not self.check_drug_likeness(mol):
    #             return False
    #         return True
    #     except:
    #         return False
    def validate_molecule(self, mol):
        """Validate molecule with proper kekulization and valence checks"""
        if mol is None:
            print(f"mol failed validation because it is None")
            return False
            
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)  # Initialize ring info
            Chem.AssignStereochemistry(mol)
            
            # Calculate implicit valences for all atoms
            # for atom in mol.GetAtoms():
            #     atom.UpdatePropertyCache(strict=False)
            #     # Chem.GetSymmSSSR(atom)  # Initialize ring info
            #     # Chem.AssignStereochemistry(atom)
            #     atom.CalcImplicitValence()

            # Try to kekulize the molecule
            Chem.Kekulize(mol, clearAromaticFlags=True)
            
            # Sanitize with specific parameters
            Chem.SanitizeMol(mol, sanitizeOps=Chem.SANITIZE_ALL^Chem.SANITIZE_KEKULIZE)
            
            # Check valence states
            for atom in mol.GetAtoms():
                # atom.UpdatePropertyCache(strict=False)
                if atom.GetExplicitValence() > atom.GetImplicitValence():
                    # print(f"mol has greater explicit valence than implicit valence")
                    return False
                    
            if not self.check_chemical_validity(mol):
                print(f"mol did not pass check_chemical_validity")
                return False
            if not self.check_drug_likeness(mol):
                print(f"mol did not pass check_drug_likeness")
                return False
                
            return True
        except Exception as e:
            print(f"Error in validate_molecule: {e}")
            return False

    def check_chemical_validity(self, mol):
        """
        Check chemical validity criteria for an RDKit molecule.

        This function ensures that implicit valences and hydrogens are correctly calculated 
        and verifies the molecule's validity based on valence and hydrogen count checks.

        Parameters:
            mol (rdkit.Chem.Mol): The RDKit molecule to validate.

        Returns:
            bool: True if the molecule is chemically valid, False otherwise.
        """
        if mol is None:
            print("Molecule is None.")
            return False

        try:
            # Sanitize molecule to ensure implicit valences and hydrogens are initialized
            Chem.SanitizeMol(mol)
            
            # Update molecule property cache to ensure all atom properties are recalculated
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)  # Initialize ring info
            Chem.AssignStereochemistry(mol)

            # Check each atom's valence and implicit hydrogen counts
            for atom in mol.GetAtoms():
                # Get the implicit valence and hydrogen count
                implicit_valence = atom.GetImplicitValence()
                implicit_hydrogens = atom.GetNumImplicitHs()

                # Check for invalid valence or hydrogen counts
                if implicit_valence < 0 or implicit_hydrogens < 0:
                    print(f"Invalid valence or hydrogen count for atom {atom.GetIdx()}.")
                    return False

                # Check that the total valence does not exceed the sum of explicit and implicit valences
                if atom.GetTotalValence() > (atom.GetExplicitValence() + implicit_valence):
                    print(f"Atom {atom.GetIdx()} has invalid total valence.")
                    return False

            return True

        except Exception as e:
            # Catch any exceptions during processing and log the error
            print(f"Error during chemical validity check: {e}")
            return False

    def check_drug_likeness(self, mol):
        """Check drug-likeness criteria with proper valence calculation"""
        try:
            # Calculate valences first
            mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(mol)  # Initialize ring info
            Chem.AssignStereochemistry(mol)
            
            # Now calculate properties
            mw = Descriptors.ExactMolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd = Descriptors.NumHDonors(mol)
            hba = Descriptors.NumHAcceptors(mol)
            tpsa = Descriptors.TPSA(mol)
            rotatable = Descriptors.NumRotatableBonds(mol)
            
            return (mw <= 500 and logp <= 5 and
                    hbd <= 5 and hba <= 10 and
                    tpsa <= 140 and rotatable <= 10)
        except:
            return False


    def ensure_diversity(self, smiles, min_distance=0.3):
        if not smiles:
            return False
            
        mol = Chem.MolFromSmiles(smiles)
        if not mol:
            return False
        mol.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(mol)  # Initialize ring info
        Chem.AssignStereochemistry(mol)
        fp = self.generate_fingerprint(mol)
        for existing in self.generated_smiles:
            existing_mol = Chem.MolFromSmiles(existing)
            existing_mol.UpdatePropertyCache(strict=False)
            Chem.GetSymmSSSR(existing_mol)  # Initialize ring info
            Chem.AssignStereochemistry(existing_mol)
            existing_fp = self.generate_fingerprint(existing_mol)
            if DataStructs.TanimotoSimilarity(fp, existing_fp) > (1 - min_distance):
                return False
        return True
