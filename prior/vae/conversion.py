import random
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator
from rdkit import DataStructs
import numpy as np
import torch
class MoleculeGenerator:
    def __init__(self, radius=3, fp_size=2048):
        self.fp_generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
        self.generated_smiles = set()
        # Add minimum similarity threshold
        self.min_similarity = 0.4
        # Add maximum attempts for generation
        self.max_attempts = 50
        # Add diversity threshold
        self.diversity_threshold = 0.4

    def _check_properties(self, mol):
        """Check if molecule meets Rule of Three criteria"""
        if mol is None:
            return False
        
        try:
            mw = Descriptors.ExactMolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd = Descriptors.NumHDonors(mol)
            hba = Descriptors.NumHAcceptors(mol)
            
            return (mw <= 300 and logp <= 3 and 
                    hbd <= 3 and hba <= 3)
        except:
            return False

    def generate_fingerprint(self, mol):
        if mol is None:
            return None
        try:
            # Add sanitization check
            Chem.SanitizeMol(mol)
            return self.fp_generator.GetFingerprint(mol)
        except:
            return None

    def calculate_reward(self, mol, target_fp):
        fp = self.generate_fingerprint(mol)
        similarity = self.calculate_similarity(fp, target_fp)
        novelty = 1.0 if Chem.MolToSmiles(mol) not in self.generated_smiles else 0.0
        validity = 1.0 if Descriptors.MolWt(mol) > 0 else 0.0
        
        reward = (
            similarity * 0.5 +
            novelty * 0.3 +
            validity * 0.2
        )
        return reward
    def join_fragments_with_rules(self, frag1, frag2):
        """Join fragments using chemical rules and pharmacophoric interactions"""
        # Define common pharmacophoric motifs
        h_bond_donors = ['[OH]', '[NH]', '[NH2]']
        h_bond_acceptors = ['[O]', '[N]']
        
        try:
            # Ensure 2-3 pharmacophoric interactions
            rxn_smarts = [
                '[C:1].[C:2]>>[C:1]-[C:2]',  # C-C bond
                '[N:1].[C:2](=[O])>>[N:1]-[C:2](=[O])',  # Amide formation
                '[O:1].[C:2]>>[O:1]-[C:2]'  # Ether formation
            ]
            
            combined = Chem.CombineMols(frag1, frag2)
            for smarts in rxn_smarts:
                rxn = AllChem.ReactionFromSmarts(smarts)
                products = rxn.RunReactants((combined,))
                for product in products:
                    try:
                        mol = product[0]
                        Chem.SanitizeMol(mol)
                        # Check for favorable properties
                        if (Descriptors.NumHAcceptors(mol) <= 3 and 
                            Descriptors.NumHDonors(mol) <= 3 and 
                            Descriptors.MolLogP(mol) <= 3):
                            return mol
                    except:
                        continue
            return None
        except:
            return None
    def ensure_diversity(self, new_smiles, min_distance=0.3):
        new_mol = Chem.MolFromSmiles(new_smiles)
        new_fp = self.generate_fingerprint(new_mol)
        # print("GENERATED SMILES: ", self.generated_smiles)
        for existing in self.generated_smiles:
            print("EXISTING: ", existing)
            existing_mol = Chem.MolFromSmiles(existing)
            existing_fp = self.generate_fingerprint(existing_mol)
            if self.calculate_similarity(new_fp, existing_fp) > (1 - min_distance):
                return False
        return True

    def calculate_similarity(self, fp1, fp2):
        def to_explicit_bit_vect(fp):
            if isinstance(fp, DataStructs.ExplicitBitVect):
                # Already an ExplicitBitVect, return as is
                return fp
            fp_array = fp.detach().numpy()
            bit_vec = DataStructs.ExplicitBitVect(2048)
            
            if len(fp_array.shape) > 1:
                fp_array = fp_array.flatten()
            
            for i in range(min(len(fp_array), 2048)):
                if np.any(fp_array[i] >= 0.5):
                    bit_vec.SetBit(i)
            return bit_vec

        # fp1 = to_explicit_bit_vect(fp1)
        # print(type(fp1), type(fp2))
        # fp2 = to_explicit_bit_vect(fp2)

        if not isinstance(fp1, DataStructs.ExplicitBitVect) or not isinstance(fp2, DataStructs.ExplicitBitVect):
            raise ValueError("Both fingerprints must be ExplicitBitVect")

        if fp1.GetNumBits() != fp2.GetNumBits():
            raise ValueError(f"Fingerprint sizes do not match: {fp1.GetNumBits()} vs {fp2.GetNumBits()}")
        
        return DataStructs.TanimotoSimilarity(fp1, fp2)
    def modify_scaffold(self, mol):
        """Modify scaffold using bioisosteric replacements"""
        # Define bioisosteric replacements based on literature
        replacements = {
            'c1ccccc1': ['c1ccncc1', 'c1cnccn1'],  # Phenyl to pyridine/pyrimidine
            'C(=O)': ['C(=S)', 'S(=O)'],  # Carbonyl modifications
            'NH': ['O', 'S', 'CH2'],  # NH replacements
            'O': ['S', 'NH', 'CH2'],  # O replacements
            '[CH2]': ['O', 'S', 'NH']  # CH2 replacements
        }
        
        try:
            smiles = Chem.MolToSmiles(mol)
            for old, new_list in replacements.items():
                if old in smiles:
                    new_smiles = smiles.replace(old, random.choice(new_list))
                    new_mol = Chem.MolFromSmiles(new_smiles)
                    if new_mol and self._check_properties(new_mol):
                        return new_mol
            return mol
        except:
            return mol

    def modify_side_chain(self, mol):
        """Modify side chains with enthalpy-driven interactions"""
        # Define side chain modifications for enthalpy-driven binding
        modifications = {
            '[CH3]': ['[OH]', '[NH2]', '[F]'],  # Terminal groups
            '[CH2]': ['[O]', '[NH]', '[S]'],    # Linker modifications
            '[OH]': ['[NH2]', '[SH]', '[F]'],   # H-bond donors
            '[NH2]': ['[OH]', '[F]', '[CH3]']   # H-bond acceptors
        }
        
        try:
            smiles = Chem.MolToSmiles(mol)
            for old, new_list in modifications.items():
                if old in smiles:
                    new_smiles = smiles.replace(old, random.choice(new_list))
                    new_mol = Chem.MolFromSmiles(new_smiles)
                    if new_mol and self._check_properties(new_mol):
                        return new_mol
            return mol
        except:
            return mol
        
    def validate_smiles(self, smiles):
        """Validate and sanitize SMILES string"""
        if smiles is None:
            return None
            
        try:
            # Initial parsing
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
                
            # Sanitization check
            Chem.SanitizeMol(mol)
            
            # Valence check
            for atom in mol.GetAtoms():
                if atom.GetNumImplicitHs() < 0:
                    return None
                    
            # Ring closure check
            if not all(atom.IsInRing() for atom in mol.GetAtoms() if atom.IsInRing()):
                return None
                
            # Roundtrip validation
            new_smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
            roundtrip_mol = Chem.MolFromSmiles(new_smiles)
            if roundtrip_mol is None:
                return None
                
            return new_smiles
        except:
            return None


    def generate_novel_molecule(self, top_n_mols):
        """Enhanced molecule generation with multiple attempts and approaches"""
        approaches = [
            self.fragment_based_generation,
            self.scaffold_modification,
            self.side_chain_modification,
            self.hybrid_generation  # New approach
        ]
        
        for _ in range(self.max_attempts):
            approach = random.choice(approaches)
            new_mol = approach(top_n_mols)
            if new_mol:
                new_smiles = Chem.MolToSmiles(new_mol)
                validated_smiles = self.validate_smiles(new_smiles)
                if validated_smiles:
                    return Chem.MolFromSmiles(validated_smiles)
        return None
    def fragment_based_generation(self, mols):
        fragments = []
        for mol in mols:
            frags = Chem.GetMolFrags(mol, asMols=True)
            fragments.extend(frags)
        
        for _ in range(10):  # Multiple attempts
            frag1, frag2 = random.sample(fragments, 2)
            try:
                new_mol = self.join_fragments_with_rules(frag1, frag2)
                if new_mol and Chem.MolToSmiles(new_mol) not in self.generated_smiles:
                    return new_mol
            except:
                continue
        return None

    def scaffold_modification(self, mols):
        mol = random.choice(mols)
        return self.modify_scaffold(mol)

    def side_chain_modification(self, mols):
        mol = random.choice(mols)
        return self.modify_side_chain(mol)
    
    def hybrid_generation(self, mols):
        """New method combining multiple modification approaches"""
        if len(mols) < 2:
            return None
            
        mol1, mol2 = random.sample(mols, 2)
        try:
            # First apply scaffold modification
            modified_scaffold = self.modify_scaffold(mol1)
            if modified_scaffold is None:
                return None
                
            # Then apply side chain modification
            modified_mol = self.modify_side_chain(modified_scaffold)
            if modified_mol is None:
                return None
                
            # Finally join with fragments from second molecule
            fragments = Chem.GetMolFrags(mol2, asMols=True)
            if fragments:
                return self.join_fragments_with_rules(modified_mol, random.choice(fragments))
        except:
            return None
        return None

    def fp_to_smiles(self, fingerprint, reference_smiles, target_fp, n_neighbors=10):
        # Convert tensor fingerprint to ExplicitBitVect
        fp_array = fingerprint.cpu().detach().numpy()
        bit_vec = DataStructs.ExplicitBitVect(2048)
        
        if len(fp_array.shape) > 1:
            fp_array = fp_array.flatten()
        
        for i in range(min(len(fp_array), 2048)):
            if np.any(fp_array[i] >= 0.5):
                bit_vec.SetBit(i)
        
        similarities = []
        for smiles in reference_smiles:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                ref_fp = self.generate_fingerprint(mol)
                similarity = self.calculate_similarity(bit_vec, ref_fp)
                # if similarity >= self.min_similarity:
                similarities.append((similarity, smiles, mol))
        # print("SIMILIARITES: ", similarities)
        if not similarities:
            print("NONE")
            return None
            
        similarities.sort(reverse=True)
        top_n = similarities[:n_neighbors]

        
        # Try multiple generation approaches
        for _ in range(self.max_attempts):
            new_mol = self.generate_novel_molecule([m for _, _, m in top_n])
            if new_mol:
                new_smiles = Chem.MolToSmiles(new_mol)
                if self.validate_smiles(new_smiles):
                    # if self.ensure_diversity(new_smiles):
                        reward = self.calculate_reward(new_mol, target_fp)
                        if reward > 0.5:  # Lowered threshold
                            self.generated_smiles.add(new_smiles)
                            return new_smiles
        
        # If generation fails, try hybrid approach
        for mol1, _, _ in top_n[:3]:
            for mol2, _, _ in top_n[3:6]:
                hybrid_mol = self.hybrid_generation([mol1, mol2])
                if hybrid_mol:
                    hybrid_smiles = Chem.MolToSmiles(hybrid_mol)
                    if self.validate_smiles(hybrid_smiles):
                        print("SMILES VALIDATED")
                        # if self.ensure_diversity(hybrid_smiles):
                        self.generated_smiles.add(hybrid_smiles)
                        return hybrid_smiles
        # for _ in range(self.max_attempts):
        #     new_mol = self.generate_novel_molecule()
        #     if new_mol:
        #         new_smiles = Chem.MolToSmiles(new_mol)
        #         print("NEW SMILES: ", new_smiles)
        #         if self.ensure_diversity(new_smiles):
        #             self.generated_smiles.add(new_smiles)
        #             return new_smiles
        return None
        


    

    


    

    

    
