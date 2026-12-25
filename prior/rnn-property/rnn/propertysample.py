from dataloader import SELFIEVocab, RegExVocab, CharVocab
from propertymodel import ImprovedPropertyAwareRNN
import argparse
import torch
import yaml
import selfies as sf
import pandas as pd
from tqdm import tqdm
from rdkit import Chem
from rdkit import rdBase
from rdkit.Chem import Descriptors
import numpy as np
from propertytrain import make_vocab

rdBase.DisableLog('rdApp.error')

ADAGRASIB_SMILES = "CN1CCC[C@H]1COC2=NC3=C(CCN(C3)C4=CC=CC5=C4C(=CC=C5)Cl)C(=N2)N6CCN([C@H](C6)CC#N)C(=O)C(=C)F"

def get_args():
    parser = argparse.ArgumentParser("python")
    parser.add_argument("-result_dir",
                        required=False,
                        default="",
                        help="directory of result files including configuration, \
                         loss, trained model, and sampled molecules"
                        )
    parser.add_argument("-batch_size",
                        required=False,
                        default=512,
                        help="number of samples to generate per mini-batch"
                        )
    parser.add_argument("-num_batches",
                        required=False,
                        default=2,
                        help="number of batches to generate"
                        )
    return parser.parse_args()

def analyze_target_properties(finetuning_data, properties):
    """Analyze property distributions in finetuning dataset"""
    property_stats = {}
    for prop in properties:
        values = finetuning_data[prop].values
        property_stats[prop] = {
            'mean': float(values.mean()),
            'std': float(values.std()),
            'median': float(np.median(values))
        }
    return property_stats

def calculate_properties(smiles):
    """Calculate molecular properties for generated SMILES"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    properties = {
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

    return properties

def validate_properties(generated_props, target_stats, tolerance=0.2):
    """Check if generated properties match target distributions"""
    for prop, value in generated_props.items():
        target = target_stats[prop]
        if abs(value - target['mean']) > target['std'] * tolerance:
            return False
    return True

def validate_properties_adagrasib(generated_props, adagrasib_stats, target_stats, tolerance=0.3):
    """Stricter property validation with structural emphasis"""
    for prop, value in generated_props.items():
        std = target_stats[prop]['std']
        
        # Tighter bounds for critical structural properties
        if prop in ['heavycnt', 'rotbonds', 'totalatomstereocnt']:
            tolerance = 0.2  # Stricter tolerance for structural features
            
        lower_bound = adagrasib_stats[prop] - (tolerance * std)
        upper_bound = adagrasib_stats[prop] + (tolerance * std)
        
        if not (lower_bound <= value <= upper_bound):
            return False
    return True


if __name__ == "__main__":
    args = get_args()
    result_dir = args.result_dir
    batch_size = int(args.batch_size)
    num_batches = int(args.num_batches)
    
    # Load configuration and model
    config_dir = "./train.yaml"
    with open(config_dir, 'r') as f:
        config = yaml.full_load(f)
    
    # Load finetuning dataset properties
    finetuning_data = pd.read_csv("./finetune.csv")
    properties = ['mw', 'polararea', 'complexity', 'xlogp', 'heavycnt', 
                  'hbonddonor', 'hbondacc', 'rotbonds', 'exactmass', 'monoisotopicmass', 
                  'charge', 'covalentunitcnt', 'isotopeatomcnt', 'totalatomstereocnt', 
                  'definedatomstereocnt', 'undefinedatomstereocnt', 'totalbondstereocnt', 
                  'definedbondstereocnt', 'undefinedbondstereocnt']
    target_stats = analyze_target_properties(finetuning_data, properties)
    adagrasib_stats = calculate_properties(ADAGRASIB_SMILES)

    property_metric = [prop_dict['mean'] for prop_dict in target_stats.values()]
    property_stats_tensor = torch.tensor(property_metric, dtype=torch.float)
    adagrasib_stats_tensor = torch.tensor(list(adagrasib_stats.values()), dtype=torch.float)

    property_stats_tensor = property_stats_tensor.unsqueeze(0)  # Add batch dimension
    property_stats_tensor = property_stats_tensor.expand(512, -1)  # Expand to 512 rows

    adagrasib_stats_tensor = adagrasib_stats_tensor.unsqueeze(0)  # Add batch dimension
    adagrasib_stats_tensor = adagrasib_stats_tensor.expand(512, -1)  # Expand to 512 rows
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device: ', device)
    
    # Initialize model and vocabulary
    vocab = make_vocab(config)
    model = ImprovedPropertyAwareRNN(config['rnn_config'], len(properties)).to(device)
    model.load_state_dict(torch.load(
        config['out_dir'] + '/trained_model-property-finetuned_RNN-3.0.pt',
        map_location=torch.device(device)))
    model.eval()
    
    out_file = open(result_dir + "sampled_molecules_property_RNN-v2.out", "w")
    num_valid, num_invalid = 0, 0
    
    for _ in tqdm(range(num_batches)):
        sampled_ints = model.sample_with_properties(
            batch_size=batch_size,
            vocab=vocab,
            properties=adagrasib_stats_tensor,
            device=device
        )
        
        molecules = []
        sampled_ints = sampled_ints.tolist()
        for ints in sampled_ints:
            molecule = []
            for x in ints:
                # Skip special tokens
                if vocab.int2tocken[x] in ['<sos>', '<eos>', '<pad>']:
                    continue
                if vocab.int2tocken[x] == '':
                    break
                molecule.append(vocab.int2tocken[x])
            molecules.append("".join(molecule))
        
        # Only decode if using SELFIES vocabulary
        if vocab.name == 'selfies':
            valid_molecules = []
            for mol in molecules:
                try:
                    decoded = sf.decoder(mol)
                    if decoded is not None:
                        valid_molecules.append(decoded)
                except:
                    continue
            molecules = valid_molecules
        for smiles in molecules:
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    num_invalid += 1
                else:
                    num_valid += 1
                    out_file.write(smiles + '\n')
            except:
                num_valid += 1
        #         pass
        # for smiles in molecules:
        #     try:
        #         props = calculate_properties(smiles)
        #         if props is None:
        #             num_invalid += 1
        #             continue
                    
        #         if validate_properties_adagrasib(props, adagrasib_stats=adagrasib_stats, target_stats=target_stats):
        #             num_valid += 1
        #             out_file.write(smiles + '\n')
        #         else:
        #             num_invalid += 1
        #     except:
        #         num_invalid += 1
                
    print("Generated {} valid molecules out of {}, success rate: {}".format(
        num_valid, num_valid + num_invalid, num_valid / (num_valid + num_invalid)))
