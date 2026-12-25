import gc
import multiprocessing
import multiprocessing.util
import yaml
import os
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
from rdkit import Chem
import selfies as sf
import pandas as pd
from dataloader import property_dataloader_gen, SELFIEVocab, RegExVocab, CharVocab
from propertymodel import ImprovedPropertyAwareRNN, stable_gradient, handle_gradients
from rdkit.Chem import rdMolDescriptors, DataStructs
from rdkit import rdBase
import numpy as np
from earlystopping import EarlyStopping
rdBase.DisableLog('rdApp.error')


def make_vocab(config):
    which_vocab = config["which_vocab"]
    vocab_path = config["vocab_path"]
    if which_vocab == "selfies":
        return SELFIEVocab(vocab_path)
    elif which_vocab == "regex":
        return RegExVocab(vocab_path)
    elif which_vocab == "char":
        return CharVocab(vocab_path)
    else:
        raise ValueError("Wrong vocab name for configuration which_vocab!")

def sample_with_properties(model, vocab, predicted_properties, desired_properties, batch_size):
    model.eval()
    sampled_ints = model.sample_with_properties_training(
        batch_size=batch_size,
        vocab=vocab,
        predicted_properties = predicted_properties,
        properties=desired_properties,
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
    
    return molecules
def sample_with_properties_finetuning(model, vocab, desired_properties, batch_size):
    model.eval()
    sampled_ints = model.sample_with_properties_finetuning(
        batch_size=batch_size,
        vocab=vocab,
        properties=desired_properties,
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
    
    return molecules


def compute_valid_rate(molecules):
    num_valid, num_invalid = 0, 0
    for mol in molecules:
        mol = Chem.MolFromSmiles(mol)
        if mol is None:
            num_invalid += 1
        else:
            num_valid += 1
    return num_valid, num_invalid
def cleanup_processes():
    # try:
        for p in multiprocessing.active_children():
            p.terminate()
            p.join()
    # finally:
    #     # Force cleanup of any remaining resources
    #     multiprocessing.util_cleanup()

def fine_tune_model(model, dataloader, optimizer, scheduler, loss_function, vocab, fine_tune_epochs, out_dir):
    print("Starting property-aware fine-tuning...")
    for epoch in range(1, fine_tune_epochs + 1):
        model.train()
        train_loss = 0
        
        for (data, lengths), properties in tqdm(dataloader):
            lengths = [length - 1 for length in lengths]
            optimizer.zero_grad()
            
            data = data.to(device)
            properties = properties.to(device)
            
            preds = model(data, lengths, properties)
            preds = preds.view(-1)

            targets = pack_padded_sequence(
                data[:, 1:], lengths, batch_first=True, enforce_sorted=False
            ).data
            current_size = targets.view(-1).size(0)
            padding_size = preds.size(0) - current_size

            # Pad the embedding to match RNN input size
            if padding_size > 0:
                padding = torch.zeros(padding_size, device=targets.device)
                targets = torch.cat([targets, padding], dim=-1)
            recon_loss = loss_function(preds, targets)
            with torch.no_grad():
                    molecule = sample_with_properties_finetuning(model, vocab, adagrasib_stats_tensor, batch_size=512)[0]
                    molecule = Chem.MolFromSmiles(molecule)
            property_loss = model.property_prediction_loss_finetuning(preds=preds, properties=properties, gen_mol = molecule, target_mol=adagrasib_mol)
            loss = 0.2*recon_loss + 0.8 * property_loss
            # print("loss:", loss)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        print(f"Fine-tuning Epoch {epoch}, Loss: {train_loss:.4f}")
        scheduler.step(train_loss)
        
        # Sample with target properties
        # finetuning_data = pd.read_csv("./finetune.csv")
        # properties = ['mw', 'polararea', 'complexity', 'xlogp', 'heavycnt', 
        #             'hbonddonor', 'hbondacc', 'rotbonds', 'exactmass', 'monoisotopicmass', 
        #             'charge', 'covalentunitcnt', 'isotopeatomcnt', 'totalatomstereocnt', 
        #             'definedatomstereocnt', 'undefinedatomstereocnt', 'totalbondstereocnt', 
        #             'definedbondstereocnt', 'undefinedbondstereocnt']
        # property_stats = {}
        # for prop in properties:
        #     values = finetuning_data[prop].values
        #     property_stats[prop] = {
        #         'mean': float(values.mean()),
        #         'std': float(values.std()),
        #         'median': float(np.median(values))
        #     }
        
        # property_metric = [prop_dict['mean'] for prop_dict in property_stats.values()]
        # property_stats_tensor = torch.tensor(property_metric, dtype=torch.float)

        # property_stats_tensor = property_stats_tensor.unsqueeze(0)  # Add batch dimension
        # property_stats_tensor = property_stats_tensor.expand(1024, -1)  # Expand to 1024 rows

        # sampled_molecules = sample_with_properties(model, vocab, preds, property_stats_tensor, batch_size=512)
        # num_valid, num_invalid = compute_valid_rate(sampled_molecules)
        # valid_rate = num_valid / (num_valid + num_invalid)
        # print(f"Fine-tuning Epoch {epoch}, Valid Rate: {valid_rate:.4f}")
        print(f"Fine-tuning Epoch {epoch}")

    torch.save(model.state_dict(), os.path.join(out_dir, 'trained_model-property-finetuned_RNN-3.0.pt'))

if __name__ == "__main__":
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print("Device:", device)

        # Initialize all adagrasib related variables 
        ADAGRASIB_SMILES = "CN1CCC[C@H]1COC2=NC3=C(CCN(C3)C4=CC=CC5=C4C(=CC=C5)Cl)C(=N2)N6CCN([C@H](C6)CC#N)C(=O)C(=C)F"

        from propertysample import calculate_properties # keep import here to avoid circular import error

        adagrasib_props = calculate_properties(ADAGRASIB_SMILES)
        adagrasib_mol = Chem.MolFromSmiles(ADAGRASIB_SMILES)

        adagrasib_stats_tensor = torch.tensor(list(adagrasib_props.values()), dtype=torch.float)

        adagrasib_stats_tensor = adagrasib_stats_tensor.unsqueeze(0)  # Add batch dimension
        adagrasib_stats_tensor = adagrasib_stats_tensor.expand(512, -1)  # Expand to 512 rows

        # Load configuration
        config_dir = "./train.yaml"
        with open(config_dir, 'r') as f:
            config = yaml.full_load(f)
        
        # Load property data
        property_data = pd.read_csv("./pretrain.csv")
        properties = ['mw', 'polararea', 'complexity', 'xlogp', 'heavycnt', 'hbonddonor', 'hbondacc', 'rotbonds', 'exactmass', 'monoisotopicmass', 'charge', 'covalentunitcnt', 'isotopeatomcnt', 'totalatomstereocnt', 'definedatomstereocnt', 'undefinedatomstereocnt', 'totalbondstereocnt', 'definedbondstereocnt', 'undefinedbondstereocnt']
        
        out_dir = config['out_dir']
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)
            
        pretrained_model_dir = os.path.join(out_dir, 'trained_model-property-pretrain-3.0.pt')
        
        # Setup data loading
        dataset_dir = config['dataset_dir']
        which_vocab = config['which_vocab']
        vocab_path = config['vocab_path']
        percentage = config['percentage']
        batch_size = config['batch_size']
        shuffle = config['shuffle']
        PADDING_IDX = config['rnn_config']['num_embeddings'] - 1
        
        # Create property-aware dataloader
        dataloader, train_size = property_dataloader_gen(
            dataset_dir, property_data, properties,
            percentage, which_vocab, vocab_path,
            batch_size, PADDING_IDX, shuffle
        )
        
        # Initialize model and training components
        rnn_config = config['rnn_config']
        rnn_config['property_dim'] = len(properties)
        model = ImprovedPropertyAwareRNN(rnn_config, rnn_config['property_dim']).to(device)
        # model.load_state_dict(torch.load("./results/trained_model-property-pretrain-3.0.pt"))
        learning_rate = config['learning_rate']
        weight_decay = config['weight_decay']

        loss_function = nn.HuberLoss(reduction='mean')
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay, amsgrad=True)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['num_epoch'], eta_min=0.0001, verbose=True)

        vocab = make_vocab(config)
        
        # torch.autograd.set_detect_anomaly(True)
        # Pretraining with property awareness
        print("Starting property-aware pretraining...")
        train_losses = []
        scaler = torch.amp.GradScaler()  # For mixed precision training
        earlystop = EarlyStopping(patience=5, min_delta=1e-4)
        for epoch in range(1, config['num_epoch'] + 1):
            model.train()
            train_loss = 0
            running_loss = 0.0                  
            torch.cuda.empty_cache()
            for batch_idx, ((data, lengths), properties) in enumerate(tqdm(dataloader)):               
                lengths = [length - 1 for length in lengths]
                optimizer.zero_grad()
                running_loss = 0.0
                data = data.to(device)
                properties = properties.to(device) 
                
                # with torch.amp.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
                    # with torch.no_grad():
                preds = model(data, lengths, properties)
                
                # Get packed sequence
                targets = pack_padded_sequence(data[:, 1:], lengths, batch_first=True, enforce_sorted=False).data                   
                
                preds = preds.view(-1)[:targets.size(0)]  # Match only valid elements

                # targets = targets[:(preds.view(-1).size(0))]  # Take only elements divisible by 512
                # targets = targets.view(-1)  # Reshape to [512, num_chunks]
                # # Resize preds so that it matches target batch size
                # preds = preds.view(-1)[:targets.size(0)] # reshape preds to be 1D and making it same length as targets

                # Ensure predictions are float and targets are long
                preds = preds.float()  # Ensure predictions are float
                targets = targets.float()  # Convert targets to long
                
                # with torch.no_grad():
                recon_loss = loss_function(preds, targets)
                    
                with torch.no_grad():
                    molecule = sample_with_properties(model, vocab, preds, adagrasib_stats_tensor, batch_size=512)[0]
                    molecule = Chem.MolFromSmiles(molecule)
                property_loss = model.property_prediction_loss(preds=preds, properties=properties, gen_mol = molecule, target_mol=adagrasib_mol, epoch=epoch)

                loss = (0.4 * recon_loss + 0.6 * property_loss) 
                print("loss:", loss)
                scaler.scale(loss).backward()    

                # Clip gradients
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                                
                # Update weights                
                scaler.step(optimizer) 
                scaler.update()                 
                train_loss += loss.item()      

            

            print(f"Pretraining Epoch {epoch}, Loss: {train_loss:.4f}")
            train_losses.append(train_loss / train_size)
            scheduler.step(train_loss)
            
            avg_loss = train_loss / len(dataloader)
            earlystop(avg_loss)

            if earlystop.early_stop:
                print("Early Stopping...")
                torch.save(model.state_dict(), pretrained_model_dir)
                break

            if epoch == config['num_epoch']:
                torch.save(model.state_dict(), pretrained_model_dir)
                
        with open(out_dir + 'loss.yaml', 'w') as f:
            yaml.dump(train_losses, f)
        
        # Fine-tuning with property awareness
        print("Starting property aware finetuning...")
        property_data = pd.read_csv("./finetune.csv")
        properties = ['mw', 'polararea', 'complexity', 'xlogp', 'heavycnt', 'hbonddonor', 'hbondacc', 'rotbonds', 'exactmass', 'monoisotopicmass', 'charge', 'covalentunitcnt', 'isotopeatomcnt', 'totalatomstereocnt', 'definedatomstereocnt', 'undefinedatomstereocnt', 'totalbondstereocnt', 'definedbondstereocnt', 'undefinedbondstereocnt']
        
        batch_size = 56
        fine_tune_dir = "./dataset/finetune_cleaned.smi"
        fine_tune_dataloader, _ = property_dataloader_gen(
            fine_tune_dir, property_data, properties,
            1.0, which_vocab, vocab_path,
            batch_size, PADDING_IDX, shuffle=False
        )
        
        model.load_state_dict(torch.load("./results/trained_model-property-2.0.pt"))
        fine_tune_model(model, fine_tune_dataloader, optimizer, scheduler, loss_function, vocab, fine_tune_epochs=20, out_dir=out_dir)
    # except Exception as e:
    #     print(f"Error Occurred: {e}")
    finally:
        cleanup_processes()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # Force garbage collection
        gc.collect()