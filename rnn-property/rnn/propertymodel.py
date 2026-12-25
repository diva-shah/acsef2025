import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs, MACCSkeys
import numpy as np
import gc  # Ensure garbage collection is imported
import math

def handle_gradients(model):
    # Get all gradients as a single tensor
    grads = torch.cat([p.grad.view(-1) for p in model.parameters() if p.grad is not None])
    
    # Replace NaN values efficiently
    # grads.nan_to_num_(0.0)
    
    # Calculate total norm in one operation
    total_norm = grads.norm(2).item()
    
    return total_norm
def initialize_weights(m):
    # print(f"INITIALIZING WEIGHTS: {m}")
    if isinstance(m, nn.Linear):        
        nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)
        # print(f"INITIALIZING LINEAR: WEIGHTS {m.weight}; BIAS {m.bias}")
        # if m.bias is None or m.weight is None:
        #     print("WARNING: Bias or Weight is None")
    elif isinstance(m, nn.LSTM) or isinstance(m, nn.GRU):        
        for name, param in m.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.constant_(param.data, 0)
        # print(f"INITIALIZING LSTM/GRU: {param.data}")
        # if param.isnan().any():
        #     print("WARNING: Bias or Weight is None")
    elif isinstance(m, nn.Embedding):        
        nn.init.uniform_(m.weight, -0.1, 0.1)
        # print(f"INITIALIZING EMBEDDINGS: WEIGHTS {m.weight}")
        # if m.weight is None:
        #     print("WARNING: Bias or Weight is None")
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)
        # print(f"INITIALIZING LAYERNORM: WEIGHTS {m.weight}; BIAS {m.bias}")
        # if m.bias is None or m.weight is None:
        #     print("WARNING: Bias or Weight is None")
    elif isinstance(m, nn.MultiheadAttention):        
        nn.init.xavier_uniform_(m.in_proj_weight)
        if m.in_proj_bias is not None:
            nn.init.constant_(m.in_proj_bias, 0)
        nn.init.xavier_uniform_(m.out_proj.weight)
        if m.out_proj.bias is not None:
            nn.init.constant_(m.out_proj.bias, 0)
        if m.in_proj_bias is None or m.out_proj.bias is None:
            print("WARNING: Bias is None in MultiheadAttention")
        # print(f"INITIALIZING MULTIHEADATTENTION: IN WEIGHTS {m.in_proj_weight}; OUT WEIGHTS {m.out_proj.weight}; IN BIAS {m.in_proj_bias}; OUT BIAS {m.out_proj.bias}")
        # if m.out_proj.bias is None or m.in_proj_bias is None or m.in_proj_weight is None or m.out_proj.weight is None:
        #     print("WARNING: Bias or Weight is None")

def stable_gradient(m):
    if isinstance(m, nn.Linear) or isinstance(m, nn.LayerNorm):        
        with torch.no_grad():
            m.weight.copy_(torch.nan_to_num(m.weight, 1.0))
            if m.bias is not None:
                m.bias.copy_(torch.nan_to_num(m.bias, 0.0))
    elif isinstance(m, nn.Embedding):        
        with torch.no_grad():
            m.weight.copy_(torch.nan_to_num(m.weight, 1.0))
    elif isinstance(m, nn.LSTM) or isinstance(m, nn.GRU):        
        with torch.no_grad():
            for name, param in m.named_parameters():
                if 'weight_ih' in name:
                    param.data = torch.nan_to_num(param.data, 1.0)
                elif 'weight_hh' in name:
                    param.data = torch.nan_to_num(param.data, 1.0)
                elif 'bias' in name:
                    param.data = torch.nan_to_num(param.data, 0.0)
    elif isinstance(m, nn.MultiheadAttention):        
        with torch.no_grad():
            m.in_proj_weight.copy_(torch.nan_to_num(m.in_proj_weight, 1.0))
            if m.in_proj_bias is not None:
                m.in_proj_bias.copy_(torch.nan_to_num(m.in_proj_bias, 0.0))
            
            m.out_proj.weight.copy_(torch.nan_to_num(m.out_proj.weight, 1.0))
            if m.out_proj.bias is not None:
                m.out_proj.bias.copy_(torch.nan_to_num(m.out_proj.bias, 0.0))
            if m.in_proj_bias is None or m.out_proj.bias is None:
                print("WARNING: Bias is None in MultiheadAttention")

class ImprovedPropertyAwareRNN(torch.nn.Module):
    def __init__(self, rnn_config, property_dim):
        super(ImprovedPropertyAwareRNN, self).__init__()
        self.embedding_dim = rnn_config['embedding_dim']
        self.hidden_dim = rnn_config['hidden_size']
        self.num_embeddings = rnn_config['num_embeddings']
        self.property_dim = property_dim
        # Original embedding layer
        self.embedding_layer = nn.Embedding(
            num_embeddings=rnn_config['num_embeddings'],
            embedding_dim=rnn_config['embedding_dim'],
            padding_idx=rnn_config['num_embeddings'] - 1
        )
        
        self.property_embedding = nn.Embedding (
            num_embeddings=property_dim + 1,
            embedding_dim=rnn_config['hidden_size'],
            padding_idx=property_dim 
        )

        # Bidirectional LSTM for better sequence understanding
        self.rnn = nn.LSTM(
            input_size=rnn_config['embedding_dim'] * 2,  # Match embedding dimension
            hidden_size=rnn_config['hidden_size'],
            num_layers=rnn_config['num_layers'],
            batch_first=True,
            dropout=rnn_config['dropout'],
            bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=rnn_config['hidden_size'] * 2,
            num_heads=8,
            dropout=0.1
        )

        self.linear = nn.Linear(
            rnn_config['hidden_size'] * 2,
            rnn_config['num_embeddings'] - 2
        )

        self.layer_norm_hidden = nn.LayerNorm(rnn_config['hidden_size'])
        self.layer_norm_embed = nn.LayerNorm([rnn_config['embedding_dim']])
        self.layer_norm_output = nn.LayerNorm(rnn_config['hidden_size'] * 2)
        self.property_projection = nn.Linear(rnn_config['hidden_size'], property_dim)

        # Initialize weights
        self.apply(initialize_weights)
    def forward(self, data, lengths, properties):
        """Forward pass with attention mechanism"""
        # Encode properties
        properties = properties.long()
        properties = torch.clamp(properties, min=0, max=self.property_embedding.num_embeddings-1)  # Clamp values to valid range
        

        prop_embedding = self.property_embedding(properties) * 2.0 # Increase property influence
        # Reshape before layer norm
        prop_embedding = prop_embedding.view(-1, self.embedding_dim)    
        prop_embedding = self.layer_norm_embed(prop_embedding)
        
        # Get dimensions
        batch_size = data.size(0)
        num_directions = 2 if self.rnn.bidirectional else 1
        
        embeddings = self.embedding_layer(data)
        embeddings = embeddings.view(-1, self.embedding_dim)
        embeddings = self.layer_norm_embed(embeddings)

        embeddings = embeddings.view(-1, self.hidden_dim * 2)
        prop_embedding = prop_embedding.view(-1, self.hidden_dim * 2)    

        # with torch.amp.autocast(device_type='cuda' if torch.cuda.is_available() else 'cpu'):
        
        prop_attention, _ = self.attention(
            prop_embedding,
            embeddings,
            embeddings,
        )
        # prop_attention = prop_attention.squeeze(0)

        # Property consistency check
        prop_consistency = torch.norm(prop_embedding, dim=-1, keepdim=True)
        prop_embedding = prop_embedding * (1.0 + prop_consistency)

        # Property-based sampling bias
        attention_weights = F.softmax(torch.matmul(embeddings, prop_embedding.transpose(-2, -1)), dim=-1)
        weighted_embeddings = torch.matmul(attention_weights, prop_embedding)

        embeddings = embeddings.view(embeddings.size(1), -1)
        prop_embedding = prop_embedding.view(prop_embedding.size(1), -1)
        weighted_embeddings = weighted_embeddings.view(weighted_embeddings.size(1), -1)
        prop_attention = prop_attention.view(prop_attention.size(1), -1)

        combined_embeddings = torch.cat([
            embeddings,
            prop_embedding,
            weighted_embeddings,
            prop_attention
        ], dim=-1)
        # prop_embedding = prop_embedding.view(-1)
        # current_size = prop_embedding.size(0)
        # padding_size = (embeddings.view(-1).size(0)) - current_size

        # # Pad the embedding to match RNN input size
        # if padding_size > 0:
        #     padding = torch.zeros(padding_size, device=prop_embedding.device)
        #     prop_embedding = torch.cat([prop_embedding, padding], dim=-1)

        # prop_embedding = prop_embedding.view(-1, self.embedding_dim)

        # Combine Embeddings
        # combined_embeddings = torch.cat([embeddings, prop_embedding], dim=-1)

        # Reshape embeddings to match LSTM input shape [batch_size, seq_len, input_size]
        total_elements = combined_embeddings.numel()
        seq_length = total_elements // (batch_size * self.rnn.input_size)
        valid_length = min(batch_size * seq_length * self.rnn.input_size, total_elements)
        combined_embeddings = combined_embeddings.view(-1)[:valid_length].reshape(batch_size, seq_length, self.rnn.input_size)
        
        h0_length = self.rnn.num_layers * num_directions * batch_size * self.rnn.hidden_size
        valid_h0_length = min(h0_length, combined_embeddings.numel())
        h0 = combined_embeddings.view(-1)[:valid_h0_length]
        h0 = h0.view(self.rnn.num_layers * num_directions, batch_size, self.rnn.hidden_size) 
        h0 = h0 + self.layer_norm_hidden(h0)
        c0 = torch.zeros_like(h0)
        hidden = (h0, c0)

        combined_embeddings = pack_padded_sequence(
            input=combined_embeddings,
            lengths=torch.clamp(torch.tensor(lengths), max=embeddings.size(1)),  # Clamp lengths to max sequence length,
            batch_first=True,
            enforce_sorted=False
        )

        combined_embeddings, _ = self.rnn(combined_embeddings, hidden)
        combined_embeddings, _ = pad_packed_sequence(combined_embeddings, batch_first=True)
        combined_embeddings = self.layer_norm_output(combined_embeddings)    
        combined_embeddings = self.linear(combined_embeddings)
        
        # Apply Leaky ReLU activation function -- Try GELU and SiLU
        combined_embeddings = F.gelu(combined_embeddings)
        
        del prop_embedding, h0, c0, hidden, prop_attention, prop_consistency  # Explicitly delete variables
        gc.collect()  
        return combined_embeddings
        
    def sample_with_properties_training(self, batch_size, vocab, predicted_properties, properties, device, max_length=140, temperature=0.7):
        """Sample with attention and property conditioning"""
        self.eval()
        num_directions = 2 if self.rnn.bidirectional else 1
        # Encode properties with proper dimensions
        properties = properties.long()
        properties = torch.clamp(properties, min=0, max=self.property_embedding.num_embeddings-1)
        prop_embedding = self.property_embedding(properties) * 2.0 # increase property influence
        
        # Start token initialization
        start_int = vocab.vocab['<sos>']
        sos = torch.full((batch_size, 1), start_int, dtype=torch.long, device=device)
        output = [sos]
        
        # Initial embedding with normalization
        x = self.embedding_layer(sos)  

        # Track finished sequences
        finish = torch.zeros(batch_size, dtype=torch.bool, device=device)
        
        for _ in range(max_length):
            # Process through RNN with proper dimensions
            dim = x.size(2)
            x = x.view(-1, 1, dim)  # Reshape for batch processing
        
            dim = x.size(0)
            h0 = prop_embedding.view(-1)[:(self.rnn.num_layers * num_directions* batch_size * dim)].view(self.rnn.num_layers * num_directions, dim, batch_size)
            h0 = h0 + self.layer_norm_hidden(h0)            
            c0 = torch.zeros_like(h0)
            hidden = (h0, c0)            
                 
            # Calculate padding needed
            current_size = x.size(-1)
            padding_size = 512 - current_size

            # Pad the embedding to match RNN input size
            if padding_size > 0:
                padding = torch.zeros(batch_size, 1, padding_size, device=x.device)
                x = torch.cat([x, padding], dim=-1)  # Shape: [batch_size, 1, 512]

            x, hidden = self.rnn(x, hidden)
            
            # Apply attention maintaining batch dimension
            attn_out, _ = self.attention(x, x, x)
            
            # Get logits and apply temperature
            logits = self.linear(attn_out)
            logits = logits / temperature
            
            # Calculate probabilities with numerical stability
            probs = torch.softmax(logits.squeeze(1), dim=-1)
            probs = torch.nan_to_num(probs, 0.0)
            probs = torch.clamp(probs, 1e-10, 1.0)
            # Add property bias here
            # print(f"PREDICTED PROPERTIES SAMPLE: {predicted_properties.size()}; PROPERTIES: {properties.size()}")
            current_size = predicted_properties.view(-1).size(0)
            padding_size = (512*19) - current_size

            # Pad the embedding to match RNN input size
            if padding_size > 0:
                padding = torch.zeros(padding_size, device=predicted_properties.device)
                predicted_properties = torch.cat([predicted_properties, padding], dim=-1)  # Preds now has enough elements to be of shape 512,19 
            predicted_properties = (predicted_properties.view(-1))[:(512*19)].reshape(512,19)
            property_bias = self.calculate_property_reward(predicted_properties, properties)
            probs = probs * (1 + property_bias.unsqueeze(-1))
            probs = probs / probs.sum(dim=-1, keepdim=True)
            
            # Sample next token
            sampled = torch.multinomial(probs, 1)
            output.append(sampled)
            
            # Check for end tokens
            eos_sampled = (sampled == vocab.vocab['<sos>']).squeeze(-1)
            current_size = eos_sampled.numel()
            padding_size = finish.numel() - current_size

            # Pad the embedding to match RNN input size
            if padding_size > 0:
                padding = torch.zeros(padding_size, device=x.device)
                eos_sampled = torch.cat([eos_sampled, padding], dim=-1) 
            finish = torch.logical_or(finish, eos_sampled)
            
            if torch.all(finish):
                break
                
            # Prepare next input while maintaining batch dimension
            x = self.embedding_layer(sampled)
        del prop_embedding, h0, c0, hidden, x, attn_out, logits, probs, sampled  # Explicitly delete variables
        gc.collect()  # Call garbage collection
        
        return torch.cat(output, dim=1)
    def sample_with_properties_finetuning(self, batch_size, vocab, properties, device, max_length=140, temperature=0.7):
        """Sample with attention and property conditioning"""
        self.eval()
        num_directions = 2 if self.rnn.bidirectional else 1
        # Encode properties with proper dimensions
        properties = properties.long()
        properties = torch.clamp(properties, min=0, max=self.property_embedding.num_embeddings-1)
        prop_embedding = self.property_embedding(properties) * 2.0 # increase property influence
        
        # Start token initialization
        start_int = vocab.vocab['<sos>']
        sos = torch.full((batch_size, 1), start_int, dtype=torch.long, device=device)
        output = [sos]
        
        # Initial embedding with normalization
        x = self.embedding_layer(sos)  

        # Track finished sequences
        finish = torch.zeros(batch_size, dtype=torch.bool, device=device)
        
        for _ in range(max_length):
            # Process through RNN with proper dimensions
            dim = x.size(2)
            x = x.view(-1, 1, dim)  # Reshape for batch processing
        
            dim = x.size(0)
            h0 = prop_embedding.view(-1)[:(self.rnn.num_layers * num_directions* batch_size * dim)].view(self.rnn.num_layers * num_directions, dim, batch_size)
            h0 = h0 + self.layer_norm_hidden(h0)            
            c0 = torch.zeros_like(h0)
            hidden = (h0, c0)            
                 
            # Calculate padding needed
            current_size = x.size(-1)
            padding_size = 512 - current_size

            # Pad the embedding to match RNN input size
            if padding_size > 0:
                padding = torch.zeros(batch_size, 1, padding_size, device=x.device)
                x = torch.cat([x, padding], dim=-1)  # Shape: [batch_size, 1, 512]

            x, hidden = self.rnn(x, hidden)
            
            # Apply attention maintaining batch dimension
            attn_out, _ = self.attention(x, x, x)
            
            # Get logits and apply temperature
            logits = self.linear(attn_out)
            logits = logits / temperature
            
            # Calculate probabilities with numerical stability
            probs = torch.softmax(logits.squeeze(1), dim=-1)
            probs = torch.nan_to_num(probs, 0.0)
            probs = torch.clamp(probs, 1e-10, 1.0)

            # Sample next token
            sampled = torch.multinomial(probs, 1)
            output.append(sampled)
            
            # Check for end tokens
            eos_sampled = (sampled == vocab.vocab['<sos>']).squeeze(-1)
            current_size = eos_sampled.numel()
            padding_size = finish.numel() - current_size

            # Pad the embedding to match RNN input size
            if padding_size > 0:
                padding = torch.zeros(padding_size, device=x.device)
                eos_sampled = torch.cat([eos_sampled, padding], dim=-1) 
            finish = torch.logical_or(finish, eos_sampled)
            
            if torch.all(finish):
                break
                
            # Prepare next input while maintaining batch dimension
            x = self.embedding_layer(sampled)
        del prop_embedding, h0, c0, hidden, x, attn_out, logits, probs, sampled  # Explicitly delete variables
        gc.collect()  # Call garbage collection
        
        return torch.cat(output, dim=1)
    def apply_attention(self, query, key, value):
        """Helper function for scaled dot-product attention"""
        # Scale dot products
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.size(-1))
        
        # Apply softmax
        attention_weights = torch.softmax(scores, dim=-1)
        
        # Get weighted sum
        output = torch.matmul(attention_weights, value)
        
        return output, attention_weights

    # Enhanced structural similarity calculation
    def calculate_enhanced_similarity(self, mol1, mol2):
        # Multiple fingerprint types for better structural comparison
        if isinstance(mol1, str):
            mol1 = Chem.MolFromSmiles(mol1)
        if isinstance(mol2, str):
            mol2 = Chem.MolFromSmiles(mol2)
        
        # Check if molecules are valid
        if mol1 is None or mol2 is None:
            return 0.0  # Return minimum similarity for invalid molecules
        fp_types = ['morgan', 'maccs', 'topological']
        similarity_scores = []
        
        for fp_type in fp_types:
            if fp_type == 'morgan':
                fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, 2, 2048)
                fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, 2, 2048)
            elif fp_type == 'maccs':
                fp1 = MACCSkeys.GenMACCSKeys(mol1)
                fp2 = MACCSkeys.GenMACCSKeys(mol2)
            else:
                fp1 = Chem.RDKFingerprint(mol1)
                fp2 = Chem.RDKFingerprint(mol2)
            
            similarity_scores.append(DataStructs.TanimotoSimilarity(fp1, fp2))
        
        return np.mean(similarity_scores)
    
    def property_prediction_loss(self, preds,properties, gen_mol, target_mol, epoch):
                
        # Calculate padding needed
        
        current_size = preds.view(-1).size(0)
        padding_size = (512*19) - current_size  

        # Pad the embedding to match RNN input size
        if padding_size > 0:
            padding = torch.zeros(padding_size, device=preds.device)
            preds = torch.cat([preds, padding], dim=-1)  # Preds now has enough elements to be of shape 512,19 

        predicted_properties = preds[:(512*19)].reshape(512, 19)
        predicted_properties = torch.nan_to_num(predicted_properties, 0.0)
        predicted_properties = torch.clamp(predicted_properties, -100, 100)

        # Ensure properties is in a reasonable range to avoid nan values
        properties = torch.nan_to_num(properties, 0.0)
        properties = torch.clamp(properties, -100, 100)
        # Reshape properties to match predictions while maintaining property dimensions       
        properties = properties.squeeze(0)
            
        # Calculate property loss
        # print(f"PREDICTED PROPERTES: {predicted_properties}; PROPERTIES: {properties}")
        # property_loss = (nn.MSELoss(reduction='mean')(predicted_properties, properties))
        property_weights = torch.tensor([
            0.15,  # mw - Critical for drug-like properties
            0.12,  # polararea - Important for membrane permeability
            0.05,  # complexity - Less critical for matching
            0.12,  # xlogp - Critical for absorption
            0.15,  # heavycnt - Key structural feature of Adagrasib
            0.08,  # hbonddonor - Important for binding
            0.08,  # hbondacc - Important for binding
            0.10,  # rotbonds - Critical for conformational flexibility
            0.02,  # exactmass - Less important for matching
            0.02,  # monoisotopicmass - Less important for matching
            0.03,  # charge - Moderately important for binding
            0.02,  # covalentunitcnt - Less critical
            0.01,  # isotopeatomcnt - Not critical for Adagrasib
            0.05,  # totalatomstereocnt - Important for 3D structure
            0.04,  # definedatomstereocnt - Important for chirality
            0.01,  # undefinedatomstereocnt - Less important
            0.03,  # totalbondstereocnt - Moderate importance
            0.04,  # definedbondstereocnt - Important for E/Z geometry
            0.01   # undefinedbondstereocnt - Less important
        ]).to(predicted_properties.device)
               

        # predicted_properties = predicted_properties.view(-1)[:(512*19)].reshape(512,19)
        property_loss = torch.mean((property_weights * (predicted_properties - properties))**2)
        property_loss = property_loss / (torch.var(properties) + 1e-8)  # Normalize by variance
        # print(f"PROPERTY LOSS: {property_loss}")
        structural_loss = 1 - self.calculate_enhanced_similarity(gen_mol, target_mol)
        # print(f"STRUCTURAL LOSS: {structural_loss}")
        # Add reinforcement learning reward for desired properties
        property_reward = torch.clamp(self.calculate_property_reward(predicted_properties, properties), 0, 1)
        # print(f"PROPERTY REWARD: {property_reward}")
        # Weighted combination of losses
        total_loss = (
            0.4 * property_loss + 
            0.4 * structural_loss + 
            0.2 * (1 - property_reward)
        )
        # print(f"TOTAL LOSS: {total_loss}")
        return (total_loss)
    def property_prediction_loss_finetuning(self, preds,properties, gen_mol, target_mol):
                
        # Calculate padding needed
        
        # current_size = preds.view(-1).size(0)
        # padding_size = (512*19) - current_size

        # # Pad the embedding to match RNN input size
        # if padding_size > 0:
        #     padding = torch.zeros(padding_size, device=preds.device)
        #     preds = torch.cat([preds, padding], dim=-1)  # Preds now has enough elements to be of shape 512,19 

        predicted_properties = preds[:(56*19)].reshape(56, 19)
        predicted_properties = torch.nan_to_num(predicted_properties, 0.0)
        predicted_properties = torch.clamp(predicted_properties, -100, 100)

        # Ensure properties is in a reasonable range to avoid nan values
        properties = torch.nan_to_num(properties, 0.0)
        properties = torch.clamp(properties, -100, 100)
        # Reshape properties to match predictions while maintaining property dimensions       
        properties = properties.squeeze(0)
            
        # Calculate property loss
        # print(f"PREDICTED PROPERTES: {predicted_properties}; PROPERTIES: {properties}")
        # property_loss = (nn.MSELoss(reduction='mean')(predicted_properties, properties))
        property_weights = torch.tensor([
            0.15,  # mw - Critical for drug-like properties
            0.12,  # polararea - Important for membrane permeability
            0.05,  # complexity - Less critical for matching
            0.12,  # xlogp - Critical for absorption
            0.15,  # heavycnt - Key structural feature of Adagrasib
            0.08,  # hbonddonor - Important for binding
            0.08,  # hbondacc - Important for binding
            0.10,  # rotbonds - Critical for conformational flexibility
            0.02,  # exactmass - Less important for matching
            0.02,  # monoisotopicmass - Less important for matching
            0.03,  # charge - Moderately important for binding
            0.02,  # covalentunitcnt - Less critical
            0.01,  # isotopeatomcnt - Not critical for Adagrasib
            0.05,  # totalatomstereocnt - Important for 3D structure
            0.04,  # definedatomstereocnt - Important for chirality
            0.01,  # undefinedatomstereocnt - Less important
            0.03,  # totalbondstereocnt - Moderate importance
            0.04,  # definedbondstereocnt - Important for E/Z geometry
            0.01   # undefinedbondstereocnt - Less important
        ]).to(predicted_properties.device)
               

        print(f"PROPERTIES: {properties.size()}; PREDICTED PROPERTIES: {predicted_properties.size()}")
        # predicted_properties = predicted_properties.view(-1)[:(512*19)].reshape(512,19)
        property_loss = torch.mean((property_weights * (predicted_properties - properties))**2)
        property_loss = property_loss / (torch.var(properties) + 1e-8)  # Normalize by variance
        # print(f"PROPERTY LOSS: {property_loss}")
        structural_loss = 1 - self.calculate_enhanced_similarity(gen_mol, target_mol)
        # print(f"STRUCTURAL LOSS: {structural_loss}")
        # Add reinforcement learning reward for desired properties
        property_reward = torch.clamp(self.calculate_property_reward(predicted_properties, properties), 0, 1)
        # print(f"PROPERTY REWARD: {property_reward}")
        # Weighted combination of losses
        total_loss = (
            0.4 * property_loss + 
            0.4 * structural_loss + 
            0.2 * (1 - property_reward)
        )
        # print(f"TOTAL LOSS: {total_loss}")
        return (total_loss)
    def calculate_property_reward_finetuning(self, predicted_properties, target_properties):
        """
        Calculates reward score for batched property predictions
        predicted_properties: tensor of shape [batch_size, num_properties]
        target_properties: tensor of shape [batch_size, num_properties]
        """
        # Define property importance weights (same order as tensor columns)
        property_weights = torch.tensor([
            0.15,  # mw - Critical for drug-like properties
            0.12,  # polararea - Important for membrane permeability
            0.05,  # complexity - Less critical for matching
            0.12,  # xlogp - Critical for absorption
            0.15,  # heavycnt - Key structural feature of Adagrasib
            0.08,  # hbonddonor - Important for binding
            0.08,  # hbondacc - Important for binding
            0.10,  # rotbonds - Critical for conformational flexibility
            0.02,  # exactmass - Less important for matching
            0.02,  # monoisotopicmass - Less important for matching
            0.03,  # charge - Moderately important for binding
            0.02,  # covalentunitcnt - Less critical
            0.01,  # isotopeatomcnt - Not critical for Adagrasib
            0.05,  # totalatomstereocnt - Important for 3D structure
            0.04,  # definedatomstereocnt - Important for chirality
            0.01,  # undefinedatomstereocnt - Less important
            0.03,  # totalbondstereocnt - Moderate importance
            0.04,  # definedbondstereocnt - Important for E/Z geometry
            0.01   # undefinedbondstereocnt - Less important
        ]).to(predicted_properties.device)
        # Calculate tolerances for each property (±10%)
        tolerances = torch.abs(target_properties) * 0.1
        tolerances = torch.clamp(tolerances, min=1e-8)  # Ensure tolerances are not zero
       
        lower_bounds = target_properties - tolerances
        upper_bounds = target_properties + tolerances
        
        # Calculate distances from acceptable ranges
        distances = torch.where(
            (predicted_properties >= lower_bounds) & (predicted_properties <= upper_bounds),
            torch.zeros_like(predicted_properties),
            torch.min(
                torch.abs(predicted_properties - lower_bounds),
                torch.abs(predicted_properties - upper_bounds)
            )
        )
        
        # Calculate property-specific rewards using vectorized operations
        property_rewards = torch.where(
            distances == 0,
            torch.ones_like(predicted_properties),
            torch.exp(-distances / tolerances)
        )
        
        # Calculate weighted rewards
        batch_rewards = torch.sum(property_rewards * property_weights, dim=1)
        
        self.prev_properties = predicted_properties
        batch_rewards = torch.nan_to_num(batch_rewards, 0.0)
        return batch_rewards.mean()
    def calculate_property_reward(self, predicted_properties, target_properties):
        """
        Calculates reward score for batched property predictions
        predicted_properties: tensor of shape [batch_size, num_properties]
        target_properties: tensor of shape [batch_size, num_properties]
        """
        # Define property importance weights (same order as tensor columns)
        property_weights = torch.tensor([
            0.15,  # mw - Critical for drug-like properties
            0.12,  # polararea - Important for membrane permeability
            0.05,  # complexity - Less critical for matching
            0.12,  # xlogp - Critical for absorption
            0.15,  # heavycnt - Key structural feature of Adagrasib
            0.08,  # hbonddonor - Important for binding
            0.08,  # hbondacc - Important for binding
            0.10,  # rotbonds - Critical for conformational flexibility
            0.02,  # exactmass - Less important for matching
            0.02,  # monoisotopicmass - Less important for matching
            0.03,  # charge - Moderately important for binding
            0.02,  # covalentunitcnt - Less critical
            0.01,  # isotopeatomcnt - Not critical for Adagrasib
            0.05,  # totalatomstereocnt - Important for 3D structure
            0.04,  # definedatomstereocnt - Important for chirality
            0.01,  # undefinedatomstereocnt - Less important
            0.03,  # totalbondstereocnt - Moderate importance
            0.04,  # definedbondstereocnt - Important for E/Z geometry
            0.01   # undefinedbondstereocnt - Less important
        ]).to(predicted_properties.device)

        # Calculate tolerances for each property (±10%)
        tolerances = torch.abs(target_properties) * 0.1
        tolerances = torch.clamp(tolerances, min=1e-8)  # Ensure tolerances are not zero
       
        lower_bounds = target_properties - tolerances
        upper_bounds = target_properties + tolerances
        
        # Calculate distances from acceptable ranges
        distances = torch.where(
            (predicted_properties >= lower_bounds) & (predicted_properties <= upper_bounds),
            torch.zeros_like(predicted_properties),
            torch.min(
                torch.abs(predicted_properties - lower_bounds),
                torch.abs(predicted_properties - upper_bounds)
            )
        )
        
        # Calculate property-specific rewards using vectorized operations
        property_rewards = torch.where(
            distances == 0,
            torch.ones_like(predicted_properties),
            torch.exp(-distances / tolerances)
        )
        
        # Calculate weighted rewards
        batch_rewards = torch.sum(property_rewards * property_weights, dim=1)
        
        # Add sequence consistency if previous properties exist
        if hasattr(self, 'prev_properties'):
            consistency_scores = self.evaluate_sequence_consistency(
                predicted_properties,
                self.prev_properties
            )
            batch_rewards *= (1.0 + 0.2 * consistency_scores)
        
        self.prev_properties = predicted_properties
        batch_rewards = torch.nan_to_num(batch_rewards, 0.0)
        return batch_rewards.mean()

    def evaluate_sequence_consistency(self, current_props, previous_props):
        """
        Evaluates property change consistency for batched predictions
        current_props: tensor of shape [batch_size, num_properties]
        previous_props: tensor of shape [batch_size, num_properties]
        """
        # Calculate property changes
        property_changes = current_props - previous_props
        
        # Calculate consistency scores using smooth transitions
        consistency_scores = 1.0 / (1.0 + torch.abs(property_changes))
        
        # Average across properties for each batch
        batch_consistency = torch.mean(consistency_scores, dim=1)
        
        return batch_consistency
