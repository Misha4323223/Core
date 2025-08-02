import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class RussianDialogueNet(nn.Module):
    """
    6-layer neural network for Russian dialogue processing
    """
    
    def __init__(self, vocab_size, embedding_dim=128, hidden_size=256, num_layers=6, dropout=0.1):
        super(RussianDialogueNet, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Positional encoding for better sequence understanding
        self.pos_encoding = PositionalEncoding(embedding_dim, dropout)
        
        # 6-layer architecture
        self.layers = nn.ModuleList()
        
        # Input projection layer (Layer 1)
        self.layers.append(nn.Linear(embedding_dim, hidden_size))
        
        # Hidden layers (Layers 2-5)
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_size, hidden_size))
        
        # Output projection layer (Layer 6)
        self.layers.append(nn.Linear(hidden_size, vocab_size))
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Layer normalization for better training stability
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_size) 
            for i in range(num_layers - 1)
        ])
        
        # Двухслойный LSTM для лучшего моделирования последовательностей
        self.lstm = nn.LSTM(
            hidden_size, 
            hidden_size, 
            num_layers=2,  # 2 LSTM слоя
            batch_first=True, 
            dropout=dropout,  # Теперь можно использовать dropout
            bidirectional=False
        )
        
        # Механизм внимания для лучшего понимания контекста
        self.attention = MultiHeadAttention(hidden_size, num_heads=8, dropout=dropout)
        
        # Дополнительный слой для обработки выхода LSTM
        self.lstm_output_norm = nn.LayerNorm(hidden_size)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight.data)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias.data)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight.data, mean=0, std=0.1)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if 'weight' in name:
                        torch.nn.init.xavier_uniform_(param.data)
                    elif 'bias' in name:
                        torch.nn.init.zeros_(param.data)
    
    def forward(self, input_ids, attention_mask=None):
        """
        Forward pass through the 6-layer network
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
        
        Returns:
            logits: Output logits [batch_size, seq_len, vocab_size]
        """
        batch_size, seq_len = input_ids.shape
        
        # Embedding layer
        x = self.embedding(input_ids)  # [batch_size, seq_len, embedding_dim]
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Layer 1: Input projection
        x = self.layers[0](x)  # [batch_size, seq_len, hidden_size]
        x = self.layer_norms[0](x)  # Apply norm after projection
        x = F.relu(x)
        x = self.dropout(x)
        
        # Layers 2-5: Hidden layers with residual connections
        for i in range(1, self.num_layers - 1):
            residual = x.clone()  # Create explicit copy
            layer_output = self.layers[i](x)
            
            # Apply layer norm if available
            if i < len(self.layer_norms):
                layer_output = self.layer_norms[i](layer_output)
            
            layer_output = F.relu(layer_output)
            layer_output = self.dropout(layer_output)
            
            # Residual connection - avoid inplace operations
            if residual.shape == layer_output.shape:
                x = torch.add(residual, layer_output)
            else:
                x = layer_output
        
        # Двухслойный LSTM для моделирования последовательностей
        lstm_input = x.clone()  # Create explicit copy
        lstm_out, _ = self.lstm(lstm_input)
        lstm_out = self.lstm_output_norm(lstm_out)
        x = torch.add(x, lstm_out)  # Residual connection - explicit operation
        
        # Механизм внимания для лучшего понимания контекста
        attention_input = x.clone()  # Create explicit copy
        if attention_mask is not None:
            # Convert attention mask to proper format
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attention_mask = (1.0 - attention_mask) * -10000.0
        
        attention_out = self.attention(attention_input, attention_input, attention_input, attention_mask)
        x = torch.add(x, attention_out)  # Residual connection - explicit operation
        
        # Layer 6: Output projection
        logits = self.layers[-1](x)  # [batch_size, seq_len, vocab_size]
        
        return logits
    
    def generate(self, input_ids, max_length=50, temperature=0.7, do_sample=True, top_k=50, top_p=0.9):
        """
        Улучшенная генерация текста с контролем качества
        
        Args:
            input_ids: Starting token IDs [1, seq_len]
            max_length: Maximum generation length
            temperature: Sampling temperature (0.1-1.0, меньше = консервативнее)
            do_sample: Whether to use sampling or greedy decoding
            top_k: Top-k sampling
            top_p: Nucleus sampling
        
        Returns:
            generated_ids: Generated token IDs
        """
        self.eval()
        generated = input_ids.clone()
        
        with torch.no_grad():
            for step in range(max_length):
                # Get model predictions
                outputs = self.forward(generated)
                next_token_logits = outputs[:, -1, :] / max(temperature, 0.1)
                
                if do_sample:
                    # Top-k filtering
                    if top_k > 0:
                        top_k_actual = min(top_k, next_token_logits.size(-1))
                        indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k_actual)[0][..., -1, None]
                        next_token_logits[indices_to_remove] = -float('inf')
                    
                    # Top-p (nucleus) sampling
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                        
                        # Remove tokens with cumulative probability above the threshold
                        sorted_indices_to_remove = cumulative_probs > top_p
                        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                        sorted_indices_to_remove[..., 0] = 0
                        
                        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                        next_token_logits[indices_to_remove] = -float('inf')
                    
                    # Sample from the distribution
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    # Greedy decoding
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                # Append to generated sequence - ensure proper dimensions
                if next_token.dim() == 1:
                    next_token = next_token.unsqueeze(0)  # Make it 2D [1, 1]
                generated = torch.cat([generated, next_token], dim=1)
                
                # Stop if EOS token, PAD token, or repeat detected
                token_val = next_token.item()
                if token_val in [0, 2, 3]:  # PAD, SOS, EOS
                    break
                
                # Stop if repeating the same token too much
                if step > 5:
                    last_tokens = generated[0, -3:].tolist()
                    if len(set(last_tokens)) <= 1:  # All same tokens
                        break
        
        return generated


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer-like architecture"""
    
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:x.size(1), :].transpose(0, 1)
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism"""
    
    def __init__(self, d_model, num_heads=8, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores += mask
        
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        output = torch.matmul(attention_weights, V)
        return output
    
    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)
        
        # Linear projections
        Q = self.w_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.w_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.w_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Apply attention
        attention_output = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # Concatenate heads
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, -1, self.d_model
        )
        
        # Final linear projection
        output = self.w_o(attention_output)
        
        return output


class DialogueLoss(nn.Module):
    """Custom loss function for dialogue training"""
    
    def __init__(self, vocab_size, ignore_index=0, label_smoothing=0.1):
        super(DialogueLoss, self).__init__()
        self.vocab_size = vocab_size
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing
        
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            label_smoothing=label_smoothing
        )
    
    def forward(self, logits, targets):
        """
        Calculate loss for dialogue training
        
        Args:
            logits: Model predictions [batch_size, seq_len, vocab_size]
            targets: Target token IDs [batch_size, seq_len]
        
        Returns:
            loss: Calculated loss
        """
        # Reshape for loss calculation
        logits = logits.view(-1, self.vocab_size)
        targets = targets.view(-1)
        
        loss = self.criterion(logits, targets)
        
        return loss
