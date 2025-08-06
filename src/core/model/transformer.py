"""
Living-LLM: Custom 1B Parameter Transformer Architecture
Built from scratch for continuous learning and evolution capabilities.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, List, Tuple
import math
from dataclasses import dataclass

from ..attention.multi_head_attention import MultiHeadAttention
from ..layers.feed_forward import FeedForwardNetwork
from ..layers.layer_norm import LayerNorm
from ..layers.embedding import PositionalEmbedding
from ..utils.activation import get_activation_function


@dataclass
class LivingLLMConfig:
    """Configuration for Living-LLM model architecture."""
    
    # Model dimensions
    vocab_size: int = 50432  # Expandable vocabulary
    hidden_size: int = 2048  # Main hidden dimension
    num_hidden_layers: int = 24  # Number of transformer layers
    num_attention_heads: int = 16  # Multi-head attention heads
    intermediate_size: int = 8192  # Feed-forward intermediate size
    max_position_embeddings: int = 4096  # Maximum sequence length
    
    # Activation and normalization
    activation_function: str = "gelu_new"  # Activation function
    layer_norm_epsilon: float = 1e-6  # Layer norm epsilon
    
    # Dropout and regularization
    hidden_dropout_prob: float = 0.1  # Hidden layer dropout
    attention_probs_dropout_prob: float = 0.1  # Attention dropout
    
    # Evolution-specific parameters
    evolution_enabled: bool = True  # Enable evolutionary capabilities
    adaptation_rate: float = 0.01  # Rate of architectural adaptation
    memory_bank_size: int = 1024  # Episodic memory size
    
    # Training parameters
    gradient_checkpointing: bool = True  # Enable gradient checkpointing
    mixed_precision: bool = True  # Enable mixed precision training
    
    # Continuous learning parameters
    continuous_learning: bool = True  # Enable continuous learning
    knowledge_distillation: bool = True  # Enable teacher distillation
    web_learning: bool = True  # Enable web content learning


class TransformerBlock(nn.Module):
    """Single transformer block with evolutionary enhancements."""
    
    def __init__(self, config: LivingLLMConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.config = config
        
        # Self-attention mechanism
        self.attention = MultiHeadAttention(
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            dropout_prob=config.attention_probs_dropout_prob,
            layer_idx=layer_idx
        )
        
        # Feed-forward network
        self.feed_forward = FeedForwardNetwork(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            activation=config.activation_function,
            dropout_prob=config.hidden_dropout_prob
        )
        
        # Layer normalization
        self.attention_norm = LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.ff_norm = LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        
        # Evolution-specific components
        if config.evolution_enabled:
            self.adaptation_weights = nn.Parameter(torch.ones(1))
            self.specialization_gate = nn.Parameter(torch.zeros(config.hidden_size))
            
        # Dropout layers
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        use_cache: bool = False,
        output_attentions: bool = False,
        **kwargs
    ) -> Tuple[torch.Tensor, ...]:
        """Forward pass through transformer block."""
        
        # Self-attention with residual connection
        residual = hidden_states
        hidden_states = self.attention_norm(hidden_states)
        
        attention_outputs = self.attention(
            hidden_states,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
            output_attentions=output_attentions
        )
        
        attention_output = attention_outputs[0]
        
        # Apply evolutionary adaptation if enabled
        if self.config.evolution_enabled and hasattr(self, 'adaptation_weights'):
            attention_output = attention_output * self.adaptation_weights
            
        # Residual connection and dropout
        hidden_states = residual + self.dropout(attention_output)
        
        # Feed-forward network with residual connection
        residual = hidden_states
        hidden_states = self.ff_norm(hidden_states)
        ff_output = self.feed_forward(hidden_states)
        
        # Apply specialization gate if enabled
        if self.config.evolution_enabled and hasattr(self, 'specialization_gate'):
            ff_output = ff_output * torch.sigmoid(self.specialization_gate)
            
        hidden_states = residual + self.dropout(ff_output)
        
        outputs = (hidden_states,) + attention_outputs[1:]  # Add attentions if outputted
        return outputs


class LivingLLMModel(nn.Module):
    """
    Living-LLM: A revolutionary 1B parameter transformer that can evolve
    and learn continuously from multiple sources.
    """
    
    def __init__(self, config: LivingLLMConfig):
        super().__init__()
        self.config = config
        
        # Token and position embeddings
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = PositionalEmbedding(
            config.max_position_embeddings,
            config.hidden_size
        )
        
        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerBlock(config, i) for i in range(config.num_hidden_layers)
        ])
        
        # Final layer norm
        self.final_norm = LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        
        # Output projection for language modeling
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Tie token embeddings with output projection
        self.tie_weights()
        
        # Evolution-specific components
        if config.evolution_enabled:
            self.evolution_memory = nn.Parameter(
                torch.zeros(config.memory_bank_size, config.hidden_size)
            )
            self.memory_attention = nn.MultiheadAttention(
                config.hidden_size, config.num_attention_heads, batch_first=True
            )
            
        # Continuous learning components
        if config.continuous_learning:
            self.learning_rate_adapter = nn.Parameter(torch.ones(1))
            self.knowledge_gate = nn.Parameter(torch.zeros(config.hidden_size))
            
        # Initialize weights
        self.apply(self._init_weights)
        
        # Calculate and log model size
        self._log_model_info()
    
    def tie_weights(self):
        """Tie token embeddings with output projection to reduce parameters."""
        self.lm_head.weight = self.token_embedding.weight
    
    def _init_weights(self, module):
        """Initialize model weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)
    
    def _log_model_info(self):
        """Log model size and configuration."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        print(f"Living-LLM Model Information:")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Model size: {total_params * 4 / 1024**2:.2f} MB (fp32)")
        print(f"  Configuration: {self.config}")
    
    def get_input_embeddings(self):
        """Return input embeddings."""
        return self.token_embedding
    
    def set_input_embeddings(self, value):
        """Set input embeddings."""
        self.token_embedding = value
    
    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        labels: Optional[torch.LongTensor] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Forward pass through the model."""
        
        batch_size, seq_length = input_ids.shape
        device = input_ids.device
        
        # Create attention mask if not provided
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_length), device=device)
        
        # Create position IDs if not provided
        if position_ids is None:
            position_ids = torch.arange(seq_length, device=device).unsqueeze(0)
        
        # Token embeddings
        token_embeds = self.token_embedding(input_ids)
        
        # Position embeddings
        position_embeds = self.position_embedding(position_ids)
        
        # Combined embeddings
        hidden_states = token_embeds + position_embeds
        
        # Apply continuous learning gate if enabled
        if self.config.continuous_learning and hasattr(self, 'knowledge_gate'):
            hidden_states = hidden_states * torch.sigmoid(self.knowledge_gate)
        
        # Initialize past key values if using cache
        if use_cache and past_key_values is None:
            past_key_values = [None] * len(self.layers)
        
        # Store hidden states if requested
        all_hidden_states = [] if output_hidden_states else None
        all_attentions = [] if output_attentions else None
        
        # Pass through transformer layers
        for i, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
            
            # Gradient checkpointing during training
            if self.training and self.config.gradient_checkpointing:
                layer_outputs = torch.utils.checkpoint.checkpoint(
                    layer,
                    hidden_states,
                    attention_mask,
                    past_key_values[i] if past_key_values else None,
                    use_cache,
                    output_attentions
                )
            else:
                layer_outputs = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    past_key_value=past_key_values[i] if past_key_values else None,
                    use_cache=use_cache,
                    output_attentions=output_attentions
                )
            
            hidden_states = layer_outputs[0]
            
            if use_cache:
                past_key_values[i] = layer_outputs[-1]
            
            if output_attentions:
                all_attentions.append(layer_outputs[1])
        
        # Final layer norm
        hidden_states = self.final_norm(hidden_states)
        
        # Add final hidden state
        if output_hidden_states:
            all_hidden_states.append(hidden_states)
        
        # Language modeling head
        logits = self.lm_head(hidden_states)
        
        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        # Return comprehensive output
        return {
            'loss': loss,
            'logits': logits,
            'past_key_values': past_key_values if use_cache else None,
            'hidden_states': all_hidden_states,
            'attentions': all_attentions,
            'last_hidden_state': hidden_states
        }
    
    def generate(
        self,
        input_ids: torch.LongTensor,
        max_length: int = 512,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 50,
        do_sample: bool = True,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        **kwargs
    ) -> torch.LongTensor:
        """Generate text using the model."""
        
        batch_size = input_ids.shape[0]
        device = input_ids.device
        
        # Set default tokens
        if pad_token_id is None:
            pad_token_id = 0
        if eos_token_id is None:
            eos_token_id = 1
        
        # Initialize generation
        generated = input_ids
        past_key_values = None
        
        for _ in range(max_length - input_ids.shape[1]):
            # Forward pass
            outputs = self.forward(
                generated[:, -1:] if past_key_values else generated,
                past_key_values=past_key_values,
                use_cache=True
            )
            
            logits = outputs['logits'][:, -1, :]  # Get last token logits
            past_key_values = outputs['past_key_values']
            
            # Apply temperature
            logits = logits / temperature
            
            # Apply top-k filtering
            if top_k > 0:
                top_k_logits, top_k_indices = torch.topk(logits, top_k)
                logits = torch.full_like(logits, float('-inf'))
                logits.scatter_(1, top_k_indices, top_k_logits)
            
            # Apply top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Remove tokens with cumulative probability above threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')
            
            # Sample next token
            if do_sample:
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            
            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=-1)
            
            # Check for EOS token
            if (next_token == eos_token_id).all():
                break
        
        return generated
    
    def evolve(self, performance_metrics: Dict[str, float]) -> None:
        """Evolve the model architecture based on performance metrics."""
        if not self.config.evolution_enabled:
            return
        
        # Implement evolutionary logic here
        # This is a placeholder for the actual evolution implementation
        adaptation_strength = self.config.adaptation_rate
        
        # Update adaptation weights based on performance
        for layer in self.layers:
            if hasattr(layer, 'adaptation_weights'):
                # Simple evolution: adjust based on loss improvement
                improvement = performance_metrics.get('loss_improvement', 0.0)
                layer.adaptation_weights.data += adaptation_strength * improvement
    
    def save_checkpoint(self, path: str, metadata: Dict[str, Any] = None) -> None:
        """Save model checkpoint with metadata."""
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'config': self.config.__dict__,
            'metadata': metadata or {}
        }
        torch.save(checkpoint, path)
    
    @classmethod
    def load_checkpoint(cls, path: str) -> 'LivingLLMModel':
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location='cpu')
        config = LivingLLMConfig(**checkpoint['config'])
        model = cls(config)
        model.load_state_dict(checkpoint['model_state_dict'])
        return model


# Model size verification
def verify_model_size():
    """Verify that the model has approximately 1B parameters."""
    config = LivingLLMConfig()
    model = LivingLLMModel(config)
    
    total_params = sum(p.numel() for p in model.parameters())
    target_params = 1_000_000_000  # 1B parameters
    
    print(f"Target parameters: {target_params:,}")
    print(f"Actual parameters: {total_params:,}")
    print(f"Difference: {abs(total_params - target_params):,}")
    print(f"Within 5% of target: {abs(total_params - target_params) / target_params < 0.05}")
    
    return model


if __name__ == "__main__":
    # Verify model size on startup
    model = verify_model_size()