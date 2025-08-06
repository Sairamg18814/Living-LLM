"""
Multi-Head Attention mechanism with evolutionary enhancements for Living-LLM.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple
from ..utils.activation import get_activation_function


class MultiHeadAttention(nn.Module):
    """
    Multi-head attention with evolutionary enhancements and optimization
    for continuous learning scenarios.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        dropout_prob: float = 0.1,
        layer_idx: int = 0,
        use_bias: bool = True,
        attention_scale: Optional[float] = None
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.head_size = hidden_size // num_attention_heads
        self.layer_idx = layer_idx
        
        assert hidden_size % num_attention_heads == 0, \
            f"Hidden size {hidden_size} must be divisible by num_heads {num_attention_heads}"
        
        # Attention scale factor
        self.attention_scale = attention_scale or (self.head_size ** -0.5)
        
        # Linear projections for Q, K, V
        self.query = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.key = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        self.value = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        
        # Output projection
        self.output = nn.Linear(hidden_size, hidden_size, bias=use_bias)
        
        # Dropout layers
        self.attention_dropout = nn.Dropout(dropout_prob)
        self.output_dropout = nn.Dropout(dropout_prob)
        
        # Evolutionary enhancements
        self.evolution_gate = nn.Parameter(torch.ones(num_attention_heads))
        self.adaptive_scale = nn.Parameter(torch.ones(1))
        
        # Rotary Position Embedding (RoPE) for better positional encoding
        self.rotary_dim = self.head_size // 2
        self.register_buffer('inv_freq', self._compute_inv_freq())
        
        # Flash attention compatibility flag
        self.use_flash_attention = hasattr(F, 'scaled_dot_product_attention')
        
        # Initialize weights
        self._init_weights()
    
    def _compute_inv_freq(self) -> torch.Tensor:
        """Compute inverse frequencies for RoPE."""
        return 1.0 / (10000 ** (torch.arange(0, self.rotary_dim, 2).float() / self.rotary_dim))
    
    def _init_weights(self):
        """Initialize attention weights."""
        for module in [self.query, self.key, self.value, self.output]:
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def _apply_rotary_pos_emb(
        self, 
        x: torch.Tensor, 
        position_ids: torch.Tensor
    ) -> torch.Tensor:
        """Apply Rotary Position Embedding."""
        batch_size, seq_len, num_heads, head_dim = x.shape
        
        # Compute rotation angles
        position_ids_expanded = position_ids[:, :, None, None]
        freqs = position_ids_expanded * self.inv_freq[None, None, None, :]
        
        # Create rotation matrix
        cos_vals = freqs.cos()
        sin_vals = freqs.sin()
        
        # Split x into two halves for rotation
        x1 = x[..., :self.rotary_dim]
        x2 = x[..., self.rotary_dim:head_dim]
        
        if x1.shape[-1] > 0:  # Only apply if we have rotary dimensions
            # Apply rotation
            x1_rot = x1 * cos_vals - x2 * sin_vals
            x2_rot = x1 * sin_vals + x2 * cos_vals
            
            # Combine rotated and non-rotated parts
            if x.shape[-1] > self.rotary_dim * 2:
                x_rot = torch.cat([x1_rot, x2_rot, x[..., self.rotary_dim * 2:]], dim=-1)
            else:
                x_rot = torch.cat([x1_rot, x2_rot], dim=-1)
        else:
            x_rot = x
            
        return x_rot
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        output_attentions: bool = False
    ) -> Tuple[torch.Tensor, ...]:
        """Forward pass through multi-head attention."""
        
        batch_size, seq_len, _ = hidden_states.shape
        
        # Linear projections
        query_states = self.query(hidden_states)
        key_states = self.key(hidden_states)
        value_states = self.value(hidden_states)
        
        # Reshape for multi-head attention
        query_states = query_states.view(batch_size, seq_len, self.num_attention_heads, self.head_size)
        key_states = key_states.view(batch_size, seq_len, self.num_attention_heads, self.head_size)
        value_states = value_states.view(batch_size, seq_len, self.num_attention_heads, self.head_size)
        
        # Apply rotary position embeddings if position_ids provided
        if position_ids is not None:
            query_states = self._apply_rotary_pos_emb(query_states, position_ids)
            key_states = self._apply_rotary_pos_emb(key_states, position_ids)
        
        # Handle past key values for generation
        if past_key_value is not None:
            past_key, past_value = past_key_value
            key_states = torch.cat([past_key, key_states], dim=1)
            value_states = torch.cat([past_value, value_states], dim=1)
        
        # Update sequence length after concatenation
        kv_seq_len = key_states.shape[1]
        
        # Transpose for attention computation
        query_states = query_states.transpose(1, 2)  # [batch, heads, seq_len, head_dim]
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)
        
        # Prepare attention mask
        if attention_mask is not None:
            # Extend mask for past key values
            if past_key_value is not None:
                past_seq_len = past_key_value[0].shape[1]
                attention_mask = F.pad(attention_mask, (past_seq_len, 0), value=1.0)
            
            # Reshape mask for multi-head attention
            attention_mask = attention_mask[:, None, None, :].expand(
                batch_size, 1, seq_len, kv_seq_len
            )
            # Convert to attention bias (0 for attend, -inf for ignore)
            attention_mask = (1.0 - attention_mask) * torch.finfo(query_states.dtype).min
        
        # Compute attention
        if self.use_flash_attention and not output_attentions and attention_mask is None:
            # Use optimized flash attention when available
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                dropout_p=self.attention_dropout.p if self.training else 0.0,
                scale=self.attention_scale * self.adaptive_scale
            )
            attn_weights = None
        else:
            # Standard attention computation
            attention_scores = torch.matmul(query_states, key_states.transpose(-1, -2))
            attention_scores = attention_scores * self.attention_scale * self.adaptive_scale
            
            # Apply attention mask
            if attention_mask is not None:
                attention_scores = attention_scores + attention_mask
            
            # Softmax to get attention probabilities
            attn_weights = F.softmax(attention_scores, dim=-1, dtype=torch.float32).to(query_states.dtype)
            
            # Apply evolutionary gating
            evolution_gate_expanded = self.evolution_gate.view(1, -1, 1, 1)
            attn_weights = attn_weights * torch.sigmoid(evolution_gate_expanded)
            
            # Apply dropout
            attn_weights = self.attention_dropout(attn_weights)
            
            # Apply attention to values
            attn_output = torch.matmul(attn_weights, value_states)
        
        # Transpose back and reshape
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)
        
        # Final output projection
        attn_output = self.output(attn_output)
        attn_output = self.output_dropout(attn_output)
        
        # Prepare outputs
        outputs = (attn_output,)
        
        if output_attentions:
            outputs += (attn_weights,)
        
        if use_cache:
            outputs += ((key_states, value_states),)
        
        return outputs
    
    def evolve_attention_patterns(self, performance_feedback: torch.Tensor):
        """Evolve attention patterns based on performance feedback."""
        # Update evolution gate based on performance
        with torch.no_grad():
            feedback_norm = performance_feedback / (performance_feedback.norm() + 1e-8)
            self.evolution_gate.data += 0.01 * feedback_norm
            self.evolution_gate.data.clamp_(0.1, 2.0)  # Keep reasonable bounds
    
    def get_attention_statistics(self) -> dict:
        """Get statistics about attention patterns for monitoring."""
        return {
            'evolution_gate_mean': self.evolution_gate.mean().item(),
            'evolution_gate_std': self.evolution_gate.std().item(),
            'adaptive_scale': self.adaptive_scale.item(),
            'head_size': self.head_size,
            'num_heads': self.num_attention_heads
        }


class SparseMultiHeadAttention(MultiHeadAttention):
    """
    Sparse variant of multi-head attention for efficiency in long sequences.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        sparsity_ratio: float = 0.1,
        block_size: int = 64,
        **kwargs
    ):
        super().__init__(hidden_size, num_attention_heads, **kwargs)
        
        self.sparsity_ratio = sparsity_ratio
        self.block_size = block_size
        
        # Learnable sparsity patterns
        self.sparsity_patterns = nn.Parameter(
            torch.rand(num_attention_heads, 1, 1) * sparsity_ratio
        )
    
    def _create_sparse_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Create sparse attention mask."""
        # Create block-sparse pattern
        num_blocks = seq_len // self.block_size + 1
        mask = torch.zeros(seq_len, seq_len, device=device)
        
        # Add diagonal blocks
        for i in range(0, seq_len, self.block_size):
            end_i = min(i + self.block_size, seq_len)
            mask[i:end_i, i:end_i] = 1.0
        
        # Add random sparse connections
        random_mask = torch.rand(seq_len, seq_len, device=device) < self.sparsity_ratio
        mask = mask + random_mask.float()
        mask = torch.clamp(mask, 0.0, 1.0)
        
        return mask
    
    def forward(self, hidden_states: torch.Tensor, **kwargs) -> Tuple[torch.Tensor, ...]:
        """Forward pass with sparse attention."""
        seq_len = hidden_states.shape[1]
        
        # Create sparse mask for long sequences
        if seq_len > 512:  # Only use sparsity for long sequences
            sparse_mask = self._create_sparse_mask(seq_len, hidden_states.device)
            if kwargs.get('attention_mask') is not None:
                kwargs['attention_mask'] = kwargs['attention_mask'] * sparse_mask
            else:
                kwargs['attention_mask'] = sparse_mask
        
        return super().forward(hidden_states, **kwargs)