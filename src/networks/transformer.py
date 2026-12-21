import torch
import torch.nn as nn
import inspect
from transformers.models.ijepa.modeling_ijepa import IJepaLayer
from transformers.models.ijepa.configuration_ijepa import IJepaConfig


class IJepaBackbone(nn.Module):
    """
    IJepa transformer backbone for joint encoder.
    """
    
    def __init__(
        self,
        embed_dim: int,
        num_layers: int = 6,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "gelu",
        layer_norm_eps: float = 1e-5,
        dim_in: int = None,
        dim_out: int = None,
        torch_layers: bool = False,
    ):
        """
        Args:
            embed_dim: Embedding dimension
            num_layers: Number of transformer encoder layers
            num_heads: Number of attention heads
            dim_feedforward: Dimension of feedforward network
            dropout: Dropout probability
            activation: Activation function
            layer_norm_eps: Layer normalization epsilon
            dim_in: Input dimension. If provided and different from embed_dim, a projection layer will be added.
            dim_out: Output dimension. If provided and different from embed_dim, a projection layer will be added.
            torch_layers: pre-LN `nn.TransformerEncoderLayer`s instead of HF `IJepaLayer`s. IJepaLayer (transformers
                5.x) hard-codes `attention_mask=None`, so padding tokens were always attended to; the torch layers apply
                `attention_mask` (True = valid) as a key padding mask. Not checkpoint-compatible with the default.
        """
        super().__init__()
        
        # Create IJepaConfig for the layers
        config = IJepaConfig(
            hidden_size=embed_dim,
            num_attention_heads=num_heads,
            intermediate_size=dim_feedforward,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
            layer_norm_eps=layer_norm_eps,
            hidden_act=activation,
            _attn_implementation="eager",
            # Required fields with defaults (not used for sequence data)
            image_size=224,  # Not used, but required by config
            patch_size=16,  # Not used, but required by config
            num_channels=3,  # Not used, but required by config
            num_hidden_layers=num_layers,  # Used for consistency
        )
        
        # Projection layer if input dimension differs from embed_dim (optional)
        self.proj_in = nn.Linear(dim_in, embed_dim) if dim_in is not None and dim_in != embed_dim else None
        
        if torch_layers:
            self.layers = nn.ModuleList([
                nn.TransformerEncoderLayer(embed_dim, num_heads, dim_feedforward, dropout, activation,
                                           layer_norm_eps, batch_first=True, norm_first=True)
                for _ in range(num_layers)])
        else:
            self.layers = nn.ModuleList([IJepaLayer(config) for _ in range(num_layers)])
        self.torch_layers = torch_layers
        self.final_layer_norm = nn.LayerNorm(embed_dim, eps=1e-5)
        
        # Projection layer if output dimension differs from embed_dim (optional)
        self.proj_out = nn.Linear(embed_dim, dim_out) if dim_out is not None and dim_out != embed_dim else None
        
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.activation = activation
        self.layer_norm_eps = layer_norm_eps
        self.dim_in = dim_in
        self.dim_out = dim_out
    
    @staticmethod
    def _supports_attention_mask(module: nn.Module) -> bool:
        try:
            return "attention_mask" in inspect.signature(module.forward).parameters
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _unwrap_hidden_states(output: torch.Tensor | tuple[torch.Tensor, ...]) -> torch.Tensor:
        if isinstance(output, tuple):
            return output[0]
        return output

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Forward pass through the backbone.
        
        Args:
            x: Input sequence of shape (B, N, D)
        
        Returns:
            Encoded sequence of shape (B, N, embed_dim) or (B, N, dim_out) if proj_out is set
        """
        # Project input if dimension mismatch
        if self.proj_in is not None:
            x = self.proj_in(x)

        if self.torch_layers:
            pad = None if attention_mask is None else ~attention_mask.bool()
            for layer in self.layers:
                x = layer(x, src_key_padding_mask=pad)
            x = self.final_layer_norm(x)
            return self.proj_out(x) if self.proj_out is not None else x

        # Pass through IJepa layers
        for layer in self.layers:
            if attention_mask is not None and self._supports_attention_mask(layer):
                x = layer(x, attention_mask=attention_mask)
            else:
                x = layer(x)
            x = self._unwrap_hidden_states(x)
        
        x = self.final_layer_norm(x)
        
        # Project output if dimension mismatch
        if self.proj_out is not None:
            x = self.proj_out(x)
        
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        layer_norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_1 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.norm_2 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.norm_3 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        activation_layer = nn.GELU() if activation == "gelu" else nn.ReLU()
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, dim_feedforward),
            activation_layer,
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, embed_dim),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _to_key_padding_mask(mask: torch.Tensor | None, hidden_states: torch.Tensor) -> torch.Tensor | None:
        if mask is None:
            return None
        mask = mask.to(device=hidden_states.device)
        if mask.dtype != torch.bool:
            mask = mask > 0
        return ~mask

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        query_attention_mask: torch.Tensor | None = None,
        memory_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query_padding_mask = self._to_key_padding_mask(query_attention_mask, query)
        memory_padding_mask = self._to_key_padding_mask(memory_attention_mask, memory)

        self_attended, _ = self.self_attn(
            query=query,
            key=query,
            value=query,
            key_padding_mask=query_padding_mask,
            need_weights=False,  # weights unused: fused SDPA instead of materialised attention maps
        )
        query = self.norm_1(query + self_attended)

        cross_attended, _ = self.cross_attn(
            query=query,
            key=memory,
            value=memory,
            key_padding_mask=memory_padding_mask,
            need_weights=False,
        )
        query = self.norm_2(query + cross_attended)
        query = self.norm_3(query + self.ffn(query))
        return query


class CrossAttentionPredictor(nn.Module):
    def __init__(
        self,
        dim_in: int,
        memory_dim: int,
        embed_dim: int,
        num_layers: int = 4,
        num_heads: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "gelu",
        layer_norm_eps: float = 1e-5,
        dim_out: int | None = None,
    ):
        super().__init__()
        self.proj_in = nn.Linear(dim_in, embed_dim) if dim_in != embed_dim else None
        self.memory_proj = nn.Linear(memory_dim, embed_dim) if memory_dim != embed_dim else None
        self.layers = nn.ModuleList(
            [
                CrossAttentionBlock(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                    activation=activation,
                    layer_norm_eps=layer_norm_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_layer_norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.proj_out = nn.Linear(embed_dim, dim_out) if dim_out is not None and dim_out != embed_dim else None

        self.dim_in = dim_in
        self.memory_dim = memory_dim
        self.embed_dim = embed_dim
        self.dim_out = dim_out
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.activation = activation
        self.layer_norm_eps = layer_norm_eps

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        query_attention_mask: torch.Tensor | None = None,
        memory_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.proj_in is not None:
            query = self.proj_in(query)
        if self.memory_proj is not None:
            memory = self.memory_proj(memory)

        for layer in self.layers:
            query = layer(
                query,
                memory,
                query_attention_mask=query_attention_mask,
                memory_attention_mask=memory_attention_mask,
            )

        query = self.final_layer_norm(query)
        if self.proj_out is not None:
            query = self.proj_out(query)
        return query
