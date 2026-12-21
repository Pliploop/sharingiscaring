# A simpleTokenizerEmbedding layer that takes in a huggingface Tokenizer and embeds the tokens into a fixed-size embedding

import torch
import torch.nn as nn
from transformers import AutoTokenizer
import logging

class SimpleTokenizerEmbedding(nn.Module):
    def __init__(self, tokenizer_name: str, embedding_dim: int, max_length: int = 128, padding: str = "longest"):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
        self.embedding_dim = embedding_dim
        self.max_length = max_length
        self.padding = padding
        self.embedding = nn.Embedding(len(self.tokenizer), embedding_dim)
        self.register_buffer("_device", torch.zeros(1), persistent=False)

    def forward(self, tokens: torch.Tensor, return_dict: bool = True) -> torch.Tensor:
        if isinstance(tokens, str) or isinstance(tokens, list):
            tokens = self.tokenizer(tokens, return_tensors="pt", padding=self.padding, truncation=True, max_length=self.max_length)
            tokens = tokens.to(self._device.device)
        if torch.is_tensor(tokens):
            input_ids = tokens
            attention_mask = torch.ones_like(tokens)
        else:
            input_ids = tokens["input_ids"]
            attention_mask = tokens.get("attention_mask")
            if attention_mask is None:
                logging.warning("Tokenizer did not return an attention mask, defaulting to all ones.")
                attention_mask = torch.ones_like(input_ids)

        embeddings = self.embedding(input_ids)
        if not return_dict:
            return embeddings
        return {
            "fine": embeddings,
            "pooled": embeddings.mean(dim=-2),
            "attention_mask": attention_mask,
        }


class FineSimpleTokenizerEmbedding(SimpleTokenizerEmbedding):
    def __init__(self, in_dim: int = None, out_dim: int = None, *args, **kwargs):
        super(FineSimpleTokenizerEmbedding, self).__init__(*args, **kwargs)
        # Project from embedding_dim (base output) to out_dim
        # If in_dim is provided and different from embedding_dim, use it as the source dimension
        source_dim = in_dim if in_dim is not None else self.embedding_dim
        self.projection = nn.Linear(source_dim, out_dim) if out_dim is not None and source_dim != out_dim else None

    def forward(self, tokens: torch.Tensor, return_dict = True) -> torch.Tensor:
        out = super(FineSimpleTokenizerEmbedding, self).forward(tokens, return_dict=True)
        fine = self.projection(out["fine"]) if self.projection else out["fine"]
        if not return_dict:
            return fine
        return {
            "fine": fine,
            "pooled": fine.mean(dim=-2),
            "attention_mask": out.get("attention_mask"),
        }
