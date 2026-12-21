from dataclasses import dataclass
import torch
import logging

log = logging.getLogger(__name__)


class EmbeddingsCache:
    def __init__(self, max_length: int = None, store_on_gpu: bool = False):
        r"""Lazily instantiated cache for averaged embeddings.
        `self.s` stores the current per-track sums of embeddings,
        while `self.n` contains the number of embeddings processed,
        so that the averaged embedding is simply `self.s / self.n`.
        The cool thing is that since it only sums, gathering across 
        multiple devices does not increase space complexity.
        
        Args:
            max_length (int): maximal size of the cache.
                Should be equal to the length of the validation set.
            store_on_cpu (bool): whether cache should be stored in GPU memory.
                Faster but uses more GPU memory.
        """
        self.max_length = max_length
        self.store_on_gpu = store_on_gpu

        self.s = None
        self.n = None
        self._embeddings = None
        self._device = None

    @property
    def embeddings(self) -> torch.Tensor:
        r"""get_embeddings involves inter-GPU communication, so we store its result in a cached property"""
        if self._embeddings is None:
            self._embeddings = self.get_embeddings()
        return self._embeddings
    
    def add(self, indices: torch.LongTensor, x: torch.Tensor):
        device = x.device if self.store_on_gpu else torch.device("cpu")
        if self.s is None:
            self.s = torch.zeros(self.max_length, *x.shape[1:], dtype=x.dtype, device=device)
            self.n = torch.zeros(self.max_length, dtype=torch.long, device=device)
            self._device = x.device

        q, r = divmod(len(x), len(indices))

        assert r == 0, f"Got a weird combination of indices and embeddings. Embeddings shape: {x.shape}"

        if q > 1:
            indices = indices.repeat_interleave(q)

        indices = indices.to(device)
        
        # Validate indices are within bounds
        if indices.max() >= self.max_length or indices.min() < 0:
            log.error(f"Indices out of bounds: max={indices.max()}, min={indices.min()}, max_length={self.max_length}")
            raise ValueError(f"Indices out of bounds: max={indices.max()}, min={indices.min()}, max_length={self.max_length}")
        self.s.index_add_(0, indices, x.to(device))
        self.n.index_add_(0, indices, torch.ones_like(indices))
    
    def get_embeddings(self) -> torch.Tensor:
        if self.s is None:
            return None
        if torch.distributed.is_initialized():
            self.s = self.s.to(self._device)
            self.n = self.n.to(self._device)
            torch.distributed.all_reduce(self.s)
            torch.distributed.all_reduce(self.n)
            if not self.store_on_gpu:
                self.s = self.s.cpu()
                self.n = self.n.cpu()
        
        mask = self.n > 0
        if mask.any():
            return (self.s / self.n.unsqueeze(1))[mask]
        return None
    
    def reset(self):
        if self.s is None:
            return
        
        self.s.zero_()
        self.n.zero_()
        self._embeddings = None


@dataclass
class EmbeddingsDict:
    max_length: int

    def __post_init__(self):
        self._caches: dict[str, EmbeddingsCache] = {}

    def __getitem__(self, key: str) -> EmbeddingsCache:
        if key not in self._caches:
            self._caches[key] = EmbeddingsCache(max_length=self.max_length)
        return self._caches[key]

    def __contains__(self, key: str) -> bool:
        return key in self._caches

    def reset(self):
        for cache in self._caches.values():
            cache.reset()
