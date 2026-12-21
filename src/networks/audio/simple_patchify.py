# ViT ImageEmbedding with patch
import torch
import torch.nn as nn
import collections


class ViTPatchEmbeddings(nn.Module):
    """
    This class turns `pixel_values` of shape `(batch_size, num_channels, height, width)` into the initial
    `hidden_states` (patch embeddings) of shape `(batch_size, seq_length, hidden_size)` to be consumed by a
    Transformer.
    """

    def __init__(self, patch_size: tuple[int, int], num_channels: int, hidden_size: int, downscale_factor: int = 1):
        super().__init__()
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.hidden_size = hidden_size
        self.downscale_factor = downscale_factor
        self.projection = nn.Conv2d(num_channels, hidden_size, kernel_size=patch_size, stride=patch_size)

    def forward(self, pixel_values: torch.Tensor, interpolate_pos_encoding: bool = False) -> torch.Tensor:
        batch_size, num_channels, height, width = pixel_values.shape
        if num_channels != self.num_channels:
            raise ValueError(
                "Make sure that the channel dimension of the pixel values match with the one set in the configuration."
                f" Expected {self.num_channels} but got {num_channels}."
            )
        embeddings = self.projection(pixel_values).flatten(2).transpose(1, 2)
        embeddings = embeddings[:, ::self.downscale_factor, :]
        return embeddings


class FineViTPatchEmbeddings(ViTPatchEmbeddings):
    def __init__(
        self,
        in_dim: int = None,
        out_dim: int = None,
        precomputed_lms: bool = True,
        # spectrogram frontend params — only used when precomputed_lms=False
        sample_rate: int = 44100,
        n_fft: int = 1024,
        win_length: int = 1024,
        n_mels: int = 64,
        hop_length: int = 480,
        fmin: float = 50.,
        fmax: float = 14000.,
        amin: float = 1e-10,
        natural_log: bool = False,
        norm_stats: tuple[float, float] | None = None,
        mel_fp32: bool = False,  # SpectrogramFrontend: fp32 mel (log floor 1.2e-7) even under bf16 autocast
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hop_length, self.n_mels = hop_length, n_mels  # patch geometry (MJEMPA's padding mask)
        # Project from hidden_size (base output) to out_dim
        # If in_dim is provided and different from hidden_size, use it as the source dimension
        source_dim = in_dim if in_dim is not None else self.hidden_size
        self.projection_out = nn.Linear(source_dim, out_dim) if out_dim is not None and source_dim != out_dim else None

        if not precomputed_lms:
            from src.networks.audio.frontend import SpectrogramFrontend
            self.frontend: nn.Module = SpectrogramFrontend(
                sample_rate=sample_rate,
                n_fft=n_fft,
                win_length=win_length,
                n_mels=n_mels,
                hop_length=hop_length,
                fmin=fmin,
                fmax=fmax,
                amin=amin,
                natural_log=natural_log,
                norm_stats=norm_stats,
                mel_fp32=mel_fp32,
            )
        else:
            self.frontend = None

        self.skip_frontend: bool = False

    def forward(self, pixel_values: torch.Tensor, interpolate_pos_encoding: bool = False, return_dict: bool = True) -> torch.Tensor:
        if self.frontend is not None and not self.skip_frontend:
            pixel_values = self.frontend(pixel_values)
        out = super().forward(pixel_values, interpolate_pos_encoding)
        return self.projection_out(out) if self.projection_out else out
