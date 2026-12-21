"""Spectrogram frontend for patch-based audio encoders.

Converts raw waveform to log-mel spectrogram (B, 1, F, T) compatible with
FineViTPatchEmbeddings and similar encoders that expect a 4-D image-like tensor
with frequency as height and time as width.

The output format deliberately matches the pre-computed .npy layout used by
AudioCSVDataset: (1, F, T) stored with time as the last axis, so that
FineViTPatchEmbeddings sees the exact same shape whether data comes from
disk or from a raw-audio stream.
"""

import logging

import torch
import torch.nn as nn
from nnAudio.features import MelSpectrogram

from src.networks.audio.htsat import ToLog

log = logging.getLogger(__name__)


class SpectrogramFrontend(nn.Module):
    """Converts raw waveform to log-mel spectrogram for patch-based encoders.

    Args:
        sample_rate: Audio sample rate in Hz. Default 44100 (matches HTSAT).
        n_fft: FFT size. Default 1024.
        win_length: Window length. Default 1024.
        n_mels: Number of mel filter-banks. Default 64.
        hop_length: Hop size in samples. Default 480.
        fmin: Minimum frequency for mel filter-bank. Default 50 Hz.
        fmax: Maximum frequency for mel filter-bank. Default 14000 Hz.
        amin: Floor value before log compression. Default 1e-10.
        window: Window function name. Default 'hann'.
        center: Whether to pad signal on both sides. Default True.
        pad_mode: Padding mode. Default 'reflect'.
        natural_log: If True, use ln(x + eps) matching the wav_to_lms.py
            preprocessing script. If False (default), use ToLog's 10·log10(x)
            dB scale matching the HTSAT frontend.
        norm_stats: optional (mean, std) of the log-mel, standardised on the way out (the npy pipeline's
            datamodule `norm_stats`).
        mel_fp32: compute the mel in fp32 whatever the autocast, so natural_log's floor is the fp32 eps (1.2e-7). Default
            False: under bf16 autocast the floor is bf16's eps (2^-7) and the quiet ~45 % of bins are flattened; every
            cmp checkpoint trained before 2026-11-25 expects that input (LEDGER 2026-11-25).
    """

    def __init__(
        self,
        sample_rate: int = 44100,
        n_fft: int = 1024,
        win_length: int = 1024,
        n_mels: int = 64,
        hop_length: int = 480,
        fmin: float = 50.,
        fmax: float = 14000.,
        amin: float = 1e-10,
        window: str = 'hann',
        center: bool = True,
        pad_mode: str = 'reflect',
        natural_log: bool = False,
        power: int = 2,
        norm_stats: tuple[float, float] | None = None,
        mel_fp32: bool = False,
    ):
        super().__init__()
        self.natural_log, self.mel_fp32 = natural_log, mel_fp32
        self.norm_stats = tuple(norm_stats) if norm_stats is not None else None
        self.spectrogram_extractor = MelSpectrogram(
            sr=sample_rate,
            n_fft=n_fft,
            win_length=win_length,
            n_mels=n_mels,
            hop_length=hop_length,
            window=window,
            center=center,
            pad_mode=pad_mode,
            fmin=fmin,
            fmax=fmax,
            power=power,
            verbose=False,
        )
        self.to_log = ToLog(amin=amin)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Convert waveform to log-mel spectrogram.

        Args:
            x: Raw waveform of shape (B, samples) or (B, 1, samples).
               Multi-channel inputs are averaged to mono.

        Returns:
            Log-mel spectrogram of shape (B, 1, F, T) where F = n_mels and
            T is the number of time frames.
        """
        
        if self.mel_fp32:
            with torch.autocast(x.device.type, enabled=False):
                return self._mel(x.float())
        return self._mel(x)

    def _mel(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.mean(dim=1)              # (B, 1, samples) -> (B, samples)
        x = self.spectrogram_extractor(x)  # (B, F, T)
        if self.natural_log:
            # Matches wav_to_lms.py: (x + eps).log()
            x = (x + torch.finfo(x.dtype).eps).log().unsqueeze(1)  # (B, 1, F, T)
        else:
            x = self.to_log(x)             # (B, 1, T, F)  — ToLog unsqueezes + transposes
            x = x.transpose(2, 3)          # (B, 1, F, T)
        if self.norm_stats is not None:
            x = (x - self.norm_stats[0]) / self.norm_stats[1]
        return x
