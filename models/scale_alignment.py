import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaleAlignmentEmbedding(nn.Module):
    """Sampling-rate-aware Gaussian-window scale alignment for SEEG.

    Input:
        x: [B, C, T]
        fs: Native sampling frequency (scalar).

    Output:
        z: [B, C, K, D]
        K: Number of fixed-duration patches (60 by default).
        D: Embedding dimension (1024 by default).
    """

    def __init__(
        self,
        d_model=1024,
        freq_bins=128,
        time_bins=8,
        patch_seconds=1.0,
        context_seconds=60,
        f_max=128.0,
        stft_chunk=128,
    ):
        super().__init__()

        self.d_model = d_model
        self.freq_bins = freq_bins
        self.time_bins = time_bins
        self.patch_seconds = patch_seconds
        self.context_seconds = context_seconds
        self.f_max = f_max
        self.stft_chunk = stft_chunk

        self.conv_encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GELU(),
        )

        # Average over the aligned STFT time axis after CNN.
        self.projection = nn.Linear(64 * freq_bins, d_model)

    @staticmethod
    def _scalar_fs(fs):
        if torch.is_tensor(fs):
            if fs.numel() != 1:
                raise ValueError(
                    "ScaleAlignmentEmbedding currently expects "
                    "one sampling frequency per batch."
                )
            fs = fs.detach().cpu().item()

        return float(fs)

    @staticmethod
    def normalize_patches(x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        return (x - mean) / (std + 1e-6)

    @staticmethod
    def gaussian_window(win_length, device):
        """Create a symmetric Gaussian analysis window in FP32.

        The standard deviation is one-sixth of the window length.
        """
        n = torch.arange(
            win_length,
            device=device,
            dtype=torch.float32,
        )
        center = (win_length - 1) / 2.0
        sigma = win_length / 6.0
        return torch.exp(-0.5 * ((n - center) / sigma).square())

    def forward(self, x, fs):
        if x.ndim != 3:
            raise ValueError(
                f"Expected [B,C,T], got {tuple(x.shape)}"
            )

        B, C, T = x.shape
        fs = self._scalar_fs(fs)

        patch_size = int(round(fs * self.patch_seconds))
        K = int(round(self.context_seconds / self.patch_seconds))
        required_samples = K * patch_size

        if T < required_samples:
            raise ValueError(
