"""
CNN 1D model for profiled side-channel analysis on ASCON-128.

Architecture inspired by Zaid et al. (TCHES 2020), adapted for ASCON's
binary leakage model with support for variable trace lengths (POI windowing).
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv1D -> BatchNorm -> SELU -> AvgPool."""

    def __init__(self, in_ch, out_ch, kernel_size, pool_size=2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(out_ch),
            nn.SELU(),
            nn.AvgPool1d(pool_size),
        )

    def forward(self, x):
        return self.block(x)


class AsconCNN(nn.Module):
    """
    CNN for ASCON side-channel analysis (binary classification: bit = 0 or 1).

    Automatically adapts to the input trace length via dynamic FC size computation.
    Use 'unprotected' variant for unmasked traces and 'protected' for DOM-masked.
    """

    def __init__(self, trace_len, variant="unprotected", num_classes=2):
        super().__init__()
        self.trace_len = trace_len
        self.variant = variant
        self.num_classes = num_classes

        if variant == "unprotected":
            self.features = nn.Sequential(
                ConvBlock(1,  8,  kernel_size=1, pool_size=2),
                ConvBlock(8,  16, kernel_size=3, pool_size=2),
                ConvBlock(16, 32, kernel_size=3, pool_size=2),
                ConvBlock(32, 64, kernel_size=3, pool_size=2),
            )
            fc_in = self._fc_size(trace_len)
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(fc_in, 128),
                nn.SELU(),
                nn.Dropout(0.3),
                nn.Linear(128, num_classes),
            )
        elif variant == "protected":
            self.features = nn.Sequential(
                ConvBlock(1,   16,  kernel_size=1,  pool_size=2),
                ConvBlock(16,  32,  kernel_size=5,  pool_size=2),
                ConvBlock(32,  64,  kernel_size=5,  pool_size=2),
                ConvBlock(64,  128, kernel_size=5,  pool_size=2),
                ConvBlock(128, 128, kernel_size=3,  pool_size=2),
            )
            fc_in = self._fc_size(trace_len)
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(fc_in, 256), nn.SELU(), nn.Dropout(0.4),
                nn.Linear(256, 128),   nn.SELU(), nn.Dropout(0.3),
                nn.Linear(128, num_classes),
            )
        else:
            raise ValueError(f"Unknown variant: {variant}")

        self._init_weights()

    def _fc_size(self, trace_len):
        with torch.no_grad():
            return self.features(torch.zeros(1, 1, trace_len)).numel()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.classifier(self.features(x))


if __name__ == "__main__":
    for tl, var in [(600, "unprotected"), (1408, "protected")]:
        m = AsconCNN(trace_len=tl, variant=var)
        p = sum(p.numel() for p in m.parameters())
        out = m(torch.randn(2, tl))
        print(f"{var} trace_len={tl}: {p:,} params, output={out.shape}")