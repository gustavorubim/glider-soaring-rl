"""
U-Net architecture for thermal prediction.

A modified U-Net that works with small input grids (18x12).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Double convolution block: (Conv -> BN -> ReLU) x 2."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: int = None,
    ):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels

        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downsampling block: MaxPool -> DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upsampling block: Upsample -> Concat -> DoubleConv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bilinear: bool = True,
    ):
        super().__init__()

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2
            )
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        # Handle size mismatch from odd dimensions
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])

        # Concatenate skip connection
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """Output convolution: 1x1 conv to output channels."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class ThermalUNet(nn.Module):
    """
    U-Net for thermal probability prediction.

    Modified for small input grids (18x12):
    - Uses fewer downsampling levels
    - Smaller base feature count option
    - Bilinear upsampling by default

    Input: (B, C, H, W) where C = number of weather channels
    Output: (B, 1, H, W) probability map in [0, 1]
    """

    def __init__(
        self,
        in_channels: int = 21,
        out_channels: int = 1,
        base_features: int = 32,
        bilinear: bool = True,
        num_levels: int = 2,
    ):
        """
        Initialize U-Net.

        Args:
            in_channels: Number of input channels (weather variables)
            out_channels: Number of output channels (1 for probability)
            base_features: Base feature count (doubled at each level)
            bilinear: Use bilinear upsampling (vs transposed conv)
            num_levels: Number of downsampling levels (2 for small grids)
        """
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear
        self.num_levels = num_levels

        # Feature dimensions
        f = base_features
        factor = 2 if bilinear else 1

        # Encoder
        self.inc = DoubleConv(in_channels, f)

        if num_levels >= 1:
            self.down1 = Down(f, f * 2)
        if num_levels >= 2:
            self.down2 = Down(f * 2, f * 4 // factor)
        if num_levels >= 3:
            self.down3 = Down(f * 4, f * 8 // factor)

        # Decoder
        if num_levels >= 3:
            self.up1 = Up(f * 8, f * 4 // factor, bilinear)
        if num_levels >= 2:
            self.up2 = Up(f * 4, f * 2 // factor, bilinear)
        if num_levels >= 1:
            self.up3 = Up(f * 2, f, bilinear)

        # Output
        self.outc = OutConv(f, out_channels)

    def forward(self, x):
        # Encoder path
        x1 = self.inc(x)

        if self.num_levels >= 1:
            x2 = self.down1(x1)
        else:
            x2 = x1

        if self.num_levels >= 2:
            x3 = self.down2(x2)
        else:
            x3 = x2

        if self.num_levels >= 3:
            x4 = self.down3(x3)
            x = self.up1(x4, x3)
        else:
            x = x3

        # Decoder path with skip connections
        if self.num_levels >= 2:
            x = self.up2(x, x2)

        if self.num_levels >= 1:
            x = self.up3(x, x1)

        # Output
        logits = self.outc(x)
        return torch.sigmoid(logits)


class ThermalUNetSmall(nn.Module):
    """
    Smaller U-Net variant for very small grids.

    Uses only 1 downsampling level to preserve spatial information.
    """

    def __init__(
        self,
        in_channels: int = 21,
        out_channels: int = 1,
        features: int = 64,
    ):
        super().__init__()

        self.encoder1 = DoubleConv(in_channels, features)
        self.encoder2 = DoubleConv(features, features * 2)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(features * 2, features * 4)

        self.upconv = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder1 = DoubleConv(features * 4, features * 2)
        self.decoder2 = DoubleConv(features * 2, features)

        self.out = nn.Conv2d(features, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.encoder1(x)  # (B, 64, H, W)
        e2 = self.encoder2(e1)  # (B, 128, H, W)
        p = self.pool(e2)  # (B, 128, H/2, W/2)

        # Bottleneck
        b = self.bottleneck(p)  # (B, 256, H/2, W/2)

        # Decoder
        u = self.upconv(b)  # (B, 128, H, W)

        # Handle size mismatch
        diffY = e2.size()[2] - u.size()[2]
        diffX = e2.size()[3] - u.size()[3]
        u = F.pad(u, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])

        d1 = self.decoder1(torch.cat([e2, u], dim=1))  # (B, 128, H, W)
        d2 = self.decoder2(d1)  # (B, 64, H, W)

        out = torch.sigmoid(self.out(d2))  # (B, 1, H, W)
        return out


class SimpleCNN(nn.Module):
    """
    Simple CNN baseline for comparison.

    No skip connections, just encoder-decoder.
    """

    def __init__(
        self,
        in_channels: int = 21,
        out_channels: int = 1,
        features: int = 64,
    ):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, features, 3, padding=1),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features * 2, 3, padding=1),
            nn.BatchNorm2d(features * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(features * 2, features * 4, 3, padding=1),
            nn.BatchNorm2d(features * 4),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(features * 4, features * 2, 3, padding=1),
            nn.BatchNorm2d(features * 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(features * 2, features, 3, padding=1),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, out_channels, 1),
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return torch.sigmoid(x)
