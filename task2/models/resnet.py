import torch
from torch import nn

from ..config import ModelConfig


class CBAM(nn.Module):
    """Refine a residual branch with channel attention followed by spatial attention."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = max(1, channels // 16)
        # Average and maximum descriptors use the same two projections.
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=(2, 3), keepdim=True)
        peak = x.amax(dim=(2, 3), keepdim=True)
        channels = torch.sigmoid(self.channel_mlp(avg) + self.channel_mlp(peak))
        x = x * channels
        spatial = torch.cat((x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)), dim=1)
        return x * torch.sigmoid(self.spatial(spatial))


class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, *, cbam: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.attention = CBAM(out_channels) if cbam else nn.Identity()
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(self.attention(out) + residual)


class GeM(nn.Module):
    """Generalized mean over spatial positions, with one shared learnable exponent."""

    def __init__(self):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(3.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The final block ends in ReLU. Keep powers and their gradients in FP32 under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            p = self.p.clamp(min=1.0, max=8.0)
            x = x.float().clamp_min(1e-6)
            return x.pow(p).mean(dim=(-2, -1), keepdim=True).clamp_min(1e-30).pow(p.reciprocal())


class CustomResNet18(nn.Module):
    def __init__(self, num_classes: int = ModelConfig.num_classes, dropout: float = ModelConfig.dropout,
                 gem: bool = ModelConfig.gem, cbam: bool = ModelConfig.cbam):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stage1 = self._make_stage(64, 64, stride=1)
        self.stage2 = self._make_stage(64, 128, stride=2)
        self.stage3 = self._make_stage(128, 256, stride=2, cbam=cbam)
        self.stage4 = self._make_stage(256, 512, stride=2, cbam=cbam)
        self.head = nn.Sequential(
            GeM() if gem else nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Dropout(p=dropout),
            nn.Linear(512, num_classes),
        )
        self._initialize_parameters()

    @staticmethod
    def _make_stage(in_channels: int, out_channels: int, stride: int, *, cbam: bool = False) -> nn.Sequential:
        return nn.Sequential(
            BasicBlock(in_channels, out_channels, stride, cbam=cbam),
            BasicBlock(out_channels, out_channels, cbam=cbam),
        )

    def _initialize_parameters(self) -> None:
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.head(x)
