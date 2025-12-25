import torch
import torch.nn as nn
import torch.nn.functional as F


class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, features=32, depth=4):
        super().__init__()
        
        self.depth = depth
        self.features = features
        
        # Encoder
        self.encoders = nn.ModuleList()
        self.encoders.append(self._double_conv(in_channels, features))
        for i in range(depth - 1):
            in_ch = features * (2 ** i)
            out_ch = features * (2 ** (i + 1))
            self.encoders.append(
                nn.Sequential(
                    nn.MaxPool2d(2),
                    self._double_conv(in_ch, out_ch)
                )
            )
        
        # Bottleneck
        bottleneck_in = features * (2 ** (depth - 1))
        self.bottleneck = self._double_conv(bottleneck_in, bottleneck_in * 2)
        
        # Decoder
        self.decoders = nn.ModuleList()
        self.upconvs = nn.ModuleList()
        for i in range(depth - 1, -1, -1):
            in_ch = features * (2 ** (i + 1))  
            out_ch = features * (2 ** i)
            self.upconvs.append(nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2))
            self.decoders.append(self._double_conv(2 * out_ch, out_ch))
        
        self.final = nn.Conv2d(features, out_channels, kernel_size=1)

    def _double_conv(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        skips = []
        for i, enc in enumerate(self.encoders):
            x = enc(x)
            skips.append(x)
        
        # Bottleneck
        x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        
        # Decoder
        for i in range(self.depth):
            x = self.upconvs[i](x)
            skip = skips[-(i + 1)]
            x = torch.cat([x, skip], dim=1)
            x = self.decoders[i](x)
        
        return torch.sigmoid(self.final(x))