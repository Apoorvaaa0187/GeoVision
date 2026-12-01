
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class SiameseUNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Shared encoder for both images
        self.encoder1 = ConvBlock(3, 32)
        self.encoder2 = ConvBlock(32, 64)
        self.encoder3 = ConvBlock(64, 128)
        self.encoder4 = ConvBlock(128, 256)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = ConvBlock(256, 512)

        # Decoder
        self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.decoder4 = ConvBlock(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.decoder3 = ConvBlock(256, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.decoder2 = ConvBlock(128, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.decoder1 = ConvBlock(64, 32)

        self.output = nn.Conv2d(32, 1, 1)

    def forward(self, img_A, img_B):

        # Shared encoder
        a1 = self.encoder1(img_A)
        a2 = self.encoder2(self.pool(a1))
        a3 = self.encoder3(self.pool(a2))
        a4 = self.encoder4(self.pool(a3))

        b1 = self.encoder1(img_B)
        b2 = self.encoder2(self.pool(b1))
        b3 = self.encoder3(self.pool(b2))
        b4 = self.encoder4(self.pool(b3))

        # Difference features
        d1 = torch.abs(a1 - b1)
        d2 = torch.abs(a2 - b2)
        d3 = torch.abs(a3 - b3)
        d4 = torch.abs(a4 - b4)

        # Deep representation
        x = self.bottleneck(self.pool(d4))

        # Decoder with skip connections
        x = self.up4(x)
        x = torch.cat([x, d4], dim=1)
        x = self.decoder4(x)

        x = self.up3(x)
        x = torch.cat([x, d3], dim=1)
        x = self.decoder3(x)

        x = self.up2(x)
        x = torch.cat([x, d2], dim=1)
        x = self.decoder2(x)

        x = self.up1(x)
        x = torch.cat([x, d1], dim=1)
        x = self.decoder1(x)

        return self.output(x)
