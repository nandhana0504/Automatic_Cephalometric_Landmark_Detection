import torch
import torch.nn as nn
from torchvision import models

class CephNet(nn.Module):
    def __init__(self, num_landmarks=19):
        super().__init__()

        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Accept grayscale input
        backbone.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        self.encoder = nn.Sequential(*list(backbone.children())[:-2])

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, 2, 1),  # 7 → 14
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),  # 14 → 28
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),   # 28 → 56
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),    # 56 → 112
            nn.ReLU(),
            nn.ConvTranspose2d(32, num_landmarks, 4, 2, 1)  # 112 → 224 ✅
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x
