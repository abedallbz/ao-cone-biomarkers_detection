"""Small U-Net that turns an AO image into a cone-centre heatmap (Ronneberger et al., 2015)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def standardize(img):
    """Per-image z-score (AO images have arbitrary gain/offset)."""
    img = np.asarray(img, dtype=np.float32)
    return (img - img.mean()) / (img.std() + 1e-6)


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ConeUNet(nn.Module):
    """3-level U-Net (~0.5 M parameters). Output: logits of the cone-centre heatmap."""

    def __init__(self, base=16):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.e1, self.e2, self.e3 = ConvBlock(1, c1), ConvBlock(c1, c2), ConvBlock(c2, c3)
        self.bottleneck = ConvBlock(c3, c4)
        self.u3, self.d3 = nn.ConvTranspose2d(c4, c3, 2, stride=2), ConvBlock(2 * c3, c3)
        self.u2, self.d2 = nn.ConvTranspose2d(c3, c2, 2, stride=2), ConvBlock(2 * c2, c2)
        self.u1, self.d1 = nn.ConvTranspose2d(c2, c1, 2, stride=2), ConvBlock(2 * c1, c1)
        self.head = nn.Conv2d(c1, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.head(d1)


def load_model(path, base=16, device="cpu"):
    model = ConeUNet(base=base)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def predict_heatmap(model, img, device="cpu"):
    """Cone-centre probability map for one image of any size."""
    x = standardize(img)
    h, w = x.shape
    ph, pw = (-h) % 8, (-w) % 8  # U-Net needs sizes divisible by 8
    x = np.pad(x, ((0, ph), (0, pw)), mode="reflect")
    t = torch.from_numpy(x)[None, None].to(device)
    prob = torch.sigmoid(model(t))[0, 0].cpu().numpy()
    return prob[:h, :w]
