"""Router networks for the ImageNet router study. Input: RGB in [0, 1] at `input_size`."""
from __future__ import annotations

import torch
from torch import nn

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
# tiny32: the CIFAR TinyCNN baseline scale. res64 / res64w: residual CNNs on 64x64 thumbnails, the second
# about 4x wider, to test whether capacity (not data) limits AUROC.
ROUTER_ARCHS = ("tiny32", "res64", "res64w")


class Normalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)


def conv_bn(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout),
                                  nn.ReLU(inplace=True), nn.Conv2d(cout, cout, 3, 1, 1, bias=False),
                                  nn.BatchNorm2d(cout))
        self.skip = (nn.Identity() if stride == 1 and cin == cout else
                     nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class Router(nn.Module):
    def __init__(self, features, width, input_size, outputs):
        super().__init__()
        self.input_size = input_size
        self.norm = Normalize()
        self.features = features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(width, outputs)

    def embed(self, x):
        return self.pool(self.features(self.norm(x))).flatten(1)

    def forward(self, x):
        return self.head(self.drop(self.embed(x)))


def build_router(arch, outputs):
    if arch == "tiny32":
        f = nn.Sequential(conv_bn(3, 32), nn.MaxPool2d(2), conv_bn(32, 64), nn.MaxPool2d(2),
                          conv_bn(64, 128), nn.MaxPool2d(2), conv_bn(128, 128))
        return Router(f, 128, 32, outputs)
    if arch in ("res64", "res64w"):
        w = (32, 64, 128, 256) if arch == "res64" else (64, 128, 256, 512)
        f = nn.Sequential(conv_bn(3, w[0]), Block(w[0], w[0], 1), Block(w[0], w[1], 2), Block(w[1], w[1], 1),
                          Block(w[1], w[2], 2), Block(w[2], w[2], 1), Block(w[2], w[3], 2), Block(w[3], w[3], 1))
        return Router(f, w[3], 64, outputs)
    raise ValueError(arch)
