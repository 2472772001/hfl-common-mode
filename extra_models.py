"""
extra_models.py -- models that are not in the MTGC repo. make_model(name) falls back to the repo's client_model.

  cnn_gn      4-layer 3x3 CNN with GroupNorm (no BatchNorm buffers, so the batched engine works), ~0.26M params
  cnn_gn100   the same with 100 outputs
  cnn100      the repo's CIFAR-10 CNN with 100 outputs. Needed because the repo's own 'cifar100' model has its
              layers commented out in utils_models.py (it has no parameters), so it cannot be used.
"""
import torch.nn as nn
import torch.nn.functional as F


class CNN100(nn.Module):
    def __init__(self, n_cls=100):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 5)
        self.conv2 = nn.Conv2d(64, 64, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 5 * 5, 384)
        self.fc2 = nn.Linear(384, 192)
        self.fc3 = nn.Linear(192, n_cls)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.flatten(1)
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))


class CNNGN(nn.Module):
    def __init__(self, n_cls=10, width=(32, 64, 128, 128), groups=8):
        super().__init__()
        c1, c2, c3, c4 = width
        blk = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(groups, o), nn.ReLU()]
        self.features = nn.Sequential(*blk(3, c1), nn.MaxPool2d(2),            # 16x16
                                      *blk(c1, c2), nn.MaxPool2d(2),           # 8x8
                                      *blk(c2, c3), *blk(c3, c4), nn.MaxPool2d(2))  # 4x4
        self.fc = nn.Linear(c4 * 16, n_cls)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


def make_model(name):
    if name == 'cnn_gn':
        return CNNGN(10)
    if name == 'cnn_gn100':
        return CNNGN(100)
    if name == 'cnn100':
        return CNN100(100)
    from utils_models import client_model
    return client_model(name)
