"""Small configurable CNN; deliberately no handcrafted strategy features."""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class SnakeCNN(BaseFeaturesExtractor):
    def __init__(self, observation_space, channels=(16, 16), features_dim=32):
        super().__init__(observation_space, features_dim)
        layers = []
        incoming = observation_space.shape[0]
        for outgoing in channels:
            layers.extend([nn.Conv2d(incoming, outgoing, 3, padding=1), nn.ReLU()])
            incoming = outgoing
        self.conv = nn.Sequential(*layers, nn.Flatten())
        with torch.no_grad():
            flattened = self.conv(torch.zeros(1, *observation_space.shape)).shape[1]
        self.projection = nn.Sequential(nn.Linear(flattened, features_dim), nn.ReLU())

    def forward(self, observations):
        return self.projection(self.conv(observations))
