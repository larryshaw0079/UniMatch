import torch
import torch.nn as nn


class Linear(nn.Module):
    def __init__(self, in_features, out_features):
        super(Linear, self).__init__()

        # self.layers = nn.Sequential(
        #     nn.Linear(in_features, out_features),
        #     nn.BatchNorm1d(out_features),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(out_features, out_features)
        # )

        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x):
        out = self.linear(x)

        return out


class MLP(nn.Module):
    def __init__(self, in_features, out_features):
        super(MLP, self).__init__()

        self.layers = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.BatchNorm1d(out_features),
            nn.ReLU(inplace=True),
            nn.Linear(out_features, out_features)
        )

    def forward(self, x):
        out = self.layers(x)

        return out
