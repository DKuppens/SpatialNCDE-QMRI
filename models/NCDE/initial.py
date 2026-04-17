import torch
import torch.nn as nn


class Initial(torch.nn.Module):
    """
    Class dedicated to creating a neural network transforming a dimensionality, input_channels, to a different
    dimensionality, hidden_channels
    """
    def __init__(self, parameters):
        super(Initial, self).__init__()
        input_channels = parameters['model']['initial']['input_channels']
        hidden_channels = parameters['model']['initial']['hidden_channels']
        self.initial = torch.nn.Linear(input_channels, hidden_channels)

    def forward(self, x):
        hidden_state = self.initial(x)
        return hidden_state


class ConvolutionalInitial(torch.nn.Module):
    """
    Class dedicated to creating a neural network transforming a dimensionality, input_channels, to a different
    dimensionality, hidden_channels
    """

    def __init__(self, parameters):
        super(ConvolutionalInitial, self).__init__()
        input_channels = parameters['model']['initial']['input_channels']
        hidden_channels = parameters['model']['initial']['hidden_channels']

        ### Convolutional section
        self.encoder_cnn = nn.Sequential(
            nn.Conv3d(input_channels, 8, 3, stride=2, padding=1),
            nn.ReLU(True),
            nn.Conv3d(8, 16, 3, stride=2, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(True),
            nn.Conv3d(16, 32, 3, stride=2, padding=0),
            nn.ReLU(True)
        )

        ### Flatten layer
        self.flatten = nn.Flatten(start_dim=1)

        ### Linear section
        self.encoder_lin = nn.Sequential(
            nn.Linear(3 * 3 * 3 * 32, 128),
            nn.ReLU(True),
            nn.Linear(128, hidden_channels)
        )

    def forward(self, x):
        x = self.encoder_cnn(x)
        x = self.flatten(x)
        hidden_state = self.encoder_lin(x)
        return hidden_state

