import torch.nn as nn
import torch
from models.SpatialNCDE.precursor import UNetPrecursor, UNetPrecursorSmall, UNetPrecursorTiny
import torch.nn.utils as nn_utils

class IntermediateCDEFunc(nn.Module):

    def __init__(self, params):
        super(IntermediateCDEFunc, self).__init__()

        self._params = params

        self.input_channels = params["input_channels"]
        self.hidden_channels = params["hidden_dim"]
        self.layer_dims = params["layer_dims"]

        # Number of outputs of the separate prediction head
        self.n_output = params["n_output"]

        # If there are no hidden dimensions smiply go from input tot output
        if not self.layer_dims or self.layer_dims is None:
            backbone = [nn.Linear(self.hidden_channels, self.input_channels * self.hidden_channels), nn.Tanh()]

        else:
            backbone = [nn.Linear(self.hidden_channels, self.layer_dims[0])]
            # Constrcut hidden layers
            for i in range(1, len(self.layer_dims)):
                backbone.append(nn.ReLU())
                backbone.append(nn.Linear(self.layer_dims[i - 1], self.layer_dims[i]))

            backbone += [nn.ReLU(), nn.Linear(self.layer_dims[-1], self.input_channels * self.hidden_channels)]


        self.backbone = nn.Sequential(*backbone)

        # Actual head is onyl a final tanh activation
        self.true_head = nn.Tanh()
        # Intermediate head is another linear layers.
        self.intermediate_head = nn.Sequential(nn.Linear(self.input_channels * self.hidden_channels, self.input_channels * 4), nn.Tanh())

    def forward(self, t, z):

        z = z[..., :-self.n_output]

        z = self.backbone(z)

        z_intermediate = self.intermediate_head(z)
        z_intermediate = z_intermediate.view(*z.shape[:-1], self.n_output, self.input_channels)

        z = self.true_head(z)

        z = z.view(*z.shape[:-1], self.hidden_channels, self.input_channels)

        return torch.concat((z, z_intermediate), dim=-2)

class CDEFunc(nn.Module):
    def __init__(self, params):
        super(CDEFunc, self).__init__()

        self._params = params

        self.input_channels = params["input_channels"]
        self.hidden_channels = params["hidden_dim"]
        self.layer_dims = params["layer_dims"]
        self.spectral_norm = params.get("spectral_norm", False)

        if not self.layer_dims or self.layer_dims is None:
            if not self.spectral_norm:
                layers = [
                    nn.Linear(self.hidden_channels, self.input_channels * self.hidden_channels),
                    nn.Tanh()
                ]
            else:
                layers = [
                    nn_utils.spectral_norm(
                        nn.Linear(self.hidden_channels, self.input_channels * self.hidden_channels)
                    ),
                    nn.Tanh()
                ]
        else:
            if not self.spectral_norm:
                layers = [
                    nn.Linear(self.hidden_channels, self.layer_dims[0])
                ]

                for i in range(1, len(self.layer_dims)):
                    layers.append(nn.ReLU())
                    layers.append(
                        nn.Linear(self.layer_dims[i-1], self.layer_dims[i])
                    )

                layers += [
                    nn.ReLU(),
                    nn.Linear(self.layer_dims[-1], self.input_channels * self.hidden_channels),
                    nn.Tanh()
                ]
            else:
                layers = [
                    nn_utils.spectral_norm(
                        nn.Linear(self.hidden_channels, self.layer_dims[0])
                    )
                ]

                for i in range(1, len(self.layer_dims)):
                    layers.append(nn.ReLU())
                    layers.append(
                        nn_utils.spectral_norm(
                            nn.Linear(self.layer_dims[i-1], self.layer_dims[i])
                        )
                    )

                layers += [
                    nn.ReLU(),
                    nn_utils.spectral_norm(
                        nn.Linear(self.layer_dims[-1], self.input_channels * self.hidden_channels)
                    ),
                    nn.Tanh()
                ]

        self.layers = nn.Sequential(*layers)

    def forward(self, t, z):
        z = self.layers(z)
        z = z.view(*z.shape[:-1], self.hidden_channels, self.input_channels)
        return z

class ConvCDEFunc(nn.Module):

    def __init__(self, params):
        super(ConvCDEFunc, self).__init__()

        self._params = params

        self.hidden_channels = self._params["hidden_channels"]
        self.input_channels = self._params["input_channels"]
        self.output_channels = self.hidden_channels

        self._params["output_channels"] = self._params["hidden_channels"] * self._params["input_channels"]
        self._params["input_channels"] = self._params["hidden_channels"]

        if self._params["min_patch_size"] == 4:
            self.layers = UNetPrecursorTiny(self._params)
        elif self._params["min_patch_size"] == 8:
            self.layers = UNetPrecursorSmall(self._params)
        elif self._params["min_patch_size"] == 16:
            self.layers = UNetPrecursor(self._params)
        else:
            raise ValueError("Error in setting up CDE function, make sure your parameters are correct")

    def forward(self, t, z):

        z = torch.moveaxis(z, -1, 1)

        z = self.layers(z)

        z = torch.moveaxis(z, 1, -1)

        z = torch.reshape(z, (*z.shape[:-1], self.hidden_channels, self.input_channels))

        return z
