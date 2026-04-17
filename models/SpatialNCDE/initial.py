import torch
import torch.nn as nn

from models.SpatialNCDE.precursor import UNetPrecursor, UNetPrecursorSmall, UNetPrecursorTiny

#from precursor import UNetPrecursor, UNetPrecursorSmall, UNetPrecursorTiny

class Initial(nn.Module):
    def __init__(self, params):
        super(Initial, self).__init__()

        self.input_dim = params["input_dim"]
        self.hidden_dim = params["output_dim"]
        self.layer_dims = params["layer_dims"]

        if not self.layer_dims or self.layer_dims is None:
            layers = [nn.Linear(self.input_dim, self.hidden_dim), nn.Tanh()]

        else:
            layers = [nn.Linear(self.input_dim, self.layer_dims[0])]

            for i in range(1, len(self.layer_dims)):
                layers.append(nn.ReLU())
                layers.append(nn.Linear(self.layer_dims[i - 1], self.layer_dims[i]))

            # Not sure which, if any, activation function should be used
            #layers += [nn.ReLU(), nn.Linear(self.layer_dims[-1], self.input_channels * self.hidden_channels), nn.Tanh()]
            layers += [nn.ReLU(), nn.Linear(self.layer_dims[-1], self.hidden_dim)]

        self.layers = nn.Sequential(*layers)
        
    def forward(self, x):
        x = self.layers(x)
        return x

class IntermediateInitial(Initial):
    def __init__(self, params):
        super(IntermediateInitial, self).__init__(params)

        self.n_output = params["n_output"]

    def forward(self, x):
        x = self.layers(x)

        return torch.concat([x, torch.zeros((*x.shape[:-1], self.n_output)).to(x.get_device())], dim=-1)

class ConvInitial(nn.Module):
    def __init__(self, params):
        super(ConvInitial, self).__init__()

        self._params = params

        if self._params["min_patch_size"] == 4:
            self.layers = UNetPrecursorTiny(params)
        elif self._params["min_patch_size"] == 8:
            self.layers = UNetPrecursorSmall(params)
        elif self._params["min_patch_size"] == 16:
            self.layers = UNetPrecursor(params)
        else:
            raise ValueError("Invalid minimal Patch size in initial network")

    def forward(self, z):
        z = torch.moveaxis(z, -1, 1)

        z = self.layers(z)

        z = torch.moveaxis(z, 1, -1)

        return z