import torch
import torch.nn as nn
import numpy as np


class LinearReadout(nn.Module):
    def __init__(self, params):
        super(LinearReadout, self).__init__()

        self.input_dim = params["input_dim"]
        self.output_dim = params["output_dim"]
        self.layers_dim = params["layer_dims"]

        if not self.layers_dim or self.layers_dim is None:
            layers = [nn.Linear(self.input_dim, self.output_dim)]

        else:
            layers = [nn.Linear(self.input_dim, self.layers_dim[0])]

            for i in range(1, len(self.layers_dim)):
                layers.append(nn.ReLU())
                layers.append(nn.Linear(self.layers_dim[i-1], self.layers_dim[i]))

            layers += [nn.ReLU(), nn.Linear(self.layers_dim[-1], self.output_dim)]

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class IVIMNetReadOut(nn.Module):
    def __init__(self, params):
        super(IVIMNetReadOut, self).__init__()

        self.input_dim = params["input_dim"]
        self.parallel = params["parallel"]
        self.output_dim = params["output_dim"] #1 if self.parallel else 4 #params["output_dim"] # = 1 if parallel, 4 if not
        self.layer_dims = params["layer_dims"]
        self.batch_norm = params["batch_norm"]
        self.dropout = params["dropout"]

        if self.parallel:
            self.encoder_D = self.create_encoder()
            self.encoder_Dp = self.create_encoder()
            self.encoder_f = self.create_encoder()
            self.encoder_S0 = self.create_encoder()
        else:
            self.encoder = self.create_encoder()

    def forward(self, x):
        # Batch normalization requires specific shape, so reshape to fit that need
        if self.batch_norm and len(x.shape) > 2:
            orig_shape = x.shape
            x = x.view(np.prod(x.shape[:-1]), x.shape[-1])
        else:
            orig_shape = []

        if self.parallel:
            D = self.encoder_D(x)
            Dp = self.encoder_Dp(x)
            f = self.encoder_f(x)
            S0 = self.encoder_S0(x)

            encoding = torch.cat([D, Dp, f, S0], dim=1)
        else:
            encoding = self.encoder(x)

        # Reshape the output back into expected shape
        if self.batch_norm and len(orig_shape) > 2:
            encoding = encoding.view(*orig_shape[:-1], 4)

        return encoding

    def create_encoder(self):

        if not self.layer_dims or self.layer_dims is None:
            encoder = self.single_layer(self.input_dim, self.output_dim, final=True)
        else:
            layers = [self.single_layer(self.input_dim, self.layer_dims[0])]

            for i in range(1, len(self.layer_dims)):
                layers.append(self.single_layer(self.layer_dims[i-1], self.layer_dims[i]))

            layers.append(self.single_layer(self.layer_dims[-1], self.output_dim, final=True))
            encoder = nn.Sequential(*layers)

        return encoder

    def single_layer(self, input_dim, output_dim, final=False):

        layer = []

        layer.append(nn.Linear(input_dim, output_dim))

        if not final:
            if self.batch_norm:
                layer.append(nn.BatchNorm1d(output_dim))
            layer.append(nn.ELU())
            if self.dropout:
                layer.append(nn.Dropout(self.dropout))

        layer = nn.Sequential(*layer)

        return layer


class IVIMNet(IVIMNetReadOut):
    def __init__(self, params):
        super(IVIMNet, self).__init__(params)

    def forward(self, x):

        x = x.float()

        while x.shape[-1] == 1:
             x = x.squeeze(-1)
        # Batch normalization requires specific shape, so reshape to fit that need
        if self.batch_norm and len(x.shape) > 2:
            orig_shape = x.shape
            x = x.view(np.prod(x.shape[:-1]), x.shape[-1])
        else:
            orig_shape = []

        if self.parallel:
            D = self.encoder_D(x)
            Dp = self.encoder_Dp(x)
            f = self.encoder_f(x)
            S0 = self.encoder_S0(x)

            encoding = torch.cat([D, Dp, f, S0], dim=1)
        else:
            encoding = self.encoder(x)

        # Reshape the output back into expected shape
        if self.batch_norm and len(orig_shape) > 2:
            encoding = encoding.view(*orig_shape[:-1], 4)
        return encoding.squeeze()