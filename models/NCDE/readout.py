import logging
import torch
import torch.nn as nn


def linear_act_norm_dropout(input_channels, output_channels, use_batchnorm, dropout_ratio):
    module_list = torch.nn.ModuleList()
    module_list.extend([torch.nn.Linear(input_channels, output_channels)])  # fully connected 1
    if use_batchnorm:
        module_list.extend([torch.nn.BatchNorm1d(output_channels)])
    module_list.extend([torch.nn.ReLU()])
    if dropout_ratio > 0:
        module_list.extend([torch.nn.Dropout(dropout_ratio)])
    return module_list


def build_module_list(depth, input_channels, hidden_channels, output_channels, dropout,
                      use_batchnorm):
    # build model
    module_list = torch.nn.ModuleList()

    if depth == 1:
        logging.info('assuming minimum depth of 2')

    # input to hidden
    if depth <= 2:
        hidden_channels = output_channels
    module_list.extend(linear_act_norm_dropout(input_channels, hidden_channels,
                                               use_batchnorm, dropout))

    # hidden state
    if depth > 2:
        for i in range(1, depth - 1):
            module_list.extend(linear_act_norm_dropout(hidden_channels, hidden_channels,
                                                       use_batchnorm, dropout))

    module_list.extend([torch.nn.Linear(hidden_channels, int(output_channels))])
    # module_list.apply(init_normal)

    return module_list


class Readout(torch.nn.Module):
    """
    class for reading out hidden state into tensor of predefined shape
    """
    def __init__(self, parameters, device):
        super(Readout, self).__init__()

        # retrieve parameters
        self.device = device
        self.depth = parameters['model']['readout']['depth']  # number of blocks
        self.input_channels = parameters['model']['readout']['input_channels']  # hidden state
        self.hidden_channels = parameters['model']['readout']['hidden_channels']  # hidden state
        self.output_channels = parameters['model']['readout']['output_channels']
        self.dropout = parameters['model']['readout']['dropout']
        self.use_batchnorm = parameters['model']['readout']['use_batchnorm']
        self.parallel = parameters['model']['readout']['parallel']

        # readout
        if not self.parallel:
            module_list = build_module_list(self.depth, self.input_channels, self.hidden_channels, self.output_channels,
                                            self.dropout, self.use_batchnorm)
            self.encoder = torch.nn.Sequential(*module_list).to(device)
        else:
            if self.output_channels >= 1:
                module_list_1 = build_module_list(self.depth, self.input_channels, self.hidden_channels,
                                                  1,
                                                  self.dropout,
                                                  self.use_batchnorm)
                self.encoder_1 = torch.nn.Sequential(*module_list_1).to(device)
            if self.output_channels >= 2:
                module_list_2 = build_module_list(self.depth, self.input_channels, self.hidden_channels,
                                                  1,
                                                  self.dropout,
                                                  self.use_batchnorm)
                self.encoder_2 = torch.nn.Sequential(*module_list_2).to(device)
            if self.output_channels >= 3:
                module_list_3 = build_module_list(self.depth, self.input_channels, self.hidden_channels,
                                                  1,
                                                  self.dropout,
                                                  self.use_batchnorm)
                self.encoder_3 = torch.nn.Sequential(*module_list_3).to(device)
            if self.output_channels >= 4:
                module_list_4 = build_module_list(self.depth, self.input_channels, self.hidden_channels,
                                                  1,
                                                  self.dropout,
                                                  self.use_batchnorm)
                self.encoder_4 = torch.nn.Sequential(*module_list_4).to(device)

    def forward(self, x):
        if not self.parallel:
            encoding = self.encoder(x)
        else:
            encoding_list = []
            if self.output_channels >= 1:
                encoding_list.append(self.encoder_1(x))
            if self.output_channels >= 2:
                encoding_list.append(self.encoder_2(x))
            if self.output_channels >= 3:
                encoding_list.append(self.encoder_3(x))
            if self.output_channels >= 4:
                encoding_list.append(self.encoder_4(x))
            if self.output_channels >= 5:
                raise NotImplementedError
            encoding = torch.cat(encoding_list, dim=1)
        return encoding

    def forward(self, x):
        if not self.parallel:
            encoding = self.encoder(x)
        else:
            encoding_list = []
            if self.output_channels >= 1:
                encoding_list.append(self.encoder_1(x))
            if self.output_channels >= 2:
                encoding_list.append(self.encoder_2(x))
            if self.output_channels >= 3:
                encoding_list.append(self.encoder_3(x))
            if self.output_channels >= 4:
                encoding_list.append(self.encoder_4(x))
            if self.output_channels >= 5:
                raise NotImplementedError
            encoding = torch.cat(encoding_list, dim=1)
        return encoding


class IdentityReadout(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x


class ConvolutionalReadout(nn.Module):

    def __init__(self, output_channels, parallel_heads):
        super().__init__()
        self.parallel_heads = parallel_heads
        decoder_structure = [
            ]
        self.decoder_conv1 = nn.Sequential(
            nn.Conv3d(200, 64, 3, stride=1, padding='same', device='cuda'),
            nn.BatchNorm3d(64, device='cuda'),
            nn.ReLU(True),
            nn.Conv3d(64, 32, 3, stride=1, padding='same', device='cuda'),
            nn.BatchNorm3d(32, device='cuda'),
            nn.ReLU(True),
            nn.Conv3d(32, 16, 3, stride=1, padding='same', device='cuda'),
            nn.BatchNorm3d(16, device='cuda'),
            nn.ReLU(True),
            nn.Conv3d(16, 8, 3, stride=1, padding='same', device='cuda'),
            nn.BatchNorm3d(8, device='cuda'),
            nn.ReLU(True),
            nn.Conv3d(8, int(output_channels/self.parallel_heads), 3, stride=1, padding='same', device='cuda'))
        if self.parallel_heads >= 2:
            self.decoder_conv2 = nn.Sequential(
                nn.Conv3d(200, 64, 3, stride=1, padding='same', device='cuda'),
                nn.BatchNorm3d(64, device='cuda'),
                nn.ReLU(True),
                nn.Conv3d(64, 32, 3, stride=1, padding='same', device='cuda'),
                nn.BatchNorm3d(32, device='cuda'),
                nn.ReLU(True),
                nn.Conv3d(32, 16, 3, stride=1, padding='same', device='cuda'),
                nn.BatchNorm3d(16, device='cuda'),
                nn.ReLU(True),
                nn.Conv3d(16, 8, 3, stride=1, padding='same', device='cuda'),
                nn.BatchNorm3d(8, device='cuda'),
                nn.ReLU(True),
                nn.Conv3d(8, int(output_channels / self.parallel_heads), 3, stride=1, padding='same', device='cuda')
            )
        if self.parallel_heads >= 3:
            self.decoder_conv3 = nn.Sequential(
                nn.Conv3d(200, 64, 3, stride=1, padding='same', device='cuda'),
                nn.BatchNorm3d(64, device='cuda'),
                nn.ReLU(True),
                nn.Conv3d(64, 32, 3, stride=1, padding='same', device='cuda'),
                nn.BatchNorm3d(32, device='cuda'),
                nn.ReLU(True),
                nn.Conv3d(32, 16, 3, stride=1, padding='same', device='cuda'),
                nn.BatchNorm3d(16, device='cuda'),
                nn.ReLU(True),
                nn.Conv3d(16, 8, 3, stride=1, padding='same', device='cuda'),
                nn.BatchNorm3d(8, device='cuda'),
                nn.ReLU(True),
                nn.Conv3d(8, int(output_channels / self.parallel_heads), 3, stride=1, padding='same', device='cuda')
            )
        if self.parallel_heads >= 4:
            self.decoder_conv4 = nn.Sequential(
                nn.Conv3d(200, 64, 3, stride=1, padding='same', device='cuda'),
                nn.BatchNorm3d(64, device='cuda'),
                nn.ReLU(True),
                nn.Conv3d(64, 32, 3, stride=1, padding='same', device='cuda'),
                nn.BatchNorm3d(32, device='cuda'),
                nn.ReLU(True),
                nn.Conv3d(32, 16, 3, stride=1, padding='same', device='cuda'),
                nn.BatchNorm3d(16, device='cuda'),
                nn.ReLU(True),
                nn.Conv3d(16, 8, 3, stride=1, padding='same', device='cuda'),
                nn.BatchNorm3d(8, device='cuda'),
                nn.ReLU(True),
                nn.Conv3d(8, int(output_channels / self.parallel_heads), 3, stride=1, padding='same', device='cuda')
            )
        if self.parallel_heads >= 5:
            raise NotImplementedError

    def forward(self, x):
        outputs = [self.decoder_conv1(x)]
        if self.parallel_heads >= 2:
            outputs.append(self.decoder_conv2(x))
        if self.parallel_heads >= 3:
            outputs.append(self.decoder_conv3(x))
        if self.parallel_heads >= 4:
            outputs.append(self.decoder_conv4(x))
        if self.parallel_heads >= 5:
            raise NotImplementedError
        outputs = torch.cat(outputs, dim=1)
        return outputs


class IVIMNet(nn.Module):
    def __init__(self, input_channels, output_channels, net_pars):
        """
        this defines the Net class which is the network we want to train.
        :param input_channels
        :param output_channels
        :param net_pars

        """
        super(IVIMNet, self).__init__()
        self.input_channels = input_channels
        self.output_channels = output_channels
        self.width = net_pars.width
        self.net_pars = net_pars

        # define module lists. If network is not parallel, we can do with 1 list, otherwise we need a list per parameter
        self.fc_layers0 = nn.ModuleList()
        self.fc_layers1 = nn.ModuleList()
        self.fc_layers2 = nn.ModuleList()
        self.fc_layers3 = nn.ModuleList()

        # loop over the layers
        for i in range(self.net_pars.depth):
            # extend with a fully-connected linear layer
            self.fc_layers0.extend([nn.Linear(self.input_channels, self.net_pars.width)])
            self.fc_layers1.extend([nn.Linear(self.input_channels, self.net_pars.width)])
            self.fc_layers2.extend([nn.Linear(self.input_channels, self.net_pars.width)])
            self.fc_layers3.extend([nn.Linear(self.input_channels, self.net_pars.width)])

            # if desired, add batch normalisation
            if self.net_pars.batch_norm:
                self.fc_layers0.extend([nn.BatchNorm1d(self.net_pars.width)])
                self.fc_layers1.extend([nn.BatchNorm1d(self.net_pars.width)])
                self.fc_layers2.extend([nn.BatchNorm1d(self.net_pars.width)])
                self.fc_layers3.extend([nn.BatchNorm1d(self.net_pars.width)])

            # add ELU units for non-linearity
            self.fc_layers0.extend([nn.ELU()])
            self.fc_layers1.extend([nn.ELU()])
            self.fc_layers2.extend([nn.ELU()])
            self.fc_layers3.extend([nn.ELU()])

            # if dropout is desired, add dropout regularisation
            if self.net_pars.dropout is not 0 and i is not (self.net_pars.depth - 1):
                self.fc_layers0.extend([nn.Dropout(self.net_pars.dropout)])
                self.fc_layers1.extend([nn.Dropout(self.net_pars.dropout)])
                self.fc_layers2.extend([nn.Dropout(self.net_pars.dropout)])
                self.fc_layers3.extend([nn.Dropout(self.net_pars.dropout)])

            self.encoder0 = nn.Sequential(*self.fc_layers0, nn.Linear(self.net_pars.width, 1))
            self.encoder1 = nn.Sequential(*self.fc_layers1, nn.Linear(self.net_pars.width, 1))
            self.encoder2 = nn.Sequential(*self.fc_layers2, nn.Linear(self.net_pars.width, 1))
            self.encoder3 = nn.Sequential(*self.fc_layers3, nn.Linear(self.net_pars.width, 1))

    def forward(self, X):
        params0 = self.encoder0(X)
        self.output_channels = self.output_channels

        # if parallel again use each param comes from a different output
        params1 = self.encoder1(X)
        params2 = self.encoder2(X)
        params3 = self.encoder3(X)

        if self.output_channels == 2:
            encoding = torch.cat([params0, params1], dim=1)
        if self.output_channels == 3:
            encoding = torch.cat([params0, params1, params2], dim=1)
        if self.output_channels == 4:
            encoding = torch.cat([params0, params1, params2, params3], dim=1)
        return encoding


class net_pars:
    def __init__(self):
        # select a network setting
        # the optimized network settings
        self.dropout = 0.1 #0.0/0.1 chose how much dropout one likes. 0=no dropout; internet says roughly 20% (0.20) is good, although it also states that smaller networks might desire smaller amount of dropout
        self.batch_norm = True # False/True turns on batch normalistion
        self.parallel = 'parallel' # defines whether the network exstimates each parameter seperately (each parameter has its own network) or whether 1 shared network is used instead
        self.tri_exp = False
        #### only if sigmoid constraint is used!
        ####
        self.fitS0 = True # indicates whether to fit S0 (True) or fix it to 1 (for normalised signals); I prefer fitting S0 as it takes along the potential error is S0.
        self.depth = 2 # number of layers
        self.width = 0 # new option that determines network width. Putting to 0 makes it as wide as the number of b-values
