import torch

from models.NCDE.readout import Readout, IVIMNet, net_pars


class NN(torch.nn.Module):
    """
    class for constructing a neural network
    """
    def __init__(self, parameters={}, device=None):
        super(NN, self).__init__()

        if parameters['model']['readout_type'] == 'IVIMNET':
            pars = net_pars()
            self.readout = IVIMNet(parameters['model']['readout']['input_channels'],
                                   parameters['model']['readout']['output_channels'], pars).to(device)
        elif parameters['model']['readout_type'] == 'Readout':
            self.readout = Readout(parameters, device)

    def forward(self, signals):
        pred_y = self.readout(signals)
        return pred_y


