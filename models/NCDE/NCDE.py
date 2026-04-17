import torch
import torchcde

from models.NCDE.initial import Initial, ConvolutionalInitial
from models.NCDE.readout import Readout, IVIMNet, net_pars, IdentityReadout


class CDEFunc(torch.nn.Module):
    """
    class dedicated to the function used for approximating the DE
    """
    def __init__(self, input_channels, hidden_channels):
        ######################
        # input_channels is the number of input channels in the data X. (Determined by the data.)
        # hidden_channels is the number of channels for z_t. (Determined by you!)
        ######################
        super(CDEFunc, self).__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels

        self.linear1 = torch.nn.Linear(hidden_channels, 128)
        self.linear2 = torch.nn.Linear(128, 256)
        self.linear3 = torch.nn.Linear(256, 512)
        self.linear4 = torch.nn.Linear(512, 256)
        self.linear5 = torch.nn.Linear(256, 128)
        self.linear6 = torch.nn.Linear(128, input_channels * hidden_channels)

    ######################
    # For most purposes the t argument can probably be ignored; unless you want your CDE to behave differently at
    # different times, which would be unusual. But it's there if you need it!
    ######################
    def forward(self, t, z):
        # z has shape (batch, hidden_channels)
        z = self.linear1(z)
        z = z.relu()
        z = self.linear2(z)
        z = z.relu()
        z = self.linear3(z)
        z = z.relu()
        z = self.linear4(z)
        z = z.relu()
        z = self.linear5(z)
        z = z.relu()
        z = self.linear6(z)

        ######################
        # Easy-to-forget gotcha: Best results tend to be obtained by adding a final tanh nonlinearity.
        ######################
        z = z.tanh()
        ######################
        # Ignoring the batch dimension, the shape of the output tensor must be a matrix,
        # because we need it to represent a linear map from R^input_channels to R^hidden_channels.
        ######################
        z = z.view(z.size(0), self.hidden_channels, self.input_channels)
        return z


######################
# Next, we need to package CDEFunc up into a model that computes the integral.
######################
class NeuralCDE(torch.nn.Module):
    """
    class for constructing a neural CDE
    """
    def __init__(self, input_channels, output_channels, parameters={}, device=None,
                 interpolation="cubic"):
        super(NeuralCDE, self).__init__()

        self.func = CDEFunc(input_channels, parameters['model']['CDE']['hidden_channels'])
        if parameters:
            if parameters['model']['initial_type'] == 'Initial':
                self.initial = Initial(parameters)
            elif parameters['model']['initial_type'] == 'ConvolutionalInitial':
                self.initial = ConvolutionalInitial(parameters)
            if parameters['model']['readout_type'] == 'IVIMNET':
                pars = net_pars()
                self.readout = IVIMNet(parameters['model']['readout_params']['input_channels'],
                                       parameters['model']['readout_params']['output_channels'], pars)
            elif parameters['model']['readout_type'] == 'ConvolutionalReadout':
                self.readout = IdentityReadout()
            elif parameters['model']['readout_type'] == 'Readout':
                self.readout = Readout(parameters, device)
        else:
            raise NotImplementedError
        self.interpolation = interpolation

    def forward(self, coeffs, atol=None, rtol=None):
        kwargs = {}

        if self.interpolation == 'cubic':
            X = torchcde.CubicSpline(coeffs)
        elif self.interpolation == 'linear':
            X = torchcde.LinearInterpolation(coeffs)
        else:
            raise ValueError("Only 'linear' and 'cubic' interpolation methods are implemented.")

        ######################
        # Easy to forget gotcha: Initial hidden state should be a function of the first observation.
        ######################
        X0 = X.evaluate(X.interval[0])
        z0 = self.initial(X0)

        if atol is not None:
            kwargs['atol'] = atol

        if rtol is not None:
            kwargs['rtol'] = rtol

        ######################
        # Actually solve the CDE.
        ######################
        z_T = torchcde.cdeint(X=X,
                              z0=z0,
                              func=self.func,
                              t=X.interval,
                              **kwargs)

        ######################
        # Both the initial value and the terminal value are returned from cdeint; extract just the terminal value,
        # and then apply a linear map.
        ######################
        z_T = z_T[:, 1]
        pred_y = self.readout(z_T)
        return pred_y

