import torch

from models.NCDE.NCDE import NeuralCDE, ConvolutionalReadout
from models.NN.NN import NN
from models.SpatialNCDE.SpatialNCDE import SNCDE
from models.SpatialNCDE.NCDE import NCDE
from models.SpatialNCDE.UNet import UNetModel, UNetModelFixedBvals
from models.SpatialNCDE.transformer import VitFull, ViTFixed
from models.SpatialNCDE.readout import IVIMNet

def create_model(parameters, device):
    """
    creates or loads model object
    Args:
        parameters: parameters specifying model loading or setup
        device: cuda or cpu

    Returns:
        model: model object

    """
    if parameters['model']['pretrained']:
        model = torch.load(parameters['model']['pretrained_model_path'], map_location=device)

    else:
        # create new model
        if parameters['model']['family'] == 'NCDE':
            model = NeuralCDE(input_channels=parameters['model']['initial']['input_channels'],
                              output_channels=parameters['model']['readout']['output_channels'],
                              parameters=parameters,
                              device=device).to(device)
        elif parameters['model']['family'] == 'NN':
            model = NN(parameters=parameters, device=device).to(device)
        elif parameters['model']['family'] == 'NCDE3D':
            model = [NeuralCDE(input_channels=parameters['model']['initial']['input_channels'],
                               output_channels=parameters['model']['readout']['output_channels'],
                               parameters=parameters,
                               device=device).to(device),
                     ConvolutionalReadout(parameters['model']['readout']['output_channels'],
                                          parameters['model']['readout']['parallel_heads'])]
        elif parameters["model"]["family"].lower() == "spatialncde":
            model = SNCDE(parameters["model"]).to(device)
        elif parameters["model"]["family"].lower() == "1dncde":
            model = NCDE(parameters["model"]).to(device)
        elif parameters["model"]["family"].lower() == "unet":
            model = UNetModel(parameters["model"]).to(device)
        elif parameters["model"]["family"].lower() == "unetfixed":
            model = UNetModelFixedBvals(parameters["model"]).to(device)
        elif parameters["model"]["family"].lower() == "vit":
            model = VitFull(parameters["model"]).to(device)
        elif parameters["model"]["family"].lower() == "vitfixed":
            model = ViTFixed(parameters["model"]).to(device)
        elif parameters["model"]["family"].lower() == "ivimnet":
            model = IVIMNet(parameters["model"]).to(device)
        else:
            raise NotImplementedError('Other models than NCDE not implemented')

    return model


def load_model(path):
    """
    load model from path
    Args:
        path: path to load model from

    Returns:
        model: model object

    """
    model = torch.load(path)
    return model
