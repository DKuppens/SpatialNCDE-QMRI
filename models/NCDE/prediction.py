import torch
import numpy as np
import torchio

from tqdm import tqdm
from torch.utils.data import DataLoader
from qmri.forward_model.ivim import ivim_coefficients_to_parameters, ivim_parameters_to_signal
from utils.data_modification.modify_data import multiple_lists_to_list_of_dicts
from utils.data_modification.collate_data import DataCollater


def prediction(model, subject, parameters, device):
    """
    evaluates a model on in vivo data from dataloader
    Args:
        model: model to use for evaluation
        parameters: parameters
        subject: subject containing test data
        device: device, either cuda or cpu

    Returns:
        predicted_parameters_list_flattened: list of predicted parameters
        predicted_signals_list: list of predicted signals
    """
    model.eval()
    signals_array = subject.get('signals').numpy()
    xvals_array = subject.get('xvals').numpy()
    signals = np.reshape(signals_array, (signals_array.shape[0], signals_array.shape[1] *
                                         signals_array.shape[2] *
                                         signals_array.shape[3])).transpose().tolist()
    xvals = np.reshape(xvals_array, (xvals_array.shape[0], xvals_array.shape[1] *
                                     xvals_array.shape[2] *
                                     xvals_array.shape[3])).transpose().tolist()
    xvals *= len(signals)
    flattened_data = multiple_lists_to_list_of_dicts(signals, 'signals', xvals, 'xvals')
    test_loader = DataLoader(flattened_data, batch_size=parameters['test']['batch_size'],
                             shuffle=False, collate_fn=DataCollater.collate_data, drop_last=False)

    predicted_parameters_list, predicted_signals_list = [], []
    for data, coeffs in tqdm(test_loader):
        predicted_parameters, signals, predicted_signals = prediction_step_NCDE(model, data, coeffs, parameters, device)
        predicted_parameters_list.append(predicted_parameters)

    for key in predicted_parameters_list[0].keys():
        array = np.concatenate([sublist[key] for sublist in predicted_parameters_list], axis=0).squeeze()
        if len(array.shape) == 2:
            first_dim = array.shape[1]
        else:
            first_dim = 1
        structured_array = np.reshape(np.transpose(array), (first_dim, signals_array.shape[1],
                                                            signals_array.shape[2], signals_array.shape[3]))
        subject.add_image(torchio.Image(tensor=torch.Tensor(structured_array)), f'prediction_{key}')
    return subject


def prediction_step_NCDE(model, data, coeffs, parameters, device):
    """
    step of prediction from data using model
    Args:
        model: model to use for evaluation
        parameters: parameters
        data: data
        device: device, either cuda or cpu

    Returns:
        prediction: predicted parameters
        signals: supervision signals
        signal_pred: predicted signals
    """
    # initialize prediction dict
    prediction = {}

    # Get the data from the batch
    xvals = data[:, :, 0].float().to(device)
    signals = data[:, :, 1].float().to(device)

    # data through model
    model = model.to(device)
    coeffs = coeffs.to(device)
    model_coefficients = model(coeffs, parameters['model']['CDE']['atol'],
                               parameters['model']['CDE']['rtol'])

    if parameters['qmri_fit']['model'] == 'IVIM':
        D, Dp, f, S0 = ivim_coefficients_to_parameters(model_coefficients, parameters['qmri_fit']['parameter_ranges'],
                                                       parameters['qmri_fit']['simulation_method'])
        signal_pred = ivim_parameters_to_signal(D, Dp, f, S0, xvals * 100)
        prediction['signal_pred'] = signal_pred.cpu().detach().numpy()
        prediction['D'] = D.cpu().detach().numpy()
        prediction['Dp'] = Dp.cpu().detach().numpy()
        prediction['f'] = f.cpu().detach().numpy()
        prediction['S0'] = S0.cpu().detach().numpy()
    else:
        raise NotImplementedError('other models than IVIM not yet implemented')

    return prediction, signals, signal_pred
