import torch
import numpy as np
import torchio

from tqdm import tqdm
from torch.utils.data import DataLoader
from utils.data_modification.modify_data import multiple_lists_to_list_of_dicts
from utils.data_modification.collate_data import DataCollater

from models.classical_fitting.LSQ.least_squares import fit_least_squares_array_ivim
from qmri.forward_model.ivim import ivim_parameters_to_signal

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

    test_loader = DataLoader(flattened_data, batch_size=parameters['visualization']['batch_size'],
                             shuffle=False, collate_fn=DataCollater.collate_data, drop_last=False)

    predicted_parameters_list, predicted_signals_list = [], []
    for data, coeffs in tqdm(test_loader):
        predicted_parameters, signals, predicted_signals = prediction_step_LSQ(model, data, parameters, device)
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
    #print(subject)
    return subject


def prediction_step_LSQ(model, data, parameters, device):
    """
    step of prediction from data using LSQ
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

    xvals = data[:, :, 0].numpy()
    signals = data[:, :, 1].numpy()

    if parameters['qmri_fit']['model'] == 'IVIM':
        parameter_ranges = [[parameters['qmri_fit']['parameter_ranges']['D'][0],
                             parameters['qmri_fit']['parameter_ranges']['f'][0],
                             parameters['qmri_fit']['parameter_ranges']['Dp'][0],
                             parameters['qmri_fit']['parameter_ranges']['S0'][0]],
                            [parameters['qmri_fit']['parameter_ranges']['D'][1],
                             parameters['qmri_fit']['parameter_ranges']['f'][1],
                             parameters['qmri_fit']['parameter_ranges']['Dp'][1],
                             parameters['qmri_fit']['parameter_ranges']['S0'][1]]]
        xvals *= 100
        prediction['D'], prediction['f'], prediction['Dp'], prediction['S0'] = fit_least_squares_array_ivim(
            xvals[0, :].squeeze(), signals, S0_output=True, fitS0=True, bounds=parameter_ranges, njobs=1)
        signal_pred = ivim_parameters_to_signal(torch.tensor(prediction['D']), torch.tensor(prediction['Dp']),
                                                torch.tensor(prediction['f']), torch.tensor(prediction['S0']),
                                                torch.tensor(np.transpose(xvals)))
        prediction['signal_pred'] = signal_pred.cpu().detach().numpy().transpose()
    else:
        raise NotImplementedError('other models than IVIM not yet implemented')

    return prediction, signals, signal_pred
