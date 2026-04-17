import logging
import torch

from tqdm import tqdm
from qmri.forward_model.ivim import ivim_coefficients_to_parameters, ivim_parameters_to_signal


def validation_NN(model, dataloader, parameters, metric_list, device, criterion):
    """
    train function of model based on data from train_loader, val_loader and sim_loader
    Args:
        metric_list:
        model: model object to train
        parameters: parameters dict
        metric_list: list of metrics to use for validation
        dataloader: dataloader object containing data
        criterion: loss function
        device: either cuda or cpu

    Returns:
        signal_loss: loss between predicted signal and actual signal
        parameter_loss: loss between predicted parameters and actual parameters

    """
    steps = 0
    cum_signal_loss = 0
    cum_parameter_loss = 0
    cum_total_loss = 0

    model.eval()
    logging.info("computing validation loss")

    # for data in val_data:
    for data, cubic_coeffs, parameter_coeffs in tqdm(dataloader):

        # Get the data from the batch
        xvals = data[:, :, 0].float().to(device)
        signals = data[:, :, 1].float().to(device)

        # parameter coeffs to device
        parameter_coeffs = parameter_coeffs.float().to(device)

        # data through model
        model_coefficients = model(signals)

        if parameters['training']['parameter_loss_fraction'] > 0:
            parameter_loss = criterion(model_coefficients, parameter_coeffs)
        else:
            parameter_loss = torch.tensor(0).to(device)

        # signal prediction
        if parameters['qmri_fit']['model'] == 'IVIM':
            D, Dp, f, S0 = ivim_coefficients_to_parameters(model_coefficients,
                                                           parameters['qmri_fit']['parameter_ranges'],
                                                           parameters['qmri_fit']['simulation_method'])
            signal_pred = ivim_parameters_to_signal(D, Dp, f, S0, xvals * 100)

        else:
            raise NotImplementedError('other models than IVIM not yet implemented')

        # calculate signal loss
        signal_loss = criterion(signal_pred, signals)

        # compute total loss
        total_loss = (1 - parameters['training']['parameter_loss_fraction']) * signal_loss + \
                     parameters['training']['parameter_loss_fraction'] * parameter_loss

        cum_signal_loss = cum_signal_loss + signal_loss.cpu().detach().numpy()
        cum_parameter_loss = cum_parameter_loss + parameter_loss.cpu().detach().numpy()
        cum_total_loss = cum_total_loss + total_loss.cpu().detach().numpy()
        steps += 1

        # compute metrics
        for metric in metric_list:
            metric.compute(torch.flatten(signal_pred).cpu().detach().numpy(),
                           torch.flatten(signals).cpu().detach().numpy())
            metric.update()

    signal_loss = cum_signal_loss / steps
    parameter_loss = cum_parameter_loss / steps
    total_loss = cum_total_loss / steps

    for metric in metric_list:
        metric.average()
        metric.log('signal')
        metric.clear_cache()

    return signal_loss, parameter_loss, total_loss, metric_list

