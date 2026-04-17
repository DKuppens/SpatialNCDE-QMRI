import torch

from qmri.forward_model.ivim import ivim_coefficients_to_parameters, ivim_parameters_to_signal


def validation_NCDE_roman(model, params, val_loader, device, criterion):

    """

    :param model:
    :param params:
    :param val_loader:
    :param device:
    :param criterion:
    :return:
    """

    model.eval()

    total_signal_loss = []

    for data, cubic_coeffs, parameter_coeffs in val_loader:

        bvals = data[..., 0].float().to(device)
        signals = data[..., 1].float().to(device)

        cubic_coeffs = cubic_coeffs.float().to(device)
        parameter_coeffs = parameter_coeffs.float().to(device)

        model_coeffs = model(cubic_coeffs,
                             atol=params["model"]["CDE"]["atol"],
                             rtol=params["model"]["CDE"]["rtol"])

        if params["qmri_fit"]["model"].lower() == "ivim":
            D, Dp, f, S0 = ivim_coefficients_to_parameters(model_coeffs,
                                                           params["qmri_fit"]["parameter_ranges"],
                                                           params["qmri_fit"]["simulation_method"])

            signal_preds = ivim_parameters_to_signal(D, Dp, f, S0, bvals*(1/params["training"]["bval_norm"]))#*v100)
        else:
            raise NotImplementedError

        if params["training"]["intensity_weighted"]:
            signal_loss_per_element = (signal_preds - signals) ** 2
            intensity_per_element = torch.mean(signals, dim=1)
            intensity_per_element = intensity_per_element.unsqueeze(-1).repeat(1, signal_loss_per_element.size(-1))
            signal_loss = torch.mean(signal_loss_per_element)
            signal_loss_per_element.register_hook(
                lambda grad: grad * torch.nan_to_num(1 / intensity_per_element ** 2)
            )
        else:
            signal_loss = criterion(signal_preds, signals)

        total_signal_loss.append(signal_loss.cpu().detach().numpy())

    return total_signal_loss