from qmri.forward_model.ivim import ivim_coefficients_to_parameters, ivim_parameters_to_signal
import torch
import numpy as np
from models.SpatialNCDE.training_helpers import forward_padding


def val_SpatialNCDE(model, params, val_loader, device, criterion, epoch):

    model.eval()

    total_signal_loss, total_parameter_loss, total_loss = [], [], []

    for batch in val_loader:

        if params["training"]["parameter_maps"]:
            batch, parameter_maps = batch

            parameter_maps = parameter_maps.to(device).squeeze()

        bvals = batch[:, :, 0, ...].to(device)
        if params["training"]["multi_channel"]:
            signals = torch.movedim(batch.float().to(device), 2, 1)
            targets = batch[:, :, 1, ...].float().to(device)
        else:
            signals = batch[:, :, 1, ...].float().to(device).unsqueeze(1)
            targets = batch[:, :, 1, ...].float().to(device)

            # Randomly sample bvalues
            if params["training"]["sample_bvals"]:
                bvals, targets, signals = sample_bvals(bvals, targets, signals, params)

        if "ncde" in params["model"]["family"].lower():
            atol = params["model"]["CDE"]["atol"]
            rtol = params["model"]["CDE"]["rtol"]

            if params["model"]["CDE"]["scheduler"] is not None:
                milestones = params["model"]["CDE"]["scheduler"]["milestones"]
                gamma = params["model"]["CDE"]["scheduler"]["gamma"]
                decrease_factor = gamma ** (sum(epoch >= np.array(milestones)))
                atol *= decrease_factor
                rtol *= decrease_factor
            model_coeffs = model(signals,
                                 atol=atol,
                                 rtol=rtol)
        else:
            model_coeffs = model(signals)

        if params["qmri_fit"]["model"].lower() == "ivim":
            D, Dp, f, S0 = ivim_coefficients_to_parameters(model_coeffs,
                                                           params["qmri_fit"]["parameter_ranges"],
                                                           params["qmri_fit"]["simulation_method"])

            parameter_maps_pred = torch.cat([D, Dp, f, S0], dim=0).squeeze()

            signal_preds = ivim_parameters_to_signal(D, Dp, f, S0, bvals*(1/params["training"]["bval_norm"]))#100)

            if not params["training"]["parameter_maps"]:
                parameter_maps = None

            signal_preds, signals, targets, parameter_maps_pred, parameter_maps = forward_padding(
                signal_preds,
                signals,
                targets,
                parameter_maps_pred,
                parameter_maps,
                params
            )

        else:
            raise NotImplementedError("Only the IVIM model is implementend")

        if params["training"]["parameter_maps"]:
            parameter_loss = criterion(parameter_maps, parameter_maps_pred).to(device)
            parameter_loss_frac = params["training"]["parameter_maps"]["parameter_loss_fraction"]
            if params["training"]["signal_loss_fraction"] is None:
                signal_loss_frac = 0.5
            else:
                signal_loss_frac = params["training"]["signal_loss_fraction"]
        else:
            parameter_loss = torch.tensor(0).to(device)
            parameter_loss_frac = 0
            signal_loss_frac = 1

        if params["training"]["intensity_weighted"]:
            signal_loss_per_element = (signal_preds - signals)**2
            intensity_per_element = signals.mean(dim=1)
            # Handle dimensions difference between 2d and 3d data
            if len(signals.shape) == 4:  # [B x T x P x P] -> 2d Patches
                intensity_per_element = intensity_per_element.unsqueeze(1).repeat(1, signals.shape[1], 1, 1)
            elif len(signals.shape) == 5:
                intensity_per_element = intensity_per_element.unsqueeze(1).repeat(1, signals.shape[1], 1, 1, 1)
            signal_loss = torch.mean(signal_loss_per_element)
            signal_loss_per_element.register_hook(
                lambda grad: grad * torch.nan_to_num(1/(intensity_per_element**2))
            )
        else:
            signal_loss = criterion(signal_preds, targets)

        total_loss.append((signal_loss_frac * signal_loss + parameter_loss_frac * parameter_loss).cpu().detach().numpy())

        total_parameter_loss.append(parameter_loss.cpu().detach().numpy())

        total_signal_loss.append(signal_loss.cpu().detach().numpy())

    return np.mean(total_signal_loss), np.mean(total_parameter_loss), np.mean(total_loss)
