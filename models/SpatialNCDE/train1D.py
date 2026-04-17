import os
import torch
from datetime import datetime
import wandb
from tqdm import tqdm
import numpy as np

from qmri.forward_model.ivim import ivim_coefficients_to_parameters, ivim_parameters_to_signal
from models.SpatialNCDE.validation1D import validation_NCDE_roman

def train_NCDE_roman(model, params, train_loader, val_loader, device, target_folder):

    """

    :param model:
    :param params:
    :param train_loader:
    :param val_loader:
    :param device:
    :param target_folder:
    :return:
    """

    if target_folder is not None:
        os.makedirs(target_folder + "/model_checkpoints/")

    if params["wandb"]:
        wandb.init(
            project=params["wandb"]["project_name"],
            name=datetime.now().strftime("%Y_%m_%d_%H%M%S_") + params["model"]["family"] + params["wandb"]["run_name"],

            config={
                "model": params["model"]["family"]
            }
        )
        wandb.save(target_folder + "/parameterfile.yml")

    best_loss = np.inf
    best_model = model
    no_imp = 0

    signal_losses, val_signal_losses = [], []

    if params["training"]["optimizer"]["type"].lower() == "adam":
        optimizer = torch.optim.Adam(model.parameters(),
                                     lr=params["training"]["optimizer"]["learning_rate"])
    else:
        raise NotImplementedError

    if params["training"]["optimizer"]["scheduler"]:
        scheduler_params = params["training"]["optimizer"]["scheduler"]
        scheduler_params["optimizer"] = optimizer
        if scheduler_params["scheduler"].lower() == "step":
            scheduler = torch.optim.lr_scheduler.StepLR
        elif scheduler_params["scheduler"].lower() == "multistep":
            scheduler = torch.optim.lr_scheduler.MultiStepLR
        else:
            raise NotImplementedError("Other lr scheduler not yet implemented")
        scheduler_params.pop("scheduler")
        scheduler = scheduler(**scheduler_params)
    else:
        scheduler = None

    if params["training"]["loss"].lower() == "mse":
        criterion = torch.nn.MSELoss(reduction="mean").to(device)
    else:
        raise NotImplementedError

    for i in tqdm(range(params["training"]["epochs"])):
        epoch_signal_loss = []

        model.train()

        if params["training"]["model_checkpoint_interval"]:
            if not i % params["training"]["model_checkpoint_interval"]:
                torch.save(model, target_folder + f"/model_checkpoints/model_{i}.pt")

            torch.save(model, target_folder + f"/model_checkpoints/model_latest_{i}.pt")

            if i > 0:
                os.remove(target_folder + f"/model_checkpoints/model_latest_{i-1}.pt")

        for data, cubic_coeffs, parameter_coeffs in train_loader:

            steps = 0

            if steps > params["training"]["steps_per_epoch"]:
                break

            steps += 1

            bvals = data[..., 0].float().to(device)
            signals = data[..., 1].float().to(device)

            optimizer.zero_grad()

            cubic_coeffs = cubic_coeffs.float().to(device)
            parameter_coeffs = parameter_coeffs.float().to(device)

            model_coeffs = model(cubic_coeffs,
                                 atol=params["model"]["CDE"]["atol"],
                                 rtol=params["model"]["CDE"]["rtol"])

            if params["qmri_fit"]["model"].lower() == "ivim":
                D, Dp, f, S0 = ivim_coefficients_to_parameters(model_coeffs,
                                                               params["qmri_fit"]["parameter_ranges"],
                                                               params["qmri_fit"]["simulation_method"])
                signal_preds = ivim_parameters_to_signal(D, Dp, f, S0, bvals * (1/params["training"]["bval_norm"]))#100)


            if params["training"]["intensity_weighted"]:
                signal_loss_per_element = (signal_preds - signals)**2
                intensity_per_element = torch.mean(signals, dim=1)
                intensity_per_element = intensity_per_element.unsqueeze(-1).repeat(1, signal_loss_per_element.size(-1))
                signal_loss = torch.mean(signal_loss_per_element)
                signal_loss_per_element.register_hook(
                    lambda grad: grad * torch.nan_to_num(1/intensity_per_element**2)
                )
            else:
                signal_loss = criterion(signal_preds, signals)

            signal_loss.backward()
            optimizer.step()

            epoch_signal_loss.append(signal_loss.cpu().detach().numpy())

        val_signal_loss = validation_NCDE_roman(model, params, val_loader, device, criterion)

        training_loss = np.mean(epoch_signal_loss)
        val_loss = np.mean(val_signal_loss)

        val_signal_losses.append(val_loss)
        signal_losses.append(training_loss)

        if scheduler is not None:
            scheduler.step()

        if params["wandb"]:
            wandb.log({
                "train_signal_loss": training_loss,
                "val_signal_loss": val_loss,
                "learning_rate": scheduler.get_last_lr()[0] if scheduler is not None else params["training"]["optimizer"]["learning_rate"]
            })

        if val_loss < best_loss:
            best_loss = val_loss
            best_model = model
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= params["training"]["early_stopping_threshold"]:
                print(f"No improvement for {params['training']['early_stopping_threshold']} epochs, stopping trainig")
                break

    return best_model