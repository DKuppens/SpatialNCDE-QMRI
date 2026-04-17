import os
import torch
import torch.nn as nn
import wandb
import numpy as np

from datetime import datetime
from tqdm import tqdm
from qmri.forward_model.ivim import ivim_coefficients_to_parameters, ivim_parameters_to_signal
from models.SpatialNCDE.training_helpers import init_scheduler, forward_padding, \
    save_model_checkpoint, get_criterion, get_optimizer, compute_loss, subsample_bvals
from visualization.tmp_vis import gen_map_tmp_in_vivo
from visualization.plotting import parametermaps_comparison

def forward_pass(model, criterions, optimizer, params, loader, epoch, device, train=True):

    if not train:
        model.eval()

    epoch_results_dict: dict = dict()
    for batch in loader:
        if params["training"]["parameter_maps"]:
            batch, parameter_maps, ivim_masks, bval_masks = batch
            parameter_maps = parameter_maps.to(device).squeeze()
            targets = parameter_maps
        elif params["training"]["teacher_forcing"]:
            batch, targets, ivim_masks, bval_masks = batch
            targets = targets.to(device).squeeze()
            parameter_maps = None
        else:
            batch, ivim_masks, bval_masks = batch
            parameter_maps = None
            targets = batch[:, :, 1, ...].float().to(device)

        # If not masking the loss set
        if not params["training"]["ivim_masking"]:
            ivim_masks = torch.ones_like(ivim_masks)

        ivim_masks = ivim_masks.to(device)
        bval_masks = bval_masks.to(device)
        if params["model"]["dimensions"] == 1:
            ivim_masks = ivim_masks.squeeze()[:, None]
        total_mask = bval_masks * ivim_masks

        # Extract the signals and the bvalues
        bvals = batch[:, :, 0, ...].to(device)

        # B x T
        if params["training"]["multi_channel"]:
            signals = torch.movedim(batch.float().to(device), 2, 1)
        else:
            signals = batch[:, :, 1, ...].float().to(device).unsqueeze(1)

        # Randomly sample bvalues
        if train and params["training"]["subsample_bvals"]:
            signals, total_mask = subsample_bvals(
                bvals,
                signals,
                total_mask,
                params
            )
            # signals, total_mask = subsample_bvals_voxel(
            #     bvals,
            #     signals,
            #     total_mask,
            #     params
            # )
        if train and params["training"]["add_rician_noise"]:
            sigma = np.random.choice(np.array(params["training"]["rician_noise_sigma"]))
            noise_real = torch.normal(0, sigma, size=signals.shape).to(device)
            noise_imag = torch.normal(0, sigma, size=signals.shape).to(device)

            # add Rician noise to the simulated data
            signals = torch.sqrt(torch.pow(signals + noise_real, 2) + torch.pow(noise_imag, 2)).squeeze()

        if "ncde" in params["model"]["family"].lower():
            # Set the absolute and relative tolerance of the CDE
            atol = params["model"]["CDE"]["atol"]
            rtol = params["model"]["CDE"]["rtol"]

            # Apply scheduling for the tolerances
            if params["model"]["CDE"]["scheduler"] is not None:
                milestones = params["model"]["CDE"]["scheduler"]["milestones"]
                gamma = params["model"]["CDE"]["scheduler"]["gamma"]
                decrease_factor = gamma ** (sum(epoch >= np.array(milestones)))
                atol *= decrease_factor
                rtol *= decrease_factor

            model_coeffs = model(
                signals,
                atol=atol,
                rtol=rtol
            )
        else:
            model_coeffs = model(signals)

        if params["training"]["intermediate"]:
            model_coeffs, intermediate_coeffs = model_coeffs

        # Extract the parameters and signal predictions from the IVIM coefficients
        if params["qmri_fit"]["model"].lower() == "ivim":

            D, Dp, f, S0 = ivim_coefficients_to_parameters(
                model_coeffs,
                params["qmri_fit"]["parameter_ranges"],
                params["qmri_fit"]["simulation_method"]
            )

            signals, targets, parameter_maps, bvals, total_mask, ivim_masks, bval_masks = forward_padding(
                signals,
                targets,
                parameter_maps,
                params,
                bvals,
                total_mask,
                ivim_masks,
                bval_masks
            )

            signal_preds = ivim_parameters_to_signal(
                D, Dp, f, S0,
                bvals * (1 / params["training"]["bval_norm"])
            )
            # TODO Change parameter name to 'supervised' for clarity
            if params["training"]["parameter_maps"]:
                signal_preds = torch.cat([D, Dp, f, S0], dim=1)

            if params["training"]["intermediate"]:
                D_intermediate, Dp_intermediate, f_intermediate, S0_intermediate = ivim_coefficients_to_parameters(
                    intermediate_coeffs,
                    params["qmri_fit"]["parameter_ranges"],
                    params["qmri_fit"]["simulation_method"]
                )

                signal_preds_intermediate = ivim_parameters_to_signal(
                    D_intermediate, Dp_intermediate, f_intermediate, S0_intermediate,
                    bvals * (1 / params["training"]["bval_norm"])
                )
        else:
            raise NotImplementedError("Only the IVIM model is implemented")

        # Determine whether to the scale the loss of the curve by the fraction of the acquisitions
        # that are padding so each curve is weighted equally
        if not params["training"]["loss_scaling"]["sequence_scaling"]:
            seq_scaling = torch.ones_like(bval_masks.mean(dim=0))
        else:
            seq_scaling = bval_masks.mean(dim=1).unsqueeze(1)

        # Determine the scaling factors of the loss, only for backpropagation purposes
        ivim_scaling = params["training"]["loss_scaling"]["ivim_scaling"]
        bval_scaling = params["training"]["loss_scaling"]["bval_scaling"]
        if ivim_scaling and bval_scaling:
            # loss_scaling = total_mask.mean()
            loss_scaling = total_mask.mean(dim=0)
            loss_scaling = loss_scaling.mean()
        # Scales the loss by the fraction of data exhibiting the IVIM effect
        elif ivim_scaling:
            loss_scaling = ivim_masks.mean(dim=0)
            loss_scaling = loss_scaling.mean()
        # Scales the loss by the fraction of bvalue padding in the data
        elif bval_scaling:
            loss_scaling = bval_masks.mean()
        # Does not scale the loss
        else:
            loss_scaling = 1

        if params["training"]["loss_scaling"]["bval_weighting"]:
            bval_weighting = 1 / bvals
            bval_weighting[torch.isinf(bval_weighting)] = 1
        elif params["training"]["loss_scaling"]["bval_weighting_capped"]:
            bval_weighting = 1 / bvals
            cap = params["training"]["bval_cap"]
            bval_weighting[bval_weighting > cap] = cap
        else:
            bval_weighting = torch.ones_like(bvals)

        # TODO Change parameter name to 'supervised' for clarity
        if params["training"]["parameter_maps"]:
            seq_scaling = 1
            bval_weighting = 1

            D_lower, D_upper = params["qmri_fit"]["parameter_ranges"]["D"]
            Dp_lower, Dp_upper = params["qmri_fit"]["parameter_ranges"]["Dp"]
            f_lower, f_upper = params["qmri_fit"]["parameter_ranges"]["f"]
            S0_lower, S0_upper = params["qmri_fit"]["parameter_ranges"]["S0"]

            if params["model"]["dimensions"] == 1:
                total_mask = torch.cat([ivim_masks, ivim_masks, ivim_masks, ivim_masks], dim=-1)
                lower_tensor = torch.Tensor([D_lower, Dp_lower, f_lower, S0_lower])[None, :].to(device)
                upper_tensor = torch.Tensor([D_upper, Dp_upper, f_upper, S0_upper])[None, :].to(device)
            elif params["model"]["dimensions"] == 2:
                total_mask = total_mask[:, :4, ...]
                lower_tensor = torch.Tensor([D_lower, Dp_lower, f_lower, S0_lower])[None, :, None, None].to(device)
                upper_tensor = torch.Tensor([D_upper, Dp_upper, f_upper, S0_upper])[None, :, None, None].to(device)
            elif params["model"]["dimensions"] == 3:
                total_mask = total_mask[:, :4, ...]
                lower_tensor = torch.Tensor([D_lower, Dp_lower, f_lower, S0_lower])[None, :, None, None, None].to(device)
                upper_tensor = torch.Tensor([D_upper, Dp_upper, f_upper, S0_upper])[None, :, None, None, None].to(device)

            signal_preds = (signal_preds - lower_tensor)/(upper_tensor - lower_tensor)
            targets = (targets - lower_tensor)/(upper_tensor - lower_tensor)

        results_dict, total_loss = compute_loss(
            criterions,
            signal_preds,
            targets,
            total_mask,
            seq_scaling,
            bval_weighting,
            train,
            normalize=params["training"]["loss_normalization"],
            intensity_weighted=params["training"]["intensity_weighted"],
            fractional_intensity_weighted=params["training"]["fractional_intensity_weighting"],
            supervised=params["training"]["parameter_maps"]
        )

        # Logs each tracked metric
        for loss_metric, loss_value in results_dict.items():
            try:
                epoch_results_dict[loss_metric].append(loss_value)
            except KeyError:
                epoch_results_dict[loss_metric] = [loss_value]
        total_loss = loss_scaling * total_loss
        if params["training"]["intermediate"]:
            results_dict_intermediate, total_loss_intermediate = compute_loss(
                criterions,
                signal_preds_intermediate,
                targets,
                total_mask,
                seq_scaling,
                bval_weighting,
                train,
                normalize=params["training"]["loss_normalization"],
                intermediate=True
            )

            intermediate_factor = params["training"]["intermediate_factor"]
            final_factor = params["training"]["final_factor"]
            total_loss = total_loss * final_factor + (loss_scaling * total_loss_intermediate) * intermediate_factor
            total_loss = total_loss / (intermediate_factor + final_factor)

            # Logs each tracked metric
            for loss_metric, loss_value in results_dict_intermediate.items():
                try:
                    epoch_results_dict[loss_metric].append(loss_value.detach())
                except KeyError:
                    epoch_results_dict[loss_metric] = [loss_value.detach()]

        # Optimization step
        if train:
            total_loss.backward(retain_graph=False)
            if params["training"]["grad_clipping"]:
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()
            optimizer.zero_grad()

    # Compute mean over epoch for each metric
    for loss_metric, loss_values in epoch_results_dict.items():
        epoch_results_dict[loss_metric] = np.mean(loss_values)

    return epoch_results_dict


def train_SpatialNCDE(model, params, train_loader, val_loader, device, target_folder, wandb_data=None):
    """

    Function that handles the training of the SpatialNCDE network

    :param model: The model we want to train
    :param params: dict: Dictionary containing the parameters for the training
    :param train_loader: Pytorch Dataloader with the training data
    :param val_loader: Pytorch Dataloader with the validation data
    :param device: The device on which to run the training
    :param target_folder: The directory in which to save the model and other logging information
    :return: The trained model
    """

    # Set up the target folder where to save the model
    if target_folder is not None:
        os.makedirs(target_folder + "/model_checkpoints/")

    # Set up weights and biases logging
    if params["wandb"]:
        wandb.init(
            project=params["wandb"]["project_name"],
            name=datetime.now().strftime("%Y_%m_%d_%H%M%S_") + params["model"]["family"] + params["wandb"]["run_name"],

            config={
                "model": params["model"]["family"]
            }
        )
        if params["experiment"]["save"]:
            wandb.save(target_folder + "/parameterfile.yml")

    best_loss = np.inf
    best_model = model
    no_imp = 0

    optimizer = get_optimizer(params, model)

    criterion = get_criterion(params, device)

    scheduler = init_scheduler(params, optimizer)

    # Main training loop
    for i in tqdm(range(params["training"]["epochs"])):

        model.train()

        # Save model at checkpoints, start saving only after precursor warmup phase
        # TODO: Add saving of optimizer state, so training can be resumed from latest checkpoint.
        if params["training"]["model_checkpoint_interval"] and params["experiment"]["save"]:
            save_model_checkpoint(i, model, params["training"]["model_checkpoint_interval"], target_folder)

        # Loop over batches in dataloader
        training_results = forward_pass(
            model,
            criterion,
            optimizer,
            params,
            train_loader,
            i,
            device
        )

        # Compute validation loss
        validation_results = forward_pass(
            model,
            criterion,
            optimizer,
            params,
            val_loader,
            i,
            device,
            train=False
        )

        # Combine training and validation results
        total_results = training_results | validation_results
        lr = scheduler.get_last_lr()[0] if scheduler is not None else params["training"]["optimizer"]["learning_rate"]
        total_results["learning_rate"] = lr

        # Log stats to weights and biases
        if params["wandb"]:
            wandb.log(total_results)

            if params["wandb"]["images"]:

                maps = gen_map_tmp_in_vivo(
                    model,
                    wandb_data,
                    params["wandb"]["vis_params"],
                    params,
                    device
                )

                plotting_dict = dict()
                plotting_dict[params['wandb']['run_name']] = maps

                if not os.path.isdir(target_folder + "/progess_images/parametermaps"):
                    os.makedirs(target_folder + "/progess_images/parametermaps")

                parametermaps_comparison(
                    plotting_dict,
                    "simulation_val",
                    'P1',
                    save=target_folder + f"/progess_images/parametermaps/epoch_{i}.png",
                    interactive=False
                )

                wandb.log(
                    {
                        "parametermaps": wandb.Image(target_folder + f"/progess_images/parametermaps/epoch_{i}.png")
                    },
                    step=i+1
                )

        # Make the step for the learning rate scheduler
        if scheduler is not None:
            scheduler.step()

        # Check if model performs better than current best model, save it and reset early stopping counter
        if total_results["val_total_loss"] < best_loss:
            best_loss = total_results["val_total_loss"]
            best_model = model
            no_imp = 0
            if params["experiment"]["save"]:
                torch.save(best_model.state_dict(), target_folder + f"/model_checkpoints/best_model.pt")

        else:
            no_imp += 1
            if no_imp >= params["training"]["early_stopping_threshold"]:
                print(f"No improvement for {params['training']['early_stopping_threshold']} epochs,stopping training")
                break

    return best_model
