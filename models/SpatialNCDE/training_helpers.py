import torch
import numpy as np
import os
from pytorch_msssim import SSIM
import torch.nn.functional as F

def init_scheduler(params, optimizer):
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

    return scheduler

def get_optimizer(params: dict, model: torch.nn.Module) -> torch.optim:

    # Get the dictionary with all the network components
    if "ncde" in params["model"]["family"].lower():
        component_dict: dict = {
            "precursor": model.precursor.parameters() if params["model"]["precursor"] is not None else None,
            "initial": model.initial.parameters(),
            "cde": model.func.parameters(),
            "readout": model.readout.parameters()
        }
    elif "unet" in params["model"]["family"].lower():
        component_dict: dict = {}

    # Construct the dictionary for the optimizer
    if params["training"]["optimizer"]["individual_lrs"]:
        # List to store the specifications for each component
        optim_params = []
        individual_lrs = params["training"]["optimizer"]["individual_lrs"]
        # Loop over model components
        for component, component_params in component_dict.items():
            # Skips the precursor if it is not used
            if component_params is None:
                continue
            component_spec: dict = dict()
            component_spec["params"] = component_params
            if component in individual_lrs.keys():
                component_spec["lr"] = individual_lrs[component.lower()]
            optim_params.append(component_spec)
    else:
        optim_params = model.parameters()

    if params["training"]["optimizer"]["type"].lower() == "adam":
        optimizer = torch.optim.Adam(optim_params,
                                     lr=params["training"]["optimizer"]["learning_rate"])
    else:
        raise NotImplementedError

    return optimizer

def get_criterion(params: dict, device):

    criterions: dict = dict()

    for loss_func, loss_params in params["training"]["loss"].items():
        # Determine which loss function is to be used
        if loss_func.lower() == "mse":
            loss_module = torch.nn.MSELoss
        elif loss_func.lower() == "rmse":
            loss_module = torch.nn.MSELoss
        elif loss_func.lower() == "ssim":
            loss_module = SSIM
        elif loss_func.lower() == "mae":
            loss_module = torch.nn.L1Loss
        elif loss_func.lower() == "kl":
            loss_module = torch.nn.KLDivLoss
        else:
            raise NotImplementedError("Unsupported loss function")

        # The factor for this specific loss component, if not specified, default to 1
        loss_factor = loss_params.pop("factor", 1)
        # Determine whether this loss component needs to be optimized over, or is only for, default to 1
        optimize = loss_params.pop("optimize", True)
        # Get the specific loss module with specified parameters
        criterion = loss_module(**loss_params).to(device)

        # Store the loss module
        criterions[loss_func.lower()]: dict = dict()
        criterions[loss_func.lower()]["factor"] = loss_factor
        criterions[loss_func.lower()]["criterion"] = criterion
        criterions[loss_func.lower()]["optimize"] = optimize

    return criterions

def compute_loss(
        criterions: dict,
        signal_preds: torch.Tensor,
        targets: torch.Tensor,
        total_mask: torch.Tensor,
        seq_scaling: torch.Tensor,
        bval_weighting: torch.Tensor,
        train: bool = True,
        normalize: bool = False,
        intermediate: bool = False,
        intensity_weighted: bool = False,
        fractional_intensity_weighted: bool = False,
        supervised: bool = False
):
    results_dict: dict = dict()
    total_loss = 0
    # Prefix for logging the values
    prefix = "train_" if train else "val_"
    if intermediate:
        prefix = prefix + "intermediate_"
    # Compute loss over the batch for each of the specified functions
    for loss, loss_params in criterions.items():

        # Get the loss module and its weighting
        criterion = loss_params["criterion"]
        loss_factor = loss_params["factor"]
        if normalize:
            targets_max, _ = torch.max(targets, dim=0, keepdim=True)
            targets_min, _ = torch.min(targets, dim=0, keepdim=True)

            targets = (targets - targets_min)/targets_max
            signal_preds = (signal_preds - targets_min)/targets_max

        signal_loss = criterion(signal_preds, targets)
        # Apply scaling and masking (are set to identity operation if no scaling or masking is applied)
        signal_loss = signal_loss / seq_scaling
        signal_loss = signal_loss * bval_weighting
        if intensity_weighted:
            intensity_per_elem = torch.mean(targets, dim=1).unsqueeze(1)
            signal_loss.register_hook(lambda grad: grad * torch.nan_to_num(1/intensity_per_elem**2))

        if fractional_intensity_weighted:
            sequence_intensity = torch.sum(targets * total_mask, dim=1).unsqueeze(1)
            sequence_intensity[sequence_intensity == 0] = 1
            fractional_intensity = (targets * total_mask) / sequence_intensity
            fractional_intensity[fractional_intensity == 1] = 0
            signal_loss = signal_loss * torch.nan_to_num(1 / (1 - fractional_intensity))
            #signal_loss.register_hook(lambda grad: grad * torch.nan_to_num(1 / (1 - fractional_intensity)))


        if supervised:
            D_loss = (signal_loss[:, 0, ...] * total_mask[:, 0, ...]).sum() / total_mask[:, 0, ...].sum()
            Dp_loss = (signal_loss[:, 1, ...] * total_mask[:, 1, ...]).sum() / total_mask[:, 1, ...].sum()
            f_loss = (signal_loss[:, 2, ...] * total_mask[:, 2, ...]).sum() / total_mask[:, 2, ...].sum()
            S0_loss = (signal_loss[:, 3, ...] * total_mask[:, 3, ...]).sum() / total_mask[:, 3, ...].sum()

            if loss == "rmse":
                D_loss = torch.sqrt(D_loss)
                Dp_loss = torch.sqrt(Dp_loss)
                f_loss = torch.sqrt(f_loss)
                S0_loss = torch.sqrt(S0_loss)

            results_dict[f"{prefix}D_loss"] = D_loss.cpu().detach().item()
            results_dict[f"{prefix}Dp_loss"] = Dp_loss.cpu().detach().item()
            results_dict[f"{prefix}f_loss"] = f_loss.cpu().detach().item()
            results_dict[f"{prefix}S0_loss"] = S0_loss.cpu().detach().item()
        signal_loss = (signal_loss * total_mask).sum() / total_mask.sum()
        if loss == "rmse":
            signal_loss = torch.sqrt(signal_loss)
        # Only take those losses that we want to optimize in account for the total
        if loss_params["optimize"]:
            total_loss = total_loss + signal_loss * loss_factor

        results_dict[f"{prefix + loss}_loss"] = signal_loss.cpu().detach().item()

    results_dict[f"{prefix}total_loss"] = total_loss.cpu().detach().item()

    return results_dict, total_loss

def subsample_bvals_voxel(bvals, signals, mask, params):

    low, high = params["training"]["subsample_bvals"]
    idxs = np.ones(shape=bvals.shape)

    measurement_channels = torch.ones_like(signals[:, 2, :, ...]).to(signals.get_device())
    if params["model"]["dimensions"] == 1:
        measurement_channels *= torch.arange(1.0, bvals.shape[1] + 1).to(torch.get_device(measurement_channels))
    if params["model"]["dimensions"] == 2:
        measurement_channels *= torch.arange(1.0, bvals.shape[1] + 1).to(torch.get_device(measurement_channels))[None, :, None, None]
    for i in range(bvals.shape[0]):
        for j in range(bvals.shape[-2]):
            for k in range(bvals.shape[-1]):
                nval = np.random.randint(low, high, size=1)

                idxs[i, :, j, k]*= nval

                if (np.ceil(nval/ 2) - 1) <= (np.ceil(bvals.shape[1] / 2)):
                    lower_vals = np.random.choice(
                        np.arange(1, np.ceil(bvals.shape[1] / 2)),
                        np.ceil(nval / 2).astype(int) - 1,
                        replace=False
                    )
                else:
                    lower_vals = bvals[i, 1:np.ceil(bvals.shape[1] / 2).astype(int)]

                if np.floor(nval/ 2).astype(int) <= bvals.shape[1]:
                    higher_vals = np.random.choice(
                        np.arange(np.ceil(bvals.shape[1] / 2), bvals.shape[1]),
                        np.floor(nval / 2).astype(int),
                        replace=False
                    )
                else:
                    higher_vals = bvals[i, np.ceil(bvals.shape[1] / 2).astype(int):]

                sample_idxs = np.sort(np.concatenate((np.array([0]), lower_vals, higher_vals)))
                new_signals = signals[i, :,  sample_idxs, j, k]
                # Repeat the final measurement
                signals[i, :, :nval[0], j, k] = new_signals
                signals[i, 0, nval[0]:, j, k] = new_signals[0, -1]
                signals[i, 1, nval[0]:, j, k] = new_signals[1, -1]
                signals[i, 2, :nval[0], j, k] = torch.arange(nval[0])
                signals[i, 2, nval[0]:, j, k] = nval[0]

                # Set the bval_mask
                if params["training"]["bval_masking"]:
                    mask[i, nval[0]:, j, k] = 0

    return signals, mask

def subsample_bvals(bvals, signals, mask, params):

    low, high = params["training"]["subsample_bvals"]
    nvals = np.random.randint(low, high, size=bvals.shape[0])

    idxs = np.ones(shape=(bvals.shape[0], np.amax(nvals))) * np.amax(nvals)
    # Get new measurements channel for each sample
    measurement_channels = torch.ones_like(signals[:, 2, :, ...]).to(signals.get_device())
    if params["model"]["dimensions"] == 1:
        measurement_channels *= torch.arange(1.0, bvals.shape[1] + 1).to(torch.get_device(measurement_channels))
    if params["model"]["dimensions"] == 2:
        measurement_channels *= torch.arange(1.0, bvals.shape[1] + 1).to(torch.get_device(measurement_channels))[None, :, None, None]

    for i in range(bvals.shape[0]):
        if (np.ceil(nvals[i] / 2) - 1) <= (np.ceil(bvals.shape[1] / 2)):
            lower_vals = np.random.choice(
                np.arange(1, np.ceil(bvals.shape[1] / 2)),
                np.ceil(nvals[i] / 2).astype(int) - 1,
                replace=False
            )
        else:
            lower_vals = bvals[i, 1:np.ceil(bvals.shape[1] / 2).astype(int)]

        if np.floor(nvals[i] / 2).astype(int) <= bvals.shape[1]:
            higher_vals = np.random.choice(
                np.arange(np.ceil(bvals.shape[1] / 2), bvals.shape[1]),
                np.floor(nvals[i] / 2).astype(int),
                replace=False
            )
        else:
            higher_vals = bvals[i, np.ceil(bvals.shape[1] / 2).astype(int):]

        sample_idxs = np.sort(np.concatenate((np.array([0]), lower_vals, higher_vals)))
        idxs[i, :sample_idxs.shape[0]] = sample_idxs
        measurement_channels[i, sample_idxs.shape[0]:] = nvals[i]
        # Set the bval_mask
        if params["training"]["bval_masking"]:
            mask[i, sample_idxs.shape[0]:, ...] = 0

    idxs = idxs.T
    signals = torch.moveaxis(signals[np.arange(nvals.shape[0]), :, idxs, ...], 0, 2)
    signals[:, 2, ...] = measurement_channels[:, :signals.shape[2], ...]
    return signals, mask

def save_model_checkpoint(i, model, checkpoint_interval, target_folder):
    if not (i + 1) % checkpoint_interval or not i:
        torch.save(model.state_dict(), target_folder + f"/model_checkpoints/model_{i}.pt")

    # Save model from the most recent epoch so training can always be resumed from latest point
    torch.save(model.state_dict(), target_folder + f"/model_checkpoints/model_latest_{i}.pt")
    # Remove model checkpoint from previous epoch so that only most recent model is saved
    if i > 0:
        os.remove(target_folder + f"/model_checkpoints/model_latest_{i - 1}.pt")


def forward_padding(signals, targets, parameter_maps, params, bvals, total_mask, ivim_masks, bval_masks):
    # TODO: Rewrite with index select
    if params["training"]["forward_padding"]:
        fw_padding = params["training"]["forward_padding"]
        if params["model"]["dimensions"] == 2:
            #signal_preds = signal_preds[..., fw_padding:-fw_padding, fw_padding:-fw_padding]
            signals = signals[..., fw_padding:-fw_padding, fw_padding:-fw_padding] if signals is not None else None
            targets = targets[..., fw_padding:-fw_padding, fw_padding:-fw_padding] if targets is not None else None
            bvals = bvals[..., fw_padding:-fw_padding, fw_padding:-fw_padding] if bvals is not None else None
            ivim_masks = ivim_masks[..., fw_padding:-fw_padding, fw_padding:-fw_padding] if ivim_masks is not None else None
            bval_masks = bval_masks[..., fw_padding:-fw_padding, fw_padding:-fw_padding] if bval_masks is not None else None
            total_mask = total_mask[..., fw_padding:-fw_padding, fw_padding:-fw_padding] if total_mask is not None else None

            if params["training"]["parameter_maps"]:
                #parameter_maps_pred = parameter_maps_pred[:, fw_padding:-fw_padding, fw_padding:-fw_padding]
                # parameter_maps = parameter_maps[:, fw_padding:-fw_padding, fw_padding:-fw_padding] if parameter_maps is not None else None
                parameter_maps = parameter_maps[..., fw_padding:-fw_padding, fw_padding:-fw_padding] if parameter_maps is not None else None
        elif params["model"]["dimensions"] == 3:
            #signal_preds = signal_preds[..., fw_padding:-fw_padding, fw_padding:-fw_padding, fw_padding:-fw_padding]
            signals = signals[..., fw_padding:-fw_padding, fw_padding:-fw_padding, fw_padding:-fw_padding]
            targets = targets[..., fw_padding:-fw_padding, fw_padding:-fw_padding, fw_padding:-fw_padding]
            bvals = bvals[..., fw_padding:-fw_padding, fw_padding:-fw_padding, fw_padding:-fw_padding]
            ivim_masks = ivim_masks[..., fw_padding:-fw_padding, fw_padding:-fw_padding, fw_padding:-fw_padding]
            bval_masks = bval_masks[..., fw_padding:-fw_padding, fw_padding:-fw_padding, fw_padding:-fw_padding]
            total_mask = total_mask[..., fw_padding:-fw_padding, fw_padding:-fw_padding, fw_padding:-fw_padding]

            if params["training"]["parameter_maps"]:
                # parameter_maps_pred = parameter_maps_pred[:, fw_padding:-fw_padding, fw_padding:-fw_padding,
                #                       fw_padding:-fw_padding]
                parameter_maps = parameter_maps[:, fw_padding:-fw_padding, fw_padding:-fw_padding,
                                 fw_padding:-fw_padding]

    return signals, targets, parameter_maps, bvals, total_mask, ivim_masks, bval_masks
