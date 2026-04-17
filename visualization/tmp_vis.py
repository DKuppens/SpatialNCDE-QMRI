import torch
import tqdm
import os
import pickle
from typing import Union
import torchio

from utils.data_modification.irregular_data import prepare_multi_channel_patch
from qmri.forward_model.ivim import ivim_coefficients_to_parameters, ivim_parameters_to_signal
from visualization.tmp_pad_img import pad_img_whole, pad_img
from models.classical_fitting.LSQ.prediction import prediction

from torchcde import hermite_cubic_coefficients_with_backward_differences

def process_and_fill_batch(
        model: torch.nn.Module,
        batch: torch.Tensor,
        batch_coords: list[tuple[int, int, int]],
        patch_size: int,
        val_frac: float,
        param_maps: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        training_params: dict,
        req_paddings:Union[ None, list[int]] = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

    D_map, Dp_map, f_map, S0_map = param_maps

    if training_params["training"]["base"]:
        batch = hermite_cubic_coefficients_with_backward_differences(torch.swapaxes(batch, 1, 2).squeeze())

    model_coeffs = model(batch)

    if training_params["training"]["intermediate_factor"]:
        model_coeffs, _ = model_coeffs
        #_, model_coeffs = model_coeffs

    D_batch, Dp_batch, f_batch, S0_batch = ivim_coefficients_to_parameters(
        model_coeffs,
        training_params["qmri_fit"]["parameter_ranges"],
        training_params["qmri_fit"]["simulation_method"]
    )

    # Transfer maps to cpu
    D_batch = D_batch.detach().cpu()
    Dp_batch = Dp_batch.detach().cpu()
    f_batch = f_batch.detach().cpu()
    S0_batch = S0_batch.detach().cpu()

    for batch_idx in range(D_batch.shape[0]):
        D = D_batch[batch_idx, ...].squeeze()
        Dp = Dp_batch[batch_idx, ...].squeeze()
        f = f_batch[batch_idx, ...].squeeze()
        S0 = S0_batch[batch_idx, ...].squeeze()
        i, j, k = batch_coords[batch_idx]
        if patch_size == 0:
            padding = determine_padding(training_params["model"])
            req_paddings_tmp = [-req_padding if req_padding else None for req_padding in req_paddings]
            excl_dim = training_params["training"]["excl_dim"]

            req_paddings_tmp[1], req_paddings_tmp[2] = req_paddings_tmp[2], req_paddings_tmp[1]

            if excl_dim is not None:
                D = D[:req_paddings_tmp[1], :req_paddings_tmp[2]]
                Dp = Dp[:req_paddings_tmp[1], :req_paddings_tmp[2]]
                f = f[:req_paddings_tmp[1], :req_paddings_tmp[2]]
                S0 = S0[:req_paddings_tmp[1], :req_paddings_tmp[2]]

                if padding > 0:
                    end_padding = [-(padding + req_paddings[1]), -(padding + req_paddings[2])]
                else:
                    end_padding = [None, None]

                if training_params["training"]["median_norm"]:
                    S0_values = batch[:, 1, 0, padding:end_padding[0], padding:end_padding[1]].squeeze()
                    S0 *= S0_values.cpu()
                end_padding[0], end_padding[1] = end_padding[1], end_padding[0]
                D_map[i, padding:end_padding[0], padding:end_padding[1]] += D * val_frac
                Dp_map[i, padding:end_padding[0], padding:end_padding[1]] += Dp * val_frac
                f_map[i, padding:end_padding[0], padding:end_padding[1]] += f * val_frac
                S0_map[i, padding:end_padding[0], padding:end_padding[1]] += S0 * val_frac
            else:

                if padding > 0:
                    end_padding = [-(padding + req_paddings[0]), -(padding + req_paddings[1]), -(padding + req_paddings[2])]
                else:
                    end_padding = [None, None, None]

                if training_params["training"]["median_norm"]:
                    S0_values = batch[:, 1, 0, padding:end_padding[0], padding:end_padding[1], padding:end_padding[2]].squeeze()
                    S0 *= S0_values.cpu()

                D = D[:req_paddings_tmp[0], :req_paddings_tmp[1], :req_paddings_tmp[2]]
                Dp = Dp[:req_paddings_tmp[0], :req_paddings_tmp[1], :req_paddings_tmp[2]]
                f = f[:req_paddings_tmp[0], :req_paddings_tmp[1], :req_paddings_tmp[2]]
                S0 = S0[:req_paddings_tmp[0], :req_paddings_tmp[1], :req_paddings_tmp[2]]

                D_map[padding:end_padding[0], padding:end_padding[1], padding:end_padding[2]] += D * val_frac
                Dp_map[padding:end_padding[0], padding:end_padding[1], padding:end_padding[2]] += Dp * val_frac
                f_map[padding:end_padding[0], padding:end_padding[1], padding:end_padding[2]] += f * val_frac
                S0_map[padding:end_padding[0], padding:end_padding[1], padding:end_padding[2]] += S0 * val_frac



        else:
            if len(D.shape) == 3:
                D_map[i:i + patch_size, j:j + patch_size, k:k+patch_size] += D * val_frac
                Dp_map[i:i + patch_size, j:j + patch_size, k:k+patch_size] += Dp * val_frac
                f_map[i:i + patch_size, j:j + patch_size, k:k+patch_size] += f * val_frac
                S0_map[i:i + patch_size, j:j + patch_size, k:k+patch_size] += S0 * val_frac
            else:
                D_map[i:i + patch_size, j:j + patch_size, k] += D * val_frac
                Dp_map[i:i + patch_size, j:j + patch_size, k] += Dp * val_frac
                f_map[i:i + patch_size, j:j + patch_size, k] += f * val_frac
                S0_map[i:i + patch_size, j:j + patch_size, k] += S0 * val_frac

    return D_map, Dp_map, f_map, S0_map

def patch_batch_process(
        model: torch.nn.Module,
        slice_img: torch.Tensor,
        xvals: torch.Tensor,
        patch_size: int,
        total_patch_size: int,
        batch_size: int,
        device: torch.device,
        training_params: dict,
        req_paddings: Union[None, list[int]] = None,
        excl_dim: Union[None, int] = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

    if req_paddings is None:
        req_paddings = [0, 0, 0]

    batch: list = []
    batch_coords: list[tuple[int, int, int]] = []

    # Create empty parameter maps to fill
    D_map = torch.zeros(slice_img.shape[2:])
    Dp_map = torch.zeros(slice_img.shape[2:])
    f_map = torch.zeros(slice_img.shape[2:])
    S0_map = torch.zeros(slice_img.shape[2:])

    if patch_size == 0:
        # Move excluded axis forward
        if excl_dim is not None:
            # Create empty parameter maps to fill
            slice_img = torch.moveaxis(slice_img, excl_dim + 2, 0)

            req_paddings[excl_dim], req_paddings[0] = req_paddings[0], req_paddings[excl_dim]

            D_map = torch.moveaxis(D_map, excl_dim, 0)
            Dp_map = torch.moveaxis(Dp_map, excl_dim, 0)
            f_map = torch.moveaxis(f_map, excl_dim, 0)
            S0_map = torch.moveaxis(S0_map, excl_dim, 0)
        else:
            slice_img = slice_img.unsqueeze(0)
        for i in tqdm.tqdm(range(slice_img.shape[0])):
            single_slice = slice_img[i, ...]
            batch: torch.Tensor = single_slice.unsqueeze(0).to(device)
            batch_coords = [(i if excl_dim is not None else 0, 0, 0)]

            D_map, Dp_map, f_map, S0_map = process_and_fill_batch(
                model,
                batch,
                batch_coords,
                patch_size,
                1,
                (D_map, Dp_map, f_map, S0_map),
                training_params,
                req_paddings=req_paddings
            )
        padding = determine_padding(training_params["model"])

        # Move the excluded dimension back to its original position
        if excl_dim is not None:
            req_paddings[excl_dim], req_paddings[0] = req_paddings[0], req_paddings[excl_dim]

            D_map = torch.moveaxis(D_map, 0, excl_dim)
            Dp_map = torch.moveaxis(Dp_map, 0, excl_dim)
            f_map = torch.moveaxis(f_map, 0, excl_dim)
            S0_map = torch.moveaxis(S0_map, 0, excl_dim)

        for i in range(3):
            # When using 1D model no need to slice the image as it is not padded in any way
            if padding == 0 and sum(req_paddings) == 0:
                break
            # Skip over the excluded dimension, if there is one
            if i == excl_dim:
                continue
            # Get a list of the indices that fall in the desired range
            indices: torch.Tensor = torch.tensor([j for j in range(padding, D_map.shape[i] - (padding + req_paddings[i]))])
            # Select the specified indices in each parameter map
            D_map = torch.index_select(D_map, dim=i, index=indices)
            Dp_map = torch.index_select(Dp_map, dim=i, index=indices)
            f_map = torch.index_select(f_map, dim=i, index=indices)
            S0_map = torch.index_select(S0_map, dim=i, index=indices)

    else:
        stride = patch_size
        val_frac = 1
        strides = [stride if i != excl_dim else 1 for i in range(3)]

        loop_end = [slice_img.shape[i] - total_patch_size if i-2 != excl_dim else slice_img.shape[i] for i in range(2, 5)]

        # Loop over pixels, can ignore those only added for the padding
        for i in tqdm.tqdm(range(0, loop_end[0] + 1, strides[0])):
            for j in range(0, loop_end[1] + 1, strides[1]):
                for k in range(0, loop_end[2], strides[2]):
                    # Take the specified patch out of the image
                    patch = slice_img
                    # Get starting coordinates of patch
                    coords: tuple[int, int, int] = (i, j, k)
                    dims: list[int] = list(range(3))
                    # Loop over dimensions and coordinates to determine the slice
                    for dim, coord in zip(dims, coords):
                        # For the dimensions along which the patch is sliced we only need one voxel of depth
                        if dim == excl_dim:
                            indices: list = [idx for idx in range(coord, coord+1)]
                        # For the other dimensions take a patch of specified size
                        else:
                            indices: list = [idx for idx in range(coord, coord+total_patch_size)]

                        patch: torch.Tensor = torch.index_select(patch, dim=dim+2, index=torch.tensor(indices))
                    if total_patch_size != 1:
                        patch = patch.squeeze()
                    # Add dummy dimension for concatenation
                    batch.append(patch.unsqueeze(0))
                    # Add coords to the batch
                    batch_coords.append((i, j, k))
                    # Check if a batch is full
                    if len(batch) == batch_size:
                        batch: torch.Tensor = torch.cat(batch, dim=0).to(device)
                        D_map, Dp_map, f_map, S0_map = process_and_fill_batch(
                            model,
                            batch,
                            batch_coords,
                            patch_size,
                            val_frac,
                            (D_map, Dp_map, f_map, S0_map),
                            training_params
                        )
                        batch: list = []
                        batch_coords: list = []

        # Combine the trailing patches if number of patches is not divisible by batch size
        if batch:
            batch: torch.Tensor = torch.cat(batch, dim=0).to(device)
            D_map, Dp_map, f_map, S0_map = process_and_fill_batch(
                model,
                batch,
                batch_coords,
                patch_size,
                val_frac,
                (D_map, Dp_map, f_map, S0_map),
                training_params
            )

        for i in range(3):
            if total_patch_size == 1 and sum(req_paddings) == 0:
                break
            if i == excl_dim:
                continue
            idxs: torch.Tensor = torch.tensor([j for j in range(total_patch_size, D_map.shape[i] - req_paddings[i] - total_patch_size)])
            D_map = torch.index_select(D_map, dim=i, index=idxs)
            Dp_map = torch.index_select(Dp_map, dim=i, index=idxs)
            f_map = torch.index_select(f_map, dim=i, index=idxs)
            S0_map = torch.index_select(S0_map, dim=i, index=idxs)

    signal_preds = ivim_parameters_to_signal(
        D_map, Dp_map, f_map, S0_map,
        xvals * (1 / training_params["training"]["bval_norm"])
    )

    return D_map, Dp_map, f_map, S0_map, signal_preds


def determine_min_patch_size(model_params: dict) -> int:
    """

    Determine the minimal patch size necessary for the selected model.

    :param model_params: Parameters specifying the model configuration
    :return: The minimal patch size (side length)
    """
    if model_params["family"].lower() == "spatialncde":
        if model_params["precursor"] is not None:
            unet_params: dict = model_params["precursor"]
        else:
            unet_params: dict = model_params["readout"]
        if unet_params["type"].lower() == "vit":
            raise Exception("ViT Network requires a fixed patch size, cannot feed entire image at once")
    elif "unet" in model_params["family"].lower():
        unet_params: dict = model_params
    elif model_params["family"].lower() == "1dncde":
        min_patch_size: int = 1
        return min_patch_size
    elif model_params["family"].lower() == "ivimnet":
        min_patch_size: int = 1
        return min_patch_size
    else:
        raise Exception("Invalid model type for whole scan reproduction, use patched processing")

    if "tiny" in unet_params["type"]:
        min_patch_size: int = 4
    elif "small" in unet_params["type"]:
        min_patch_size: int = 8
    else:
        min_patch_size: int = 16

    return min_patch_size


def determine_padding(model_params: dict) -> int:

    padding: int = 0

    if model_params["family"].lower() == "spatialncde":
        if model_params["precursor"] is not None:
            if model_params["precursor"]["type"].lower() == "vit":
                raise Exception("ViT Network requires a fixed patch size, cannot feed entire image at once")
            padding += model_params["precursor"]["forward_padding"]
            #unet_params: dict = model_params["precursor"]
        if "unet" in model_params["readout"]["type"].lower():
            padding += model_params["readout"]["forward_padding"]
    elif "unet" in model_params["family"].lower():
        padding += model_params["forward_padding"]
    elif model_params["family"].lower() == "1dncde":
        padding: int = 0
        return padding
    elif model_params["family"].lower() == "ivimnet":
        padding: int = 0
        return padding
    else:
        raise Exception("Invalid model type for whole scan reproduction, use patched processing")

    return padding


def gen_map_tmp_in_vivo(
        model,
        data: dict,
        vis_params: dict,
        training_params: dict,
        device: torch.device
) -> dict:

    maps: dict = dict()

    model.eval()
    # Loop over data types, i.e.: simulation and in vivo data
    for data_type in data.keys():
        if not data[data_type]:
            continue
        # Loop over the studies to visualize
        for study in data[data_type]["train"]:
            maps[study] = dict()

            # Get the right dataset
            for scan_set in vis_params["data"][data_type]["train"]:
                if scan_set["name"] == study:
                    break

            # Get the patient ids to process and store the path

            if data_type == "in_vivo":
                patient_ids = scan_set["patient_ids"]
                maps[study]["path"] = scan_set["path"]
            else:
                patient_ids = [i+1 for i in range(len(data[data_type]["train"][study]))]

            # Set batch size
            batch_size: int = vis_params["visualization"]["batch_size"]

            patch_size: int = vis_params["visualization"]["patch_size"]
            forward_padding: Union[int, None] = training_params["training"]["forward_padding"]
            forward_padding: int = forward_padding if type(forward_padding) is int else 0

            # Compute the size of the patch fed into the model
            total_patch_size: int = patch_size + 2 * forward_padding

            # Loop over the scans in the study
            for single_scan, p_id in zip(data[data_type]["train"][study], patient_ids):
                # Set up the dict in which to store the parameter maps
                maps[study][f"P{p_id}"]: dict = dict()

                xvals: torch.Tensor = single_scan.get("xvals").data  # [nbvals, 1, 1, 1]
                signals: torch.Tensor = single_scan.get("signals").data  # [B, H, W, D]
                try:
                    valid_mask: torch.Tensor = single_scan.get("valid_mask").data  # [H, W, D]
                except AttributeError:
                    valid_mask: torch.Tensor = torch.ones_like(signals)

                maps[study][f"P{p_id}"]["signals"] = signals
                maps[study][f"P{p_id}"]["xvals"] = xvals
                maps[study][f"P{p_id}"]["valid_mask"] = valid_mask
                try:
                    maps[study][f"P{p_id}"]["zero_mask"] = single_scan.get("zero_mask").data
                except AttributeError:
                    pass

                if data_type != "in_vivo":
                    maps[study][f"P{p_id}"]["D_gt"]: torch.Tensor = torch.Tensor(single_scan.get("D_image").data)
                    maps[study][f"P{p_id}"]["Dp_gt"]: torch.Tensor = torch.Tensor(single_scan.get("Dp_image").data)
                    maps[study][f"P{p_id}"]["f_gt"]: torch.Tensor = torch.Tensor(single_scan.get("f_image").data)
                    maps[study][f"P{p_id}"]["S0_gt"]: torch.Tensor = torch.Tensor(single_scan.get("S0_image").data)
                    if "noiseless_signals" in maps[study][f"P{p_id}"].keys():
                        maps[study][f"P{p_id}"]["noiseless_signals"]: torch.Tensor = torch.Tensor(single_scan.get("noiseless_signals").data)

                if training_params["training"]["multi_channel"]:
                    signals, _ = prepare_multi_channel_patch(
                        [xvals],
                        [signals],
                        xvals.shape[0]
                        #bval_masking=False
                    )

                    signals = torch.moveaxis((signals.squeeze(0)), 1, 0)
                else:
                    signals = signals.unsqueeze(0)


                if patch_size == 0:

                    min_patch_size: int = determine_min_patch_size(training_params["model"])
                    padding: int = determine_padding(training_params["model"])
                    excl_dim: int = vis_params["visualization"]["excl_dim"]
                    slice_img, req_paddings = pad_img_whole(signals, min_patch_size, padding, excl_dim)

                    D_map, Dp_map, f_map, S0_map, signal_preds = patch_batch_process(
                        model,
                        slice_img,
                        xvals,
                        patch_size,
                        total_patch_size,
                        batch_size,
                        device,
                        training_params,
                        req_paddings=req_paddings,
                        excl_dim=excl_dim
                    )
                else:
                    # Pad the image to ensure each pixel will have en equal number of predictions
                    excl_dim = vis_params["visualization"]["excl_dim"]
                    if patch_size == 1:
                        slice_img = signals
                    else:
                        slice_img = pad_img(signals, total_patch_size, excl_dim=excl_dim)

                    excl_dim = vis_params["visualization"]["excl_dim"]

                    # Turn the padded image into patches and combine those into patches
                    D_map, Dp_map, f_map, S0_map, signal_preds = patch_batch_process(
                        model,
                        slice_img,
                        xvals,
                        patch_size,
                        total_patch_size,
                        batch_size,
                        device,
                        training_params,
                        req_paddings=None,
                        excl_dim=excl_dim
                    )


                maps[study][f"P{p_id}"]["D"] = D_map
                maps[study][f"P{p_id}"]["Dp"] = Dp_map
                maps[study][f"P{p_id}"]["f"] = f_map
                maps[study][f"P{p_id}"]["S0"] = S0_map

                maps[study][f"P{p_id}"]["signal_pred"] = signal_preds

                if vis_params["experiment"]["save_per_scan"]:
                    target_root = vis_params["experiment"]["target_folder"] + "parametermaps/"
                    target = target_root + vis_params["experiment"]["save_name"]
                    os.makedirs(target_root, exist_ok=True)
                    tmp = target[:-5] + "_tmp_.pckl"
                    with open(tmp, "wb") as f:
                        pickle.dump(maps, f)
                    # atomic move
                    os.replace(tmp, target)
                    print(f"Saved Intermediate Parameter Maps at {target}")

    return maps


def gen_map_LSQ(data: dict, params: dict) -> dict:

    maps: dict = dict()

    for data_type in data.keys():
        if not data[data_type]:
            continue

        for study in data[data_type]["train"]:

            maps[study]: dict = dict()

            for scan_set in params["data"][data_type]["train"]:
                if scan_set["name"] == study:
                    break

            if data_type == "in_vivo":
                patient_ids = scan_set["patient_ids"]
                maps[study]["path"] = scan_set["path"]
            else:
                patient_ids = [i + 1 for i in range(len(data[data_type]["train"][study]))]

            for single_scan, p_id in zip(data[data_type]["train"][study], patient_ids):
                maps[study][f"P{p_id}"]: dict = dict()

                maps[study][f"P{p_id}"]: dict = dict()

                xvals: torch.Tensor = single_scan.get("xvals").data
                signals: torch.Tensor = single_scan.get("signals").data
                mask: torch.Tensor = single_scan.get("valid_mask").data

                maps[study][f"P{p_id}"]["signals"]: torch.Tensor = signals
                maps[study][f"P{p_id}"]["xvals"]: torch.Tensor = xvals
                maps[study][f"P{p_id}"]["valid_mask"]: torch.Tensor = mask

                #if data_type == "simulation":
                if "D_image" in single_scan.keys():
                    maps[study][f"P{p_id}"]["D_gt"]: torch.Tensor = torch.Tensor(single_scan.get("D_image").data)
                    maps[study][f"P{p_id}"]["Dp_gt"]: torch.Tensor = torch.Tensor(single_scan.get("Dp_image").data)
                    maps[study][f"P{p_id}"]["f_gt"]: torch.Tensor = torch.Tensor(single_scan.get("f_image").data)
                    maps[study][f"P{p_id}"]["S0_gt"]: torch.Tensor = torch.Tensor(single_scan.get("S0_image").data)
                    # maps[study][f"P{p_id}"]["noiseless_signals"]: torch.Tensor = torch.Tensor(single_scan.get("noiseless_signals")).data

                LSQ_predictions: torchio.Subject = prediction(None, single_scan, params, None)

                maps[study][f"P{p_id}"]["D"]: torch.Tensor = LSQ_predictions.get("prediction_D").data.squeeze(1)
                maps[study][f"P{p_id}"]["Dp"]: torch.Tensor = LSQ_predictions.get("prediction_Dp").data.squeeze(1)
                maps[study][f"P{p_id}"]["f"]: torch.Tensor = LSQ_predictions.get("prediction_f").data.squeeze(1)
                maps[study][f"P{p_id}"]["S0"]: torch.Tensor = LSQ_predictions.get("prediction_S0").data.squeeze(1)

                maps[study][f"P{p_id}"]["signal_pred"]: torch.Tensor = LSQ_predictions.get("prediction_signal_pred").data

                if params["experiment"]["save_per_scan"]:
                    os.makedirs(params["experiment"]["target_folder"] + "parametermaps", exist_ok=True)
                    with open(params["experiment"]["target_folder"] + "parametermaps/" + params["experiment"][
                        "save_name"], "wb") as f:
                        pickle.dump(maps, f)

    return maps

