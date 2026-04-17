import torch
import tqdm

from visualization.img_to_patch import img_to_patches
from visualization.pad_img import pad_img

from qmri.forward_model.ivim import ivim_coefficients_to_parameters, ivim_parameters_to_signal
from utils.data_modification.irregular_data import prepare_multi_channel_observations, fill_forward


def generate_maps_patch(model, data, vis_params, training_params, device):
    maps = dict()

    model.eval()

    for key in data["in_vivo"]["train"]:
        maps[key] = dict()

        for scan_set in vis_params["data"]["in_vivo"]["train"]:
            if scan_set["name"] == key:
                break

        patient_ids = scan_set["patient_ids"]
        maps[key]["path"] = scan_set["path"]

        for single_scan, p_id in zip(data["in_vivo"]["train"][key], patient_ids):

            maps[key][f"P{p_id}"] = dict()

            xvals = single_scan.get("xvals").data
            signals = single_scan.get("signals").data
            valid_mask = single_scan.get("valid_mask").data

            maps[key][f"P{p_id}"]["signals"] = signals
            maps[key][f"P{p_id}"]["xvals"] = xvals
            maps[key][f"P{p_id}"]["valid_mask"] = valid_mask
            observations = []

            # tmp_path = "runs/train/2024_02_10_132530_ViTPrecursor/tmp.pckl"
            #
            # if os.path.exists(tmp_path):
            #     if training_params["training"]["multi_channel"]:
            #         with open(tmp_path, "rb") as f:
            #             signals = pickle.load(f)
            #         # signals = torch.reshape(torch.stack(fill_forward(observations)),
            #         #                         (*signals.shape[1:], xvals.shape[0], 3))
            #         # signals = torch.moveaxis(signals, (-1, -2), (1, 0))
            # else:
            if training_params["training"]["multi_channel"]:
                for i in tqdm.tqdm(range(signals.shape[1])):
                    for j in range(signals.shape[2]):
                        for k in range(signals.shape[3]):
                            observation = prepare_multi_channel_observations([[xvals.squeeze()], [signals[:, i, j, k]]])
                            observations.append(observation)

                signals = torch.reshape(torch.stack(fill_forward(observations)),
                                        (*signals.shape[1:], xvals.shape[0], 3))
                signals = torch.moveaxis(signals, (-1, -2), (1, 0))

                # with open(tmp_path, "wb") as f:
                #     pickle.dump(signals, f)

            if "unet" in training_params["model"]["family"].lower():
                unet_type = training_params["model"]["type"].lower()
            elif training_params["model"]["family"].lower() == "spatialncde":
                if training_params["model"]["precursor"] is not None:
                    unet_type = training_params["model"]["precursor"]["type"].lower()
                else:
                    unet_type = training_params["model"]["readout"]["type"].lower()
            elif "vit" in training_params["model"]["family"].lower():
                unet_type = None
                min_patch_size = training_params["training"]["patch_size"]
            else:
                unet_type = None
                min_patch_size = vis_params["patch_size"]

            if unet_type is not None:
                if "tiny" in unet_type:
                    min_patch_size = 4
                elif "small" in unet_type:
                    min_patch_size = 8
                else:
                    min_patch_size = 16

            if not training_params["training"]["multi_channel"]:
                if "fixed" in training_params["model"]["family"]:
                    signals = signals.unsqueeze(1)
                else:
                    signals = signals.unsqueeze(0)
            else:
                print(f"{signals.shape=}")
                signals = torch.movedim(signals, 1, 0)
                print(f"{signals.shape=}")

            if vis_params["visualization"]["patch_size"]:
                patch_list = img_to_patches(
                    signals,
                    patch_size=vis_params["visualization"]["patch_size"],
                    excl_dim=vis_params["visualization"]["excl_dim"],
                    padding=vis_params["visualization"]["padding"]
                )
            else:
                patch_list = pad_img(
                    signals,
                    min_patch_size=min_patch_size,
                    excl_dim=vis_params["visualization"]["excl_dim"]
                )

            D_map = torch.zeros(signals.shape[2:])
            Dp_map = torch.zeros(signals.shape[2:])
            f_map = torch.zeros(signals.shape[2:])
            S0_map = torch.zeros(signals.shape[2:])

            batched_list = []
            batched_coords = []
            batched_paddings = []

            batch_size = vis_params["visualization"]["batch_size"]

            for i in range(0, len(patch_list), batch_size):
                batch_patch, batch_coord, batch_padding = [], [], []
                try:
                    pre_batch_list = patch_list[i:i + batch_size]
                except IndexError:
                    pre_batch_list = patch_list[i:]
                for batch_items in pre_batch_list:
                    # patch, coords, padding = batch_items
                    if vis_params["visualization"]["padding"] or vis_params["visualization"]["patch_size"]:
                        patch, coords, padding = batch_items
                    else:
                        patch, coords = batch_items
                        padding = ((0, 0), (0, 0), (0, 0))
                # for patch, coords, padding in pre_batch_list:
                    if vis_params["visualization"]["excl_dim"] is not None:
                        # TODO: Maybe move axis dimensions don't match anymore were (-1, 1), (0, 1)
                        batch_patch.append(torch.moveaxis(patch, -1, 0).to(device))
                    else:
                        if vis_params["visualization"]["patch_size"]:
                            # #print(f"{torch.moveaxis(patch, 1, 0).unsqueeze(0).to(device).shape=}")
                            batch_patch.append(torch.moveaxis(patch, 1, 0).unsqueeze(0).to(device))
                            #batch_patch.append(patch.unsqueeze(0).to(device))
                        else:
                            batch_patch.append(torch.moveaxis(patch, 1, 0).to(device))
                    batch_coord.append(coords)
                    batch_padding.append(padding)

                batched_list.append(torch.concatenate(batch_patch, dim=0))
                batched_coords.append(batch_coord)
                batched_paddings.append(batch_padding)

            for batch, batch_coords, batch_padding in tqdm.tqdm(zip(batched_list, batched_coords, batched_paddings), total=len(batched_list)):

                if vis_params["visualization"]["excl_dim"] is None:
                    if vis_params["visualization"]["patch_size"] == 0:
                        batch = batch.moveaxis(2, 1)

                if unet_type is not None:
                    if "fixed" in unet_type:
                        batch = batch.squeeze(1)

                print(f"{batch.shape=}")

                model_coeffs = model(batch)

                D_batch, Dp_batch, f_batch, S0_batch = ivim_coefficients_to_parameters(
                    model_coeffs,
                    training_params["qmri_fit"]["parameter_ranges"],
                    training_params["qmri_fit"]["simulation_method"]
                )

                for i in range(batch.shape[0]):
                    if vis_params["visualization"]["excl_dim"] is not None:
                        D = D_batch[i, ..., None].detach().cpu()
                        Dp = Dp_batch[i, ..., None].detach().cpu()
                        f = f_batch[i, ..., None].detach().cpu()
                        S0 = S0_batch[i, ..., None].detach().cpu()
                    else:
                        D = D_batch[i, ...].detach().cpu()
                        Dp = Dp_batch[i, ...].detach().cpu()
                        f = f_batch[i, ...].detach().cpu()
                        S0 = S0_batch[i, ...].detach().cpu()

                    (xmin, xmax), (ymin, ymax), (zmin, zmax) = batch_coords[i]

                    (x_left, x_right), (y_left, y_right), (z_left, z_right) = batch_padding[i]

                    if vis_params["visualization"]["padding"]:
                        if x_right > 0:
                            x_right *= -1
                        else:
                            x_right = None
                        if y_right > 0:
                            y_right *= -1
                        else:
                            y_right = None
                        if z_right > 0:
                            z_right *= -1
                        else:
                            z_right = None

                        print(x_left, x_right, y_left, y_right, z_left, z_right)
                        print(xmin, xmax, ymin, ymax, zmin, zmax)

                        D_map[xmin:xmax, ymin:ymax, zmin:zmax] = D#[:, x_left:x_right, y_left:y_right, z_left:z_right].squeeze()
                        Dp_map[xmin:xmax, ymin:ymax, zmin:zmax] = Dp#[:, x_left:x_right, y_left:y_right, z_left:z_right].squeeze()
                        f_map[xmin:xmax, ymin:ymax, zmin:zmax] = f#[:, x_left:x_right, y_left:y_right, z_left:z_right].squeeze()
                        S0_map[xmin:xmax, ymin:ymax, zmin:zmax] = S0#[:, x_left:x_right, y_left:y_right, z_left:z_right].squeeze()

                    else:
                        # TODO: Make this work properly for fixed channel unets
                        D_map[xmin:xmax, ymin:ymax, zmin:zmax] = D#[:, xmin:xmax, ymin:ymax, zmin:zmax]
                        Dp_map[xmin:xmax, ymin:ymax, zmin:zmax] = Dp#[:, xmin:xmax, ymin:ymax, zmin:zmax]
                        f_map[xmin:xmax, ymin:ymax, zmin:zmax] = f#[:, xmin:xmax, ymin:ymax, zmin:zmax]
                        S0_map[xmin:xmax, ymin:ymax, zmin:zmax] = S0#[:, xmin:xmax, ymin:ymax, zmin:zmax]

                del D_batch, Dp_batch, f_batch, S0_batch, model_coeffs

            maps[key][f"P{p_id}"]["D"] = D_map
            maps[key][f"P{p_id}"]["Dp"] = Dp_map
            maps[key][f"P{p_id}"]["f"] = f_map
            maps[key][f"P{p_id}"]["S0"] = S0_map

            signal_preds = ivim_parameters_to_signal(
                D_map, Dp_map, f_map, S0_map,
                xvals * (1 / training_params["training"]["bval_norm"])
            )

            maps[key][f"P{p_id}"]["signal_pred"] = signal_preds

    return maps
