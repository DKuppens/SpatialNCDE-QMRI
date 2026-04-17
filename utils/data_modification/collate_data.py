import random
import torch
import torchcde
import numpy as np
from utils.data_modification.irregular_data import prepare_multi_channel_observations, fill_forward, batch_elements, \
    patch_elements, prepare_multi_channel_patch


class DataCollater:
    def __init__(self, qmri_model):
        self.qmri_model = qmri_model

    def collate_data(batch: list):
        signals, xvals = [], []
        for el in batch:
            signals.append(torch.Tensor(el['signals']))
            xvals.append(torch.Tensor(el['xvals']))

        observations = []
        for xval, signal in zip(xvals, signals):
            observation = prepare_multi_channel_observations([[xval], [signal]])
            observations.append(observation)
        filled_x = fill_forward(observations)
        new_batch = batch_elements(filled_x)
        coeffs = torchcde.hermite_cubic_coefficients_with_backward_differences(new_batch).float()
        return new_batch, coeffs


    def random_collate_data(self, batch: list):
        signals, xvals, parameter_coeffs = [], [], []
        for el in batch:
            image_shape = el.get('signals').shape
            datapoint_selected = False
            while not datapoint_selected:
                x, y, z = random.randint(0, image_shape[1]-1), random.randint(0, image_shape[2]-1), \
                    random.randint(0, image_shape[3]-1)
                try:
                    if el.get('valid_mask').numpy()[0, x, y, z] == 1:
                        datapoint_selected = True
                except AttributeError:
                    datapoint_selected = True
            signals.append(torch.Tensor(el.get('signals').numpy()[:, x:x+1, y:y+1, z:z+1].squeeze()))
            xvals.append(torch.Tensor(el.get('xvals').numpy()[:, 0, 0, 0].squeeze()))

            if self.qmri_model == 'IVIM':
                if "D_coeff_image" in el.keys():
                    parameter_coeffs.append(torch.stack(
                        [torch.Tensor(el.get('D_coeff_image').numpy()[:, x:x+1, y:y+1, z:z+1].squeeze()),
                        torch.Tensor(el.get('Dp_coeff_image').numpy()[:, x:x+1, y:y+1, z:z+1].squeeze()),
                        torch.Tensor(el.get('f_coeff_image').numpy()[:, x:x+1, y:y+1, z:z+1].squeeze()),
                        torch.Tensor(el.get('S0_coeff_image').numpy()[:, x:x+1, y:y+1, z:z+1].squeeze())]))
                else:
                    parameter_coeffs.append(torch.tensor([float('nan'), float('nan'), float('nan'), float('nan')]))

        observations = []
        for xval, signal in zip(xvals, signals):
            observation = prepare_multi_channel_observations([[xval], [signal]])
            observations.append(observation)
        filled_x = fill_forward(observations)
        new_batch = batch_elements(filled_x)
        coeffs = torchcde.hermite_cubic_coefficients_with_backward_differences(new_batch).float()
        parameter_coeffs = torch.stack(parameter_coeffs, dim=0)
        return new_batch, coeffs, parameter_coeffs


    def collate_data_patches(self, batch: list):
        signals, signals_flattened, xvals = [], []
        for el in batch:
            signals.append(torch.Tensor(el['signals']))
            xvals.append(torch.Tensor(el['xvals']))

        observations = []
        for xval, signal in zip(xvals, signals):
            observation = prepare_multi_channel_observations([[xval], [signal]])
            observations.append(observation)
        filled_x = fill_forward(observations)
        new_batch = batch_elements(filled_x)
        return new_batch

    def random_collate_data_patches_2d(self, batch: list, patch_size=16, excl_dim=0,
                                       parameter_maps=False, bval_masking=False, teacher_forcing=False):
        """
        Samples random (2D) image patches from the batch.
        Args:
            batch: list -> data to batch
            patch_size: int -> side length of the patches
            excl_dim: int -> which axis to ignore when creating the patches.
                             If None, will return 3D patch
        Returns:
            new_batch: torch.Tensor -> batch of 2D image patches,
                                       with shape [B, T, (time, observation, mask), patch_size, patch_size],

        """
        signals, signals_flattened, noiseless_signals, xvals = [], [], [], []
        D_maps, Dp_maps, f_maps, S0_maps = [], [], [], []
        masks = []

        max_xvals = 0

        param_maps_batch = []
        for el in batch:
            image_shape = el.get("signals").shape

            # Simulation data
            if "D_coeff_image" in el.keys():
                # Check if simulation is two dimensional
                if el.get("signals").shape[-1] == 1:
                    noiseless_signals_tensor = el.get("noiseless_signals").data[:, :patch_size, :patch_size, :]
                    signals_tensor = el.get("signals").data[:, :patch_size, :patch_size, :]
                    xvals_tensor = el.get("xvals").data
                    signals.append(signals_tensor)
                    noiseless_signals.append(noiseless_signals_tensor)
                    xvals.append(xvals_tensor[:, 0, 0, 0])

                    if xvals_tensor.shape[0] > max_xvals:
                        max_xvals = xvals_tensor.shape[0]

                    # For superivsed learning, add the parameter maps themselves to the batch
                    if parameter_maps:
                        D_batch = el.get("D_image").data[:, :patch_size, :patch_size, 0]
                        Dp_batch = el.get("Dp_image").data[:, :patch_size, :patch_size, 0]
                        f_batch = el.get("f_image").data[:, :patch_size, :patch_size, 0]
                        S0_batch = el.get("S0_image").data[:, :patch_size, :patch_size, 0]
                        param_maps_batch.append(torch.cat([D_batch, Dp_batch, f_batch, S0_batch], dim=0)[None, ...])
                # For 3D data
                else:
                    signals_tensor = el.get("signals").data[:, :patch_size, :patch_size, :patch_size]
                    xvals_tensor = el.get("xvals").data

                    signals.append(signals_tensor)
                    xvals.append(xvals_tensor[:, 0, 0, 0])

                    if xvals_tensor.shape[0] > max_xvals:
                        max_xvals = xvals_tensor.shape[0]

                    if parameter_maps:
                        D_batch = el.get("D_image").data[:, :patch_size, :patch_size, :patch_size]
                        Dp_batch = el.get("Dp_image").data[:, :patch_size, :patch_size, :patch_size]
                        f_batch = el.get("f_image").data[:, :patch_size, :patch_size, :patch_size]
                        S0_batch = el.get("S0_image").data[:, :patch_size, :patch_size, :patch_size]
                        param_maps_batch.append(torch.cat([D_batch, Dp_batch, f_batch, S0_batch], dim=0)[None, ...])
                masks.append(torch.ones_like(signals[-1][0, ...].unsqueeze(0)))
            # In vivo data
            else:
                # Determine whether patch size fits in image dimensions
                if np.any(patch_size > np.array(image_shape[1:])):
                    if excl_dim is None:
                        raise Exception("Patch size exceeds image dimensions")
                    if patch_size > image_shape[1] and excl_dim + 1 != 1:
                        raise Exception(f"Patch size is larger than image along dimension {0}")
                    if patch_size > image_shape[2] and excl_dim + 1 != 2:
                        raise Exception(f"Patch size is larger than image along dimension {1}")
                    if patch_size > image_shape[3] and excl_dim + 1 != 3:
                        raise Exception(f"Patch size is larger than image along dimension {2}")
                # If an image mask is available, sample a point from the mask
                try:
                    mask = el.get("valid_mask").numpy()
                    # Limit mask such that the patch will not exceed image boundaries
                    if excl_dim == 0:
                        mask_idxs = np.nonzero(mask[:, :, :-patch_size, :-patch_size])
                    elif excl_dim == 1:
                        mask_idxs = np.nonzero(mask[:, :-patch_size, :, :-patch_size])
                    elif excl_dim == 2:
                        mask_idxs = np.nonzero(mask[:, :-patch_size, :-patch_size, :])
                    else:
                        mask_idxs = np.nonzero(mask[:, :-patch_size, :-patch_size, :-patch_size])
                    # Sample point from mask
                    mask_idx = np.random.randint(len(mask_idxs[0]))
                    x, y, z = mask_idxs[1][mask_idx], mask_idxs[2][mask_idx], mask_idxs[3][mask_idx]
                # If the mask is not provided simply sample a random point
                except AttributeError:
                    x = random.randint(0, image_shape[1] - 1 - patch_size)
                    y = random.randint(0, image_shape[2] - 1 - patch_size)
                    z = random.randint(0, image_shape[3] - 1 - patch_size)
                # Get ending coordinates of image patch
                x_max, y_max, z_max = x + patch_size, y + patch_size, z + patch_size
                # For a 2d patch, the slice dimensions needs to be of sieze 1
                if excl_dim == 0:
                    x_max = x + 1
                elif excl_dim == 1:
                    y_max = y + 1
                elif excl_dim == 2:
                    z_max = z + 1
                elif excl_dim is None:
                    pass
                else:
                    raise Exception('Excluded axis out of bounds')
                # Not using .squeeze() on signals_tensor, allows for use of the same loop
                # for 2d and 3d patches, and it makes no difference in the resulting tensor shape
                signals_tensor = el.get("signals").data[:, x:x_max, y:y_max, z:z_max]
                xvals_tensor = el.get("xvals").data.squeeze()

                signals.append(signals_tensor)
                xvals.append(xvals_tensor)

                if xvals_tensor.shape[0] > max_xvals:
                    max_xvals = xvals_tensor.shape[0]

                if parameter_maps:
                    D_map = el.get("D_map").data[:, x:x_max, y:y_max, z:z_max]
                    Dp_map = el.get("Dp_map").data[:, x:x_max, y:y_max, z:z_max]
                    f_map = el.get("f_map").data[:, x:x_max, y:y_max, z:z_max]
                    S0_map = el.get("S0_map").data[:, x:x_max, y:y_max, z:z_max]

                    D_maps.append(D_map)
                    Dp_maps.append(Dp_map)
                    f_maps.append(f_map)
                    S0_maps.append(S0_map)

                try:
                    mask = el.get("valid_mask").data[:, x:x_max, y:y_max, z:z_max]
                except IndexError:
                    mask = torch.ones_like(signals_tensor)
                masks.append(mask)

        # Add the additional dimensions used for the NCDE to the input
        new_batch, batch_bval_masks = prepare_multi_channel_patch(
            xvals,
            signals,
            max_xvals
        )

        if excl_dim is not None:
            new_batch = new_batch.squeeze()
            batch_bval_masks = batch_bval_masks.squeeze()
            mask = torch.cat(masks, dim=-1)
            mask = torch.movedim(mask, -1, 0)
        else:
            mask = torch.cat(masks).unsqueeze(dim=1)

        # Should only happen in simulation data
        if mask.shape != batch_bval_masks.shape:
            mask = mask[:, :batch_bval_masks.shape[1], ...]

        if parameter_maps:
            stacked_parametermaps = torch.cat(param_maps_batch, dim=0)
            new_batch = (new_batch, stacked_parametermaps, mask)
        elif teacher_forcing:
            # stacked_noiseless_signals = torch.cat(noiseless_signals, dim=0)
            noiseless_signals, _ = prepare_multi_channel_patch(
                xvals, noiseless_signals, max_xvals
            )
            new_batch = (new_batch, noiseless_signals.squeeze()[:, :, 1, ...], mask)
        else:
            new_batch = new_batch, mask

        new_batch = *new_batch, batch_bval_masks

        return new_batch

    def random_collate_data_patches(self, batch: list):
        signals, signals_flattened, xvals = [], [], []
        patch_size = 5
        for el in batch:
            image_shape = el.get('signals').shape
            patch_selected = False
            while not patch_selected:
                x, y, z = random.randint(0, image_shape[1]-1-patch_size), random.randint(0, image_shape[2]-1-patch_size), \
                    random.randint(0, image_shape[3]-1-patch_size)
                try:
                    if el.get('valid_mask').numpy()[0, x, y, z] == 1:
                        patch_selected = True
                except AttributeError:
                    patch_selected = True
            signals_tensor = torch.Tensor(el.get('signals').numpy()[:, x:x+patch_size, y:y+patch_size,
                                        z:z+patch_size].squeeze())
            xvals_tensor = torch.Tensor(el.get('xvals').numpy()[:, 0, 0, 0].squeeze())
            signals.append(signals_tensor)
            xvals.append(xvals_tensor)
        observations = []
        for xval, signal in zip(xvals, signals):
            for i in range(signal.shape[1]):
                for j in range(signal.shape[2]):
                    for k in range(signal.shape[3]):
                        observation = prepare_multi_channel_observations([[xval], [signal[:, i, j, k]]])
                        observations.append(observation)
        filled_x = fill_forward(observations)
        new_batch = patch_elements(filled_x, filled_x[0].size(0), patch_size)
        return new_batch

    def collate_data_simulated_patches(self, batch: list, patch_size, parameter_maps=False, excl_dim=2):

        signals, signals_flattened, xvals = [], [], []

        D_maps, Dp_maps, f_maps, S0_maps = [], [], []

        for el in batch:
            signals_tensor = el.get("signals").data
            xvals_tensor = el.get("xvals").data

            signals.append(signals_tensor)
            xvals.append(xvals_tensor)

            if parameter_maps:
                D_maps.append(el.get("D_map").data)
                Dp_maps.append(el.get("Dp_map").data)
                f_maps.append(el.get("f_map").data)
                S0_maps.append(el.get("S0_map").data)

            observations = []

            for xval, signal in zip(xvals, signals):
                for i in range(signals.shape[1]):
                    for j in range(signals.shape[2]):
                        for k in range(signals.shape[3]):
                            observation = prepare_multi_channel_observations([[xval], signal[:, i, j, k]])
                            observations.append(observation)

            filled_x = fill_forward(observations)
            new_batch = patch_elements(
                filled_x, filled_x[0].size(0),
                batch_size=len(batch),
                patch_size=patch_size,
                excl_dim=excl_dim
            )

            if excl_dim is not None:
                new_batch = new_batch.squeeze(excl_dim + 3)

            if parameter_maps:
                D_maps = torch.cat(D_maps, dim=0)
                Dp_maps = torch.cat(Dp_maps, dim=0)
                f_maps = torch.cat(f_maps, dim=0)
                S0_maps = torch.cat(S0_maps, dim=0)

                stacked_parametermaps = torch.cat([D_maps, Dp_maps, f_maps, S0_maps], dim=0)

                return new_batch, stacked_parametermaps

            return new_batch
