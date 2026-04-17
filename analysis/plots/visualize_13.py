import os
import glob
import pickle
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm


def ivim_parameters_to_signal(D, Dp, f, S0, bvalues, normalize_signal=True):
    """
    converts ivim parameters to predicted signal at specified bvalues
    Args:
        D: diffusion coefficient
        Dp: pseudo diffusion coefficient
        f: perfusion fraction
        S0: signal at b=0
        bvalues: b-values (measures of diffusion weighting)

    Returns:
        relative signal: relative (when S0 = 1) signal at specified b-values
        signal: signal at specified b-values

    """
    # Calculate signal based on estimated parameters
    relative_signal = f * np.exp(-bvalues * Dp) + (1 - f) * np.exp(-bvalues * D)
    if not normalize_signal:
        return relative_signal

    signal = S0 * relative_signal
    return signal


# Paths and configuration
DWI_path = "/path/to/niftis"
LSQ_base_13 = "path/to/estimated/parameter_maps/"
NCDE_path_13 = "path/to/2D_NCDE_finetuned_fold3.pckl"
mri_numbers = [1, 2, 3]
patient_ids = [24, 26, 33]


for pid in patient_ids:
    figLSQ, axesLSQ = plt.subplots(3, 3, figsize=(12, 12))
    figNCDE, axesNCDE = plt.subplots(3, 3, figsize=(12, 12))

    for mri_idx, mri_num in enumerate(mri_numbers):
        # load DWI file for spacing
        patient_dir = os.path.join(DWI_path, f"MRI{mri_num}", f"P{pid}")
        dwi_files = glob.glob(os.path.join(patient_dir, "DWI_*.nii.gz"))
        mask_files = glob.glob(os.path.join(patient_dir, "mask", "*.nii.gz"))

        if not dwi_files:
            print(f"No DWI found for MRI{mri_num}, P{pid}")
            continue

        dwi_file = dwi_files[0]
        dwi_img = nib.load(dwi_file)
        spacing = dwi_img.header.get_zooms()[:3]
        mask_file = mask_files[0]
        mask_img = nib.load(mask_file)
        mask_data = mask_img.get_fdata()

        # find max value in mask
        slice_sums = mask_data.sum(axis=(0, 1))
        max_idx = np.argmax(slice_sums)

        # find bounding box
        crop_boxes = []

        # Find the axial slice with the largest mask area
        mask_slice = mask_data[:, :, max_idx]

        # Find bounding box of mask
        mask_indices = np.argwhere(mask_slice > 0)
        if mask_indices.size == 0:
            continue
        y_min, x_min = mask_indices.min(axis=0)
        y_max, x_max = mask_indices.max(axis=0) + 1  # +1 for slicing
        y_min, x_min = mask_indices.min(axis=0)
        y_max, x_max = mask_indices.max(axis=0) + 1  # +1 for slicing
        crop_boxes.append((y_min, y_max, x_min, x_max))

        # transform mask to contour for overlay
        mask_contour = np.zeros_like(mask_data)
        mask_contour[:, :-1, max_idx] = np.abs(np.diff(mask_data[:, :, max_idx], axis=1))
        mask_contour[:-1, :, max_idx] += np.abs(np.diff(mask_data[:, :, max_idx], axis=0))
        mask_contour = (mask_contour > 0).astype(np.float32)

        # replace MRI2 with mri_num in LSQ_base
        patient_dir = LSQ_base_13.replace("MRI2", f"MRI{mri_num}").replace("24", f"{pid}")
        LSQ_D_files = glob.glob(os.path.join(patient_dir, "*prediction_D.nii.gz"))
        LSQ_Dp_files = glob.glob(os.path.join(patient_dir, "*prediction_Dp.nii.gz"))
        LSQ_f_files = glob.glob(os.path.join(patient_dir, "*prediction_f.nii.gz"))
        LSQ_S0_files = glob.glob(os.path.join(patient_dir, "*prediction_S0.nii.gz"))

        if not LSQ_D_files:
            print(f"No LSQ D found for MRI{mri_num}, P{pid}")
            continue

        LSQ_D = nib.load(LSQ_D_files[0]).get_fdata()
        LSQ_Dp = nib.load(LSQ_Dp_files[0]).get_fdata()
        LSQ_f = nib.load(LSQ_f_files[0]).get_fdata()
        LSQ_S0 = nib.load(LSQ_S0_files[0]).get_fdata()

        with open(NCDE_path_13, 'rb') as f:
            NCDE_maps = pickle.load(f)

        try:
            NCDE_D = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold1").get(f"P{str(pid)}").get('D').numpy()
            NCDE_Dp = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold1").get(f"P{str(pid)}").get('Dp').numpy()
            NCDE_f = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold1").get(f"P{str(pid)}").get('f').numpy()
            NCDE_S0 = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold1").get(f"P{str(pid)}").get('S0').numpy()
        except:
            try:
                NCDE_D = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold2").get(f"P{str(pid)}").get('D').numpy()
                NCDE_Dp = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold2").get(f"P{str(pid)}").get('Dp').numpy()
                NCDE_f = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold2").get(f"P{str(pid)}").get('f').numpy()
                NCDE_S0 = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold2").get(f"P{str(pid)}").get('S0').numpy()
            except:
                try:
                    NCDE_D = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold3").get(f"P{str(pid)}").get('D').numpy()
                    NCDE_Dp = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold3").get(f"P{str(pid)}").get('Dp').numpy()
                    NCDE_f = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold3").get(f"P{str(pid)}").get('f').numpy()
                    NCDE_S0 = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold3").get(f"P{str(pid)}").get('S0').numpy()
                except:
                    try:
                        NCDE_D = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold4").get(f"P{str(pid)}").get('D').numpy()
                        NCDE_Dp = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold4").get(f"P{str(pid)}").get('Dp').numpy()
                        NCDE_f = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold4").get(f"P{str(pid)}").get('f').numpy()
                        NCDE_S0 = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold4").get(f"P{str(pid)}").get('S0').numpy()
                    except:
                        print(f"Missing data in pickle for MRI{mri_num}, P{pid}")
                        continue

        # For both LSQ and NCDE b-value
        MRIs = ['MRI1', 'MRI2', 'MRI3']
        parameters = ['D', 'f', 'Dp']

        for j in range(len(parameters)):
            axLSQ = axesLSQ[mri_idx, j]
            axNCDE = axesNCDE[mri_idx, j]
            param = parameters[j]
            MRI = MRIs[mri_idx]
            if param == 'D':
                vmin = 0.0003
                vmax = 0.0035
                LSQ_arr = LSQ_D
                NCDE_arr = NCDE_D
            elif param == 'f':
                vmin = 0
                vmax = 0.75
                LSQ_arr = LSQ_f
                NCDE_arr = NCDE_f
            elif param == 'Dp':
                vmin = 0.005
                vmax = 0.1
                LSQ_arr = LSQ_Dp
                NCDE_arr = NCDE_Dp

            NCDE_arr[np.isnan(LSQ_arr)] = np.nan
            NCDE_arr_slice = NCDE_arr[:, :, max_idx]
            LSQ_arr_slice = LSQ_arr[:, :, max_idx]

            # Crop to mask bounding box
            NCDE_arr_cropped = NCDE_arr_slice[y_min:y_max, x_min:x_max]
            LSQ_arr_cropped = LSQ_arr_slice[y_min:y_max, x_min:x_max]
            mask_cropped = mask_slice[y_min:y_max, x_min:x_max]
            masked_arr_NCDE = np.where(mask_cropped > 0, NCDE_arr_cropped, np.nan)
            masked_arr_LSQ = np.where(mask_cropped > 0, LSQ_arr_cropped, np.nan)

            imLSQ = axLSQ.imshow(np.flip(np.transpose(masked_arr_LSQ), axis=0), cmap='plasma', vmin=vmin,
                                 vmax=vmax, aspect=spacing[0] / spacing[1])
            imNCDE = axNCDE.imshow(np.flip(np.transpose(masked_arr_NCDE), axis=0), cmap='plasma', vmin=vmin,
                                   vmax=vmax, aspect=spacing[0] / spacing[1])
            axLSQ.set_title(f'LSQ {MRI} - {param} ')
            axNCDE.set_title(f'NCDE {MRI} - {param} ')
            axLSQ.axis('off')
            axNCDE.axis('off')
            plt.colorbar(imLSQ, ax=axLSQ, fraction=0.046, pad=0.04)
            plt.colorbar(imNCDE, ax=axNCDE, fraction=0.046, pad=0.04)
        figLSQ.tight_layout()
        figLSQ.suptitle(f'LSQ: Patient {pid}: masked parametermaps (cropped, aligned colorbars)', y=1.02)
        figNCDE.tight_layout()
        figNCDE.suptitle(f'NCDE: Patient {pid}: masked parametermaps (cropped, aligned colorbars)', y=1.02)

    figLSQ.savefig(f'path/to/LSQ_P{pid}_zoom.png', dpi=300)
    figNCDE.savefig(f'path/to/2DNCDE_P{pid}_zoom.png', dpi=300)


for pid in patient_ids:
    figLSQ_zoom, axesLSQ_zoom = plt.subplots(3, 3, figsize=(12, 12))
    figNCDE_zoom, axesNCDE_zoom = plt.subplots(3, 3, figsize=(12, 12))
    figDIFF_zoom, axesDIFF_zoom = plt.subplots(3, 3, figsize=(12, 12))

    for mri_idx, mri_num in enumerate(mri_numbers):
        # load DWI file for spacing
        patient_dir = os.path.join(DWI_path, f"MRI{mri_num}", f"P{pid}")
        dwi_files = glob.glob(os.path.join(patient_dir, "DWI_*.nii.gz"))
        mask_files = glob.glob(os.path.join(patient_dir, "mask", "*.nii.gz"))

        if not dwi_files:
            print(f"No DWI found for MRI{mri_num}, P{pid}")
            continue

        dwi_file = dwi_files[0]
        dwi_img = nib.load(dwi_file)
        spacing = dwi_img.header.get_zooms()[:3]
        mask_file = mask_files[0]
        mask_img = nib.load(mask_file)
        mask_data = mask_img.get_fdata()

        # find max value in mask
        slice_sums = mask_data.sum(axis=(0, 1))
        max_idx = np.argmax(slice_sums)

        # find bounding box
        crop_boxes = []

        # Find the axial slice with the largest mask area
        mask_slice = mask_data[:, :, max_idx]

        # Find bounding box of mask
        mask_indices = np.argwhere(mask_slice > 0)
        if mask_indices.size == 0:
            continue
        y_min, x_min = mask_indices.min(axis=0)
        y_max, x_max = mask_indices.max(axis=0) + 1  # +1 for slicing
        y_min, x_min = mask_indices.min(axis=0)
        y_max, x_max = mask_indices.max(axis=0) + 1  # +1 for slicing
        crop_boxes.append((y_min, y_max, x_min, x_max))

        # transform mask to contour for overlay
        mask_contour = np.zeros_like(mask_data)
        mask_contour[:, :-1, max_idx] = np.abs(np.diff(mask_data[:, :, max_idx], axis=1))
        mask_contour[:-1, :, max_idx] += np.abs(np.diff(mask_data[:, :, max_idx], axis=0))
        mask_contour = (mask_contour > 0).astype(np.float32)

        # replace MRI2 with mri_num in LSQ_base
        patient_dir = LSQ_base_13.replace("MRI2", f"MRI{mri_num}").replace("24", f"{pid}")
        LSQ_D_files = glob.glob(os.path.join(patient_dir, "*prediction_D.nii.gz"))
        LSQ_Dp_files = glob.glob(os.path.join(patient_dir, "*prediction_Dp.nii.gz"))
        LSQ_f_files = glob.glob(os.path.join(patient_dir, "*prediction_f.nii.gz"))

        if not LSQ_D_files:
            print(f"No LSQ D found for MRI{mri_num}, P{pid}")
            continue

        LSQ_D = nib.load(LSQ_D_files[0]).get_fdata()
        LSQ_Dp = nib.load(LSQ_Dp_files[0]).get_fdata()
        LSQ_f = nib.load(LSQ_f_files[0]).get_fdata()
        LSQ_S0_files = glob.glob(os.path.join(patient_dir, "*prediction_S0.nii.gz"))

        if not LSQ_D_files:
            print(f"No LSQ D found for MRI{mri_num}, P{pid}")
            continue

        LSQ_D = nib.load(LSQ_D_files[0]).get_fdata()
        LSQ_Dp = nib.load(LSQ_Dp_files[0]).get_fdata()
        LSQ_f = nib.load(LSQ_f_files[0]).get_fdata()
        LSQ_S0 = nib.load(LSQ_S0_files[0]).get_fdata()

        with open(NCDE_path_13, 'rb') as f:
            NCDE_maps = pickle.load(f)

        try:
            NCDE_D = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold1").get(f"P{str(pid)}").get('D').numpy()
            NCDE_Dp = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold1").get(f"P{str(pid)}").get('Dp').numpy()
            NCDE_f = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold1").get(f"P{str(pid)}").get('f').numpy()
            NCDE_S0 = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold1").get(f"P{str(pid)}").get('S0').numpy()
        except:
            try:
                NCDE_D = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold2").get(f"P{str(pid)}").get('D').numpy()
                NCDE_Dp = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold2").get(f"P{str(pid)}").get('Dp').numpy()
                NCDE_f = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold2").get(f"P{str(pid)}").get('f').numpy()
                NCDE_S0 = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold2").get(f"P{str(pid)}").get('S0').numpy()
            except:
                try:
                    NCDE_D = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold3").get(f"P{str(pid)}").get('D').numpy()
                    NCDE_Dp = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold3").get(f"P{str(pid)}").get('Dp').numpy()
                    NCDE_f = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold3").get(f"P{str(pid)}").get('f').numpy()
                    NCDE_S0 = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold3").get(f"P{str(pid)}").get('S0').numpy()
                except:
                    try:
                        NCDE_D = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold4").get(f"P{str(pid)}").get('D').numpy()
                        NCDE_Dp = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold4").get(f"P{str(pid)}").get('Dp').numpy()
                        NCDE_f = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold4").get(f"P{str(pid)}").get('f').numpy()
                        NCDE_S0 = NCDE_maps.get(f"PRIDE_MRI{mri_num}_fold4").get(f"P{str(pid)}").get('S0').numpy()
                    except:
                        print(f"Missing data in pickle for MRI{mri_num}, P{pid}")
                        continue

        # predict signal based on parameters
        # expand NCDE to allow broadcasting with bval array
        NCDE_D_extended = np.tile(np.expand_dims(NCDE_D, axis=3), (1, 1, 1, 13))
        NCDE_f_extended = np.tile(np.expand_dims(NCDE_f, axis=3), (1, 1, 1, 13))
        NCDE_Dp_extended = np.tile(np.expand_dims(NCDE_Dp, axis=3), (1, 1, 1, 13))
        NCDE_S0_extended = np.tile(np.expand_dims(NCDE_S0, axis=3), (1, 1, 1, 13))
        NCDE_pred_signal = ivim_parameters_to_signal(NCDE_D_extended, NCDE_Dp_extended, NCDE_f_extended,
                                                     NCDE_S0_extended, bvalues=np.array(
                [0, 10, 20, 30, 40, 50, 70, 100, 200, 350, 500, 650, 800]), normalize_signal=False)

        LSQ_D_extended = np.tile(np.expand_dims(LSQ_D, axis=3), (1, 1, 1, 13))
        LSQ_f_extended = np.tile(np.expand_dims(LSQ_f, axis=3), (1, 1, 1, 13))
        LSQ_Dp_extended = np.tile(np.expand_dims(LSQ_Dp, axis=3), (1, 1, 1, 13))
        LSQ_S0_extended = np.tile(np.expand_dims(LSQ_S0, axis=3), (1, 1, 1, 13))
        LSQ_pred_signal = ivim_parameters_to_signal(LSQ_D_extended, LSQ_Dp_extended, LSQ_f_extended,
                                                    LSQ_S0_extended, bvalues=np.array(
                [0, 10, 20, 30, 40, 50, 70, 100, 200, 350, 500, 650, 800]), normalize_signal=False)

        # calculate PI loss
        dwi_arr = dwi_img.get_fdata()
        dwi_arr_norm = dwi_arr / np.tile(np.expand_dims(dwi_arr[:, :, :, 0], axis=3), (1, 1, 1, dwi_arr.shape[3]))
        NCDE_PI_loss = np.mean((NCDE_pred_signal - dwi_arr_norm) ** 2, axis=3)
        LSQ_PI_loss = np.mean((LSQ_pred_signal - dwi_arr_norm) ** 2, axis=3)

        diff_PI_loss = LSQ_PI_loss - NCDE_PI_loss

        # For both LSQ and NCDE b-value
        MRIs = ['MRI1', 'MRI2', 'MRI3']

        for j in range(1):
            axLSQ_zoom = axesLSQ_zoom[mri_idx, j]
            axNCDE_zoom = axesNCDE_zoom[mri_idx, j]
            axDIFF_zoom = axesDIFF_zoom[mri_idx, j]
            MRI = MRIs[mri_idx]

            NCDE_PI_loss_slice = NCDE_PI_loss[:, :, max_idx]
            LSQ_PI_loss_slice = LSQ_PI_loss[:, :, max_idx]
            diff_PI_loss_slice = diff_PI_loss[:, :, max_idx]

            # Crop to mask bounding box
            NCDE_arr_cropped = NCDE_PI_loss_slice[y_min:y_max, x_min:x_max]
            LSQ_arr_cropped = LSQ_PI_loss_slice[y_min:y_max, x_min:x_max]
            diff_arr_cropped = diff_PI_loss_slice[y_min:y_max, x_min:x_max]
            mask_cropped = mask_slice[y_min:y_max, x_min:x_max]
            masked_arr_NCDE = np.where(mask_cropped > 0, NCDE_arr_cropped, np.nan)
            masked_arr_LSQ = np.where(mask_cropped > 0, LSQ_arr_cropped, np.nan)
            masked_arr_DIFF = np.where(mask_cropped > 0, diff_arr_cropped, np.nan)

            imLSQ_zoom = axLSQ_zoom.imshow(np.flip(np.transpose(masked_arr_LSQ), axis=0), cmap='plasma', vmin=0,
                                           vmax=0.2, aspect=spacing[0] / spacing[1])
            imNCDE_zoom = axNCDE_zoom.imshow(np.flip(np.transpose(masked_arr_NCDE), axis=0), cmap='plasma', vmin=0,
                                             vmax=0.2, aspect=spacing[0] / spacing[1])
            axLSQ_zoom.set_title(f'LSQ {MRI} - PI loss ')
            axNCDE_zoom.set_title(f'NCDE {MRI} - PI loss ')
            axLSQ_zoom.axis('off')
            axNCDE_zoom.axis('off')
            plt.colorbar(imLSQ_zoom, ax=axLSQ_zoom, fraction=0.046, pad=0.04)
            plt.colorbar(imNCDE_zoom, ax=axNCDE_zoom, fraction=0.046, pad=0.04)

            imDIFF_zoom = axDIFF_zoom.imshow(np.flip(np.transpose(masked_arr_DIFF), axis=0), cmap=cm.coolwarm,
                                             vmin=-0.2,
                                             vmax=0.2, aspect=spacing[0] / spacing[1])
            axDIFF_zoom.set_title(f'LSQ - NCDE PI loss ')
            axDIFF_zoom.axis('off')
            plt.colorbar(imDIFF_zoom, ax=axDIFF_zoom, fraction=0.046, pad=0.04)

        figLSQ_zoom.tight_layout()
        figLSQ_zoom.suptitle(f'LSQ: Patient {pid}: masked PI loss (cropped, aligned colorbars)', y=1.02)
        figNCDE_zoom.tight_layout()
        figNCDE_zoom.suptitle(f'NCDE: Patient {pid}: masked PI loss (cropped, aligned colorbars)', y=1.02)
        figDIFF_zoom.tight_layout()
        figDIFF_zoom.suptitle(f'Difference LSQ - NCDE: Patient {pid}: PI loss (cropped, aligned colorbars)', y=1.02)

    figLSQ_zoom.savefig(f'path/to/LSQ_P{pid}_zoom_PI.png', dpi=300)
    figNCDE_zoom.savefig(f'path/to/2DNCDE_P{pid}_zoom_PI.png',
                         dpi=300)

    figDIFF_zoom.savefig(f'path/to/DIFF_P{pid}_zoom_PI.png',
                         dpi=300)

print('finished')
