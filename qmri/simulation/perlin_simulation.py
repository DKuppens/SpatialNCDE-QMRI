from perlin_numpy import generate_perlin_noise_2d, generate_perlin_noise_3d
import numpy as np
import torch

from qmri.forward_model.ivim import ivim_parameters_to_signal


def SNR_patches(SNR: list[int], n_samples: int, patch_size: list[int]) -> np.ndarray:

    # Create random distribution of noise
    noise = np.random.uniform(0, 1, (n_samples, *patch_size))

    SNR_array = np.exp(np.log(SNR[1]) + (noise * (np.log(SNR[0]) - np.log(SNR[1]))))

    return SNR_array

def random_bval_arrays(n_samples: int, bounds: list[int], bval_set: list[int]) -> list[np.ndarray]:

    bval_arrays = []

    bval_set_below_50 = [bval for bval in bval_set if bval < 50]
    bval_set_between_50_100 = [bval for bval in bval_set if bval >= 50 and bval < 100]
    bval_set_over_100 = [bval for bval in bval_set if bval >= 100]

    sizes = np.random.randint(bounds[0], bounds[1], size=n_samples)

    sizes_below_100 = np.ceil(sizes / 2).astype(int)
    sizes_below_50 = np.ceil(sizes_below_100 / 2).astype(int)
    sizes_between_50_100 = sizes_below_100 - sizes_below_50
    sizes_over_100 = sizes - sizes_below_100

    for i in range(n_samples):

        bvals_below_50 = np.random.choice(bval_set_below_50, sizes_below_50[i], replace=False)
        bvals_between_50_100 = np.random.choice(bval_set_between_50_100, sizes_between_50_100[i], replace=False)
        bvals_over_100 = np.random.choice(bval_set_over_100, sizes_over_100, replace=False)

        bvals = np.concatenate([
            np.array([0]), # Ensure b=0 is always part of the array
            bvals_below_50,
            bvals_between_50_100,
            bvals_over_100
        ])

        # Sort the array by b value
        bvals = bvals[np.argsort(np.asarray(list(set(bvals))))]
        bvals.sort()
        #print(f"{bvals=}")

        bval_arrays.append(bvals)

    return bval_arrays


def norm(array, axes):
    """
    Normalize a given nd-array to [0, 1] intervalm along specified axes
    Args:
        array: Array to be normalized
        axes: Axes along which to normalize

    Returns:

    """

    if len(axes) == 2:
        array_min = np.min(array, axis=axes)[..., None, None]
        array_max = np.max(array, axis=axes)[..., None, None]
    else:
        array_min = np.min(array, axis=axes)[..., None, None, None]
        array_max = np.max(array, axis=axes)[..., None, None, None]

    return (array - array_min) / (array_max - array_min)

def binning(parameter_coeffs, noise_func, simulation_parameters: dict):

    binning_parameters = simulation_parameters["binning"]

    patch_size = simulation_parameters["patch_size"]
    res = simulation_parameters["res"]

    mix_bins = binning_parameters["mix_bins"]

    bin_ranges = binning_parameters["bin_ranges"] if mix_bins else None

    if type(binning_parameters["n_bins"]) == int:
        n_bins = binning_parameters["n_bins"]
    else:
        n_bins = np.random.randint(binning_parameters["n_bins"][0], binning_parameters["n_bins"][1]+1)

    percentiles = np.linspace(0, 100, num=n_bins+1)

    for n in range(simulation_parameters["samples"]):
        shared_value_map = noise_func(patch_size, [int(single_res * 2) if single_res > 1 else 1 for single_res in res])

        for parameter in parameter_coeffs:
            parameter_min = simulation_parameters["parameter_ranges"][parameter][0]
            parameter_max = simulation_parameters["parameter_ranges"][parameter][1]
            parameter_value_map = noise_func(patch_size, res)
            parameter_map = np.ones_like(parameter_value_map)

            for i in range(n_bins):
                lower_percentile = percentiles[i]
                upper_percentile = percentiles[i+1]

                dependence_weight = np.random.uniform(low=0.0, high=0.5)

                structural_map = parameter_coeffs[parameter][n, ...]

                value_map = dependence_weight * shared_value_map + (1 - dependence_weight) * parameter_value_map

                if upper_percentile == 100:
                    idxs = np.where(structural_map > np.percentile(structural_map, lower_percentile))

                elif lower_percentile == 0:
                    idxs = np.where(structural_map < np.percentile(structural_map, upper_percentile))
                else:
                    idxs = np.where(
                        np.logical_and(
                            structural_map > np.percentile(structural_map, lower_percentile),
                            structural_map < np.percentile(structural_map, upper_percentile)
                        )
                    )

                bin = structural_map[idxs]

                if bin_ranges is not None:
                    bin_range = np.random.choice(bin_ranges)
                else:
                    try:
                        bin_range = binning_parameters["bin_ranges"][i]
                    except IndexError:
                        bin_range = binning_parameters["bin_ranges"][-1]

                method = binning_parameters["method"]

                if method == "scale":
                    parameter_map[idxs] = structural_map[idxs] * np.random.uniform(size=bin.shape, **bin_range)
                elif method == "replace":
                    parameter_map[idxs] = np.random.uniform(size=bin.shape, **bin_range)
                elif method == "perlin":
                    value_map_bin = value_map[idxs]
                    # Nonrmalize the value map to fall within the parameter range
                    parameter_map[idxs] = bin_range["low"] + \
                                                (value_map_bin - value_map_bin.min()) * \
                                                (bin_range["high"] - bin_range["low"]) / \
                                                (value_map_bin.max() - value_map_bin.min())
                    if np.random.rand() < 0.5:
                        parameter_map[idxs] = np.sort(parameter_map[idxs])[::-1][np.argsort(np.argsort(parameter_map[idxs]))]

                elif method == "point":
                    parameter_map[idxs] = np.random.uniform(size=1, **bin_range)[0]
                else:
                    raise Exception("Unsupported simulation binning method")

            parameter_coeffs[parameter][n, ...] = parameter_min + (parameter_map * (parameter_max - parameter_min))

    return parameter_coeffs

def simulate_patches(n_samples, xval_arrays, simulation_func, SNR_range, simulation_parameters: dict):

    if not simulation_parameters["fixed"]:
        max_xvals = 10 #TODO
    else:
        max_xvals = xval_arrays[0].shape[0]

    padded_xvals, padding_list = [], []

    vis = simulation_parameters["vis"]

    # Pad each sequence to the length of the longest sequence
    for xvals in xval_arrays:
        diff = max_xvals - xvals.shape[0]

        if diff > 0:
            padding = [(0, diff)] + [(0, 0) for _ in range(len(xvals.shape[1:]))]
            xvals = np.pad(xvals, padding, mode="edge")
        padding_list.append(-diff if ((diff > 0) and vis) else None)
        padded_xvals.append(xvals)

    patch_size = simulation_parameters["patch_size"]

    # Expand xval arrays to patch size

    xval_arrays = np.array(padded_xvals)

    if len(patch_size) == 2:

        noise_func = generate_perlin_noise_2d

        xval_arrays = np.array([
            [
                xval_arrays for _ in range(patch_size[1])
            ] for _ in range(patch_size[0])
        ])
    elif patch_size == 3:

        noise_func = generate_perlin_noise_3d

        xval_arrays = np.array([
            [
                [
                    xval_arrays for _ in range(patch_size[2])
                ] for _ in range(patch_size[1])
            ] for _ in range(patch_size[0])
        ])
    else:
        raise Exception("Invalid patch size, must be either two- or three-dimensional.")

    # Reshape from [X, Y, Z, xvals, 1] to [xvals, 1, X, Y, Z]
    xval_arrays = np.moveaxis(xval_arrays, (-1, -2), (0, 1))

    parameter_ranges = simulation_parameters["parameter_ranges"]

    parameter_coeffs = {parameter:[] for parameter in parameter_ranges}

    res = simulation_parameters["res"] if simulation_parameters["res"] else (4, 4)

    shared_weight = simulation_parameters["weighted"]["shared_coeff_weight"]
    individual_weight = simulation_parameters["weighted"]["param_coeff_weight"]

    shared_coeff_weight = shared_weight / (shared_weight + individual_weight)
    param_coeff_weight = individual_weight / (shared_weight + individual_weight)

    for _ in range(n_samples):
        coeffs = noise_func(patch_size, res)

        for parameter in parameter_coeffs:
            # Linear combination of shared and individual maps
            parameter_coeff = coeffs * shared_coeff_weight + noise_func(patch_size, res) * param_coeff_weight

            # Normalize map to [0, 1] interval
            parameter_coeff = (parameter_coeff - parameter_coeff.min()) / (parameter_coeff.max() - parameter_coeff.min())

            parameter_coeffs[parameter].append(parameter_coeff)

    # Make list of patches into nd-array
    for parameter in parameter_coeffs:
        parameter_coeffs[parameter] = np.array(parameter_coeffs[parameter])

    if binning:
        parameter_coeffs = binning(parameter_coeffs, noise_func, simulation_parameters)

    SNR_arrays = SNR_patches(SNR_range, n_samples, patch_size)

    simulated_data, gt_data = simulation_func(
        xval_arrays,
        SNR_arrays,
        **parameter_coeffs,
        simulation_parameters=simulation_parameters
    )

    if len(simulated_data.shape) == 3:
        simulated_data = simulated_data[:, None, ...]
        gt_data = gt_data[:, None, ...]

    simulated_data = np.moveaxis(simulated_data, 0, 1)
    gt_data = np.moveaxis(gt_data, 0, 1)

    data = []

    for i in range(n_samples):
        data_patch = dict()

        for parameter in parameter_coeffs:
            data_patch[parameter] = parameter_coeffs[parameter][i, ...]
        data_patch["xvals"] = xval_arrays[:, i, ...][:padding_list[i], ...]

        data_patch["signals"] = simulated_data[i, ...][:padding_list[i], ...]
        data_patch["noiseless_signals"] = gt_data[i, ...][:padding_list[i], ...]


        if len(patch_size) == 3:
            data_patch["signals"] = data_patch["signals"].squeeze()
            data_patch["noiseless_signals"] = data_patch["noiseless_signals"].squeeze()

        data.append(data_patch)

    return data

def simulate_ivim(bvals, SNR_arrays, return_gt=True, **kwargs):

    D = kwargs["D"]
    Dp = kwargs["Dp"]
    f = kwargs["f"]
    S0 = kwargs["S0"]

    bvals.sort(axis=0)

    simulated_data = ivim_parameters_to_signal(
        torch.tensor(D),
        torch.tensor(Dp),
        torch.tensor(f),
        torch.tensor(S0),
        torch.tensor(np.asarray(bvals))
    ).cpu().detach().numpy()

    noise_real = np.random.normal(0, 1 / SNR_arrays, (bvals.shape[0], *SNR_arrays.shape)).squeeze()
    noise_imag = np.random.normal(0, 1 / SNR_arrays, (bvals.shape[0], *SNR_arrays.shape)).squeeze()

    noisy_data = np.sqrt((simulated_data.squeeze() + noise_real)**2 + noise_imag**2).squeeze()

    if return_gt:
        return noisy_data, simulated_data.squeeze()

    return noisy_data




