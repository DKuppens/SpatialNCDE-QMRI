import random

import numpy as np
import torch
import torchio

from qmri.simulation.ivim_simulation import create_list_of_simulated_ivim_signals, create_list_of_random_bval_arrays
from qmri.simulation.ivim_perlin_simulation import simulate_ivim_patches, simulate_ivim_patches_new

from qmri.simulation.perlin_simulation import random_bval_arrays, simulate_patches, simulate_ivim

def simulated_structured_data(simulation_parameters, n_samples, seed=None):

    if simulation_parameters["structured"]["sort_on_xvals"] and simulation_parameters["structured"]["sort_on_SNR"]:
        structured_SNR = random.choice(np.linspace(
            simulation_parameters["SNR"][0],
            simulation_parameters["SNR"][1],
            dtype='int'
        ))
        structured_SNRs = [structured_SNR, structured_SNR + 1]

        if simulation_parameters["qmri"] == "IVIM":
            xval = "bvalues"
            random_xvals = random_bval_arrays
            bounds = simulation_parameters[xval]["size"]
            simulation_func = simulate_ivim
            sample_set = simulation_parameters[xval]["sample_set"]
        else:
            raise NotImplementedError("Only IVIM simulation is implemented")

        if simulation_parameters["fixed"]:
            fixed_list = [np.array(simulation_parameters[xval])]
            samples_per_patient = simulation_parameters["structured"]["samples_per_patient"]
            nb_patients = simulation_parameters["structured"]["nb_patients"]
            nb_lists = samples_per_patient * nb_patients

            structured_xvals = [el for el in fixed_list for _ in range(nb_lists)]
        else:
            structured_xvals = random_xvals(
                simulation_parameters["structured"]["nb_patients"],
                bounds,
                sample_set
            )
            structured_xvals_list = []
            for i in range(len(structured_xvals)):
                structured_xvals_list.append(
                    [structured_xvals[i]] * simulation_parameters['structured']['samples_per_patient'])
            structured_xvals = [item for sublist in structured_xvals_list for item in sublist]

        if simulation_parameters["patches"]:
            unstructured_sim = simulate_patches(
                simulation_func=simulation_func,
                n_samples=n_samples,
                xval_arrays=structured_xvals,
                SNR_range=structured_SNRs,
                simulation_parameters=simulation_parameters
            )
        else:
            raise Exception("Only patch-based simulation implemented")

        subject_list = []

        for i in range(n_samples):

            subject_dict = dict()

            start_sample = i * simulation_parameters["structured"]["samples_per_patient"]
            end_sample = (i + 1) * simulation_parameters["structured"]["samples_per_patient"]

            unstructured_sim_patients = unstructured_sim[start_sample:end_sample]
            n_xvals = len(structured_xvals[start_sample])

            if simulation_parameters["patches"]:
                parameter_dict = dict()
                for patient in unstructured_sim_patients:
                    for key, value in patient.items():
                        if key not in parameter_dict:
                            parameter_dict[key] = []
                        if "signals" not in key:
                            patient[key] = value[..., None]

                        parameter_dict[key].append(patient[key])


                for data, values in parameter_dict.items():
                    if data == "xvals":
                        values = values[0]
                    if "signals" in data:
                        values = np.moveaxis(np.stack(values), 0, -1)
                    else:
                        values = np.stack(values)

                    parameter_dict[data] = torchio.Image(
                        tensor=torch.Tensor(values)
                    )
                subject_list.append(torchio.Subject(parameter_dict))
    return subject_list


def create_structured_simulation_data(simulation_parameters, samples, seed=None):
    """
    loads structured (4D volumes) simulation data
    Args:
        simulation_parameters:
        samples:

    Returns: simulation_set, a list of Subjects

    """

    if simulation_parameters['structured']['sort_on_xvals'] and simulation_parameters['structured']['sort_on_SNR']:
        structured_SNR = random.choice(np.linspace(simulation_parameters['SNR'][0],
                                                   simulation_parameters['SNR'][1], dtype='int'))
        structured_SNRs = [structured_SNR, structured_SNR + 1]
        if simulation_parameters['qmri'] == 'IVIM':
            # Generate b-value arrays for all patients, given a fixed list
            if 'fixed' in simulation_parameters.keys() and simulation_parameters['fixed']:
                fixed_list = [np.array(simulation_parameters['bvalues'])]
                nb_lists = (simulation_parameters['structured']['samples_per_patient'] *
                            simulation_parameters['structured']['nb_patients'])
                structured_xvals = [el for el in fixed_list for _ in range(nb_lists)]
            # Randomly sample b-value arrays for all patients
            else:
                structured_xvals = create_list_of_random_bval_arrays(
                    simulation_parameters['structured']['nb_patients'],
                    simulation_parameters['bvalues']['size'],
                    simulation_parameters['bvalues']['sample_set'],
                    seed
                )
                structured_xvals_list = []
                for i in range(len(structured_xvals)):
                    structured_xvals_list.append([structured_xvals[i]]*simulation_parameters['structured']['samples_per_patient'])
                structured_xvals = [item for sublist in structured_xvals_list for item in sublist]
            # Perlin based spatial data simulation
            if simulation_parameters["patches"]:
                unstructured_sim = simulate_ivim_patches_new(
                    SNR_range=structured_SNRs,
                    n_samples=samples,
                    list_of_bvalues=structured_xvals,
                    simulation_parameters=simulation_parameters
                )
            # One dimensional data simulation
            else:
                unstructured_sim = create_list_of_simulated_ivim_signals(
                    SNR_range=structured_SNRs,
                    samples=samples,
                    parameter_ranges=simulation_parameters['parameter_ranges'],
                    simulation_method=simulation_parameters['simulation_method'],
                    list_of_bvalues=structured_xvals,
                    seed_nr=seed
                )
        else:
            raise NotImplementedError

        subject_list = []
        for i in range(simulation_parameters['structured']['nb_patients']):
            subject_dict = {}
            # Get the samples for each patient
            start_sample = i * simulation_parameters['structured']['samples_per_patient']
            end_sample = (i+1) * simulation_parameters['structured']['samples_per_patient']
            unstructured_sim_patient = unstructured_sim[start_sample:end_sample]
            nb_xvals = len(structured_xvals[start_sample])
            if simulation_parameters['qmri'] == 'IVIM':
                # No need to reshape in patch based simulation
                if simulation_parameters["patches"]:
                    D_image, Dp_image, f_image, S0_image = [], [], [], []
                    D_coeff_image, Dp_coeff_image, f_coeff_image, S0_coeff_image = [], [], [], []
                    signals_stack = []
                    for el in unstructured_sim_patient:
                        # Check whether dummy dimension nees to be added
                        if len(simulation_parameters["patch_size"]) == 2:
                            # Add dummy dimensions for all images except the signals
                            for key, value in el.items():
                                if key == "signals":
                                    continue
                                el[key] = value[..., None]
                        D_image.append(el["D"])
                        Dp_image.append(el["Dp"])
                        f_image.append(el["f"])
                        S0_image.append(el["S0"])

                        D_coeff_image.append(el['D_coeff'])
                        Dp_coeff_image.append(el["Dp_coeff"])
                        f_coeff_image.append(el["f_coeff"])
                        S0_coeff_image.append(el["S0_coeff"])

                        signals_tensor = el["signals"]
                        gt_tensor = el["noiseless_signals"]
                        if len(signals_tensor.shape) == 3:
                            signals_tensor = signals_tensor[..., None]
                            gt_tensor = gt_tensor[..., None]
                        if len(gt_tensor.shape) > 4:
                            gt_tensor = gt_tensor.squeeze(-1)
                    subject_dict["D_image"] = torchio.Image(
                        tensor=torch.Tensor(np.stack(D_image))
                    )
                    subject_dict["Dp_image"] = torchio.Image(
                        tensor=torch.Tensor(np.stack(Dp_image))
                    )
                    subject_dict["f_image"] = torchio.Image(
                        tensor=torch.Tensor(np.stack(f_image))
                    )
                    subject_dict["S0_image"] = torchio.Image(
                        tensor=torch.Tensor(np.stack(S0_image))
                    )
                    subject_dict["D_coeff_image"] = torchio.Image(
                        tensor=torch.Tensor(np.stack(D_coeff_image))
                    )
                    subject_dict["Dp_coeff_image"] = torchio.Image(
                        tensor=torch.Tensor(np.stack(Dp_coeff_image))
                    )
                    subject_dict["f_coeff_image"] = torchio.Image(
                        tensor=torch.Tensor(np.stack(f_coeff_image))
                    )
                    subject_dict["S0_coeff_image"] = torchio.Image(
                        tensor=torch.Tensor(np.stack(S0_coeff_image))
                    )

                    subject_dict["signals"] = torchio.Image(
                        tensor=signals_tensor
                    )

                    subject_dict["noiseless_signals"] = torchio.Image(
                        tensor=gt_tensor
                    )
                else:
                    subject_dict['D_image'] = torchio.Image(tensor=torch.Tensor(
                        np.reshape(np.stack([el['D'] for el in unstructured_sim_patient]),
                                   (1, *simulation_parameters['structured']['shape']))))
                    subject_dict['Dp_image'] = torchio.Image(tensor=torch.Tensor(
                        np.reshape(np.stack([el['Dp'] for el in unstructured_sim_patient]),
                                   (1, *simulation_parameters['structured']['shape']))))
                    subject_dict['f_image'] = torchio.Image(tensor=torch.Tensor(
                        np.reshape(np.stack([el['f'] for el in unstructured_sim_patient]),
                                   (1, *simulation_parameters['structured']['shape']))))
                    subject_dict['S0_image'] = torchio.Image(tensor=torch.Tensor(
                        np.reshape(np.stack([el['S0'] for el in unstructured_sim_patient]),
                                   (1, *simulation_parameters['structured']['shape']))))
                    subject_dict['D_coeff_image'] = torchio.Image(tensor=torch.Tensor(
                        np.reshape(np.stack([el['D_coeff'] for el in unstructured_sim_patient]),
                                   (1, *simulation_parameters['structured']['shape']))))
                    subject_dict['Dp_coeff_image'] = torchio.Image(tensor=torch.Tensor(
                        np.reshape(np.stack([el['Dp_coeff'] for el in unstructured_sim_patient]),
                                   (1, *simulation_parameters['structured']['shape']))))
                    subject_dict['f_coeff_image'] = torchio.Image(tensor=torch.Tensor(
                        np.reshape(np.stack([el['f_coeff'] for el in unstructured_sim_patient]),
                                   (1, *simulation_parameters['structured']['shape']))))
                    subject_dict['S0_coeff_image'] = torchio.Image(tensor=torch.Tensor(
                        np.reshape(np.stack([el['S0_coeff'] for el in unstructured_sim_patient]),
                                   (1, *simulation_parameters['structured']['shape']))))
                    subject_dict['signals'] = torchio.Image(tensor=torch.Tensor(
                        np.reshape(np.transpose(np.stack([el['signals'] for el in unstructured_sim_patient])),
                                   (nb_xvals, *simulation_parameters['structured']['shape']))))
            else:
                raise NotImplementedError
            if simulation_parameters["patches"]:
                subject_dict["xvals"] = torchio.Image(
                    tensor=torch.Tensor(unstructured_sim_patient[0]['xvals'])
                )
            else:
                subject_dict['xvals'] = torchio.Image(tensor=torch.Tensor(
                    np.reshape(unstructured_sim_patient[0]['xvals'], (len(unstructured_sim_patient[0]['xvals']), 1, 1, 1))))
            subject_list.append(torchio.Subject(subject_dict))

    else:
        raise NotImplementedError

    return subject_list


def create_unstructured_simulation_data(simulation_parameters, samples, seed):
    """
    loads structured (4D volumes) simulation data
    Args:
        seed:
        simulation_parameters:
        samples:

    Returns: simulation_set, a list of Subjects

    """
    if simulation_parameters['qmri'] == 'IVIM':
        # generate b values at which data needs to be simulated
        if isinstance(simulation_parameters['bvalues'], dict):
            bvalue_lists = create_list_of_random_bval_arrays(samples, simulation_parameters['bvalues']['size'],
                                                             simulation_parameters['bvalues']['sample_set'],
                                                             seed)
        else:
            bvalue_lists = [simulation_parameters['bvalues']] * samples

        simulation_set = create_list_of_simulated_ivim_signals(SNR_range=simulation_parameters['SNR'],
                                                               samples=samples,
                                                               parameter_ranges=simulation_parameters['parameter_ranges'],
                                                               simulation_method=simulation_parameters['simulation_method'],
                                                               list_of_bvalues=bvalue_lists,
                                                               seed_nr=seed)

    if simulation_parameters['seed_nr'] is None:
        random.shuffle(simulation_set)
    else:
        random.Random(seed).shuffle(simulation_set)

    return simulation_set
