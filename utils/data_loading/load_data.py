import logging
import pickle
import torch
import torchio
import os

import numpy as np

from qmri.data_loading.ivim.load_ivim_data import load_ivim_subject
from qmri.simulation.create_simulated_data import create_structured_simulation_data, \
    create_unstructured_simulation_data


def load_train_data(data, parameters):
    data['in_vivo'] = {}
    data['simulation'] = {}

    if parameters['data']['in_vivo']['train']:
        data['in_vivo']['train'] = load_invivo_data(parameters['data']['in_vivo']['train'])
        logging.info(f"loaded {len(data['in_vivo']['train'])} studies of in vivo train data")

    if parameters['data']['in_vivo']['validation']:
        data['in_vivo']['validation'] = load_invivo_data(parameters['data']['in_vivo']['validation'])
        logging.info(f"loaded {len(data['in_vivo']['validation'])} studies of in vivo validation data")

    if parameters['data']['simulation']['train']:
        data['simulation']['train'] = load_simulation_data(parameters['data']['simulation']['train'])
        logging.info(f"loaded {len(data['simulation']['train'] )} studies of simulation train data")

    if parameters['data']['simulation']['validation']:
        data['simulation']['validation'] = load_simulation_data(parameters['data']['simulation']['validation'])
        logging.info(f"loaded {len(data['simulation']['validation'] )} studies of in simulation val data")

    return data


def load_test_data(data, parameters):
    data['in_vivo'] = {}
    data['simulation'] = {}

    if parameters['data']['in_vivo']['test']:
        data['in_vivo']['test'] = load_invivo_data(parameters['data']['in_vivo']['test'])
        logging.info(f"loaded {len(data['in_vivo']['test'] )} studies of in vivo test data")

    if parameters['data']['simulation']['test']:
        data['simulation']['test'] = load_simulation_data(parameters['data']['simulation']['test'])
        logging.info(f"loaded {len(data['simulation']['test'] )} studies of simulation test data")

    return data


def load_simulation_data(simulation_parameters):

    # determine amount of simulated samples required
    data_per_study = {}
    for study_simulation_parameters in simulation_parameters:
        if 'samples' in study_simulation_parameters.keys():
            samples = study_simulation_parameters['samples']
        else:
            raise ValueError

        if 'seed' in study_simulation_parameters.keys():
            seed = study_simulation_parameters['seed']
        else:
            seed = None

        if 'structured' in study_simulation_parameters.keys() and study_simulation_parameters['structured'] is not None:
            #simulation_set = simulated_structured_data(study_simulation_parameters, samples)
            simulation_set = create_structured_simulation_data(study_simulation_parameters, samples, seed)
        else:
            simulation_set = create_unstructured_simulation_data(study_simulation_parameters, samples, seed)

        data_per_study[study_simulation_parameters['name']] = simulation_set
    return data_per_study


def load_invivo_data(data_parameters):
    """
    loads dataset according to data_parameters
    Args:
        data_parameters: list of studies to load, each study is a dict containing necessary info to load images

    Returns:
        data_per_study: dict with data organized per study

    """
    data_per_study = {}
    for study in data_parameters:
        qmri_method = study['qmri']
        study_name = study['name']
        logging.info(f'started loading data for study {study_name}')
        data_per_study[study_name] = load_study(study['path'], study['patient_ids'], qmri_method, study)
        logging.info(f'finished loading data for study {study_name}')

    return data_per_study


def load_study(study_path, patient_ids, qmri_method, parameters):
    """
    loads subjects for a study
    Args:
        study_path: path where to look for patient  files
        patient_ids: ids of patients to load
        qmri_method: qmri method, determines what data to load

    Returns:
        list_of_subjects: list containing all subjects for a specified study who meet the patient_ids criteria

    """

    # initialize data structures
    list_of_subjects = []

    # for every patient id
    for patient_id in patient_ids:
        study_patient_path = study_path + f'P{patient_id}'
        if qmri_method == 'IVIM':
            subject = load_ivim_subject(study_patient_path)
            if 'mask' in parameters.keys() and parameters['mask']['load_mask']:
                if 'permutation' in parameters['mask'].keys():
                    valid_mask = load_mask(study_patient_path, parameters['mask']['permutation'])
                else:
                    valid_mask = load_mask(study_patient_path)
                subject.add_image(torchio.LabelMap(tensor=torch.Tensor(valid_mask)), 'valid_mask')
            list_of_subjects.append(subject)
        else:
            raise NotImplementedError
        logging.info(f'in vivo data loaded from {patient_id} in {study_path}')
    logging.info(f'in vivo data loaded from {study_path}')

    return list_of_subjects

def load_parametermaps(data, parameters):

    for dataset in data["in_vivo"]:
        for study, study_params in zip(data["in_vivo"][dataset], parameters["data"]["in_vivo"][dataset]):
            study_data_list = data["in_vivo"][dataset][study]

            for single_subject, p_id in zip(study_data_list, study_params["patient_ids"]):

                study_dir = study_params["path"].split("/")[-2]

                parametermaps_path = parameters["training"]["parameter_maps"]["path"] + "/" + study_dir + "/" + f"P{p_id}"

                with open(parametermaps_path + "/" "D_map.pckl", "rb") as f:
                    D_map = pickle.load(f)
                single_subject.add_image(torchio.Image(tensor=D_map.unsqueeze(0)), "D_map")

                with open(parametermaps_path + "/" "Dp_map.pckl", "rb") as f:
                    Dp_map = pickle.load(f)
                single_subject.add_image(torchio.Image(tensor=Dp_map.unsqueeze(0)), "Dp_map")

                with open(parametermaps_path + "/" "f_map.pckl", "rb") as f:
                    f_map = pickle.load(f)
                single_subject.add_image(torchio.Image(tensor=f_map.unsqueeze(0)), "f_map")

                with open(parametermaps_path+ "/" + "S0_map.pckl", "rb") as f:
                    S0_map = pickle.load(f)
                single_subject.add_image(torchio.Image(tensor=S0_map.unsqueeze(0)), "S0_map")
    return data

def load_mask(study_subject_path, permutation=None):
    """
    loads mask from study_subject_path
    Args:
        study_subject_path: path to study subject folder
        permutation: permutation of mask

    Returns:
        image: mask image
    """

    # find all files that match study path and subject id
    study_subject_path += '/mask/'

    for mask_slice_path in os.listdir(study_subject_path):
        file_path = os.path.join(study_subject_path, mask_slice_path)
        logging.info(f'start loading data from {file_path}')

        if file_path[-2:] == "gz" or file_path[-2:] == "ii":
            image = torchio.Image(file_path)
            image.set_data(image.data.to(dtype=torch.float32))
            mask = image.numpy()
            if permutation is not None:
                mask = np.transpose(mask, permutation)

        elif file_path[-3:] == "dcm":
            image = torchio.Image(file_path)
            mask = image.numpy()
            if permutation is not None:
                mask = np.transpose(mask, permutation)
    return mask

