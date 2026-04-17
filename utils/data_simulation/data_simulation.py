import torch
from torch.utils.data import Dataset


import numpy as np

from qmri.simulation.create_simulated_data import create_structured_simulation_data
from utils.data_processing.ProcessorCreator import ProcessorCreator


class PerlinSimulationDataset(Dataset):

    def __init__(self, parameters, set):
        # Store the parameterfile of the run
        self.parameters = parameters
        # Store the simulation parameters
        self.simulation_parameters = parameters["data"]["simulation"][set]
        # Store the preprocessing parameters
        self.preprocessing_parameters = parameters["preprocessing"]
        # Type of data, e.g.: train, validation, test
        self.set = set

        # Initialize the preprocessing modules
        self.preprocessors = []

        for preprocessing_module, preprocessor_parameters in self.preprocessing_parameters.items():
            processor_parameters = preprocessor_parameters["processing_parameters"]
            processor = ProcessorCreator.create(preprocessing_module, processor_parameters)
            self.preprocessors.append(processor)

        for simulation_set in self.simulation_parameters:
            simulation_set["samples"] = 1
            simulation_set["structured"]["nb_patients"] = 1


    def __len__(self):
        # The length of the dataset is the number of samples seen in a single epoch

        if self.set == "train":
            length = self.parameters["training"]["batch_size"] * self.parameters["training"]["steps_per_epoch"]
        else:
            length = self.parameters["validation"]["batch_size"] * self.parameters["validation"]["validation_steps"]
        return length

    def __getitem__(self, idx):
        study_parameters = np.random.choice(self.simulation_parameters)

        # Takes parameter of s single study of data
        sample = create_structured_simulation_data(study_parameters,1 )[0]

        for i, (preprocessing_module, processor_parameters) in enumerate(self.preprocessing_parameters.items()):
            if self.set in processor_parameters["inclusion_parameters"]["include_application"]:
                if study_parameters["name"] in processor_parameters["inclusion_parameters"]["include_study"]:
                    sample = self.preprocessors[i](sample)
        return sample


