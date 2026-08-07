import sys
import os
import argparse
import yaml


from collections import defaultdict

# Get the current script's directory
current_dir = os.path.dirname(os.path.abspath(__file__))
# Get the parent directory by going one level up
parent_dir = os.path.dirname(current_dir)
# Add the parent directory to sys.path
sys.path.append(parent_dir)

from utils.data_loading.dataloaders import create_patch_train_dataloaders, create_patch_val_dataloaders
from utils.data_loading.load_data import load_train_data, load_parametermaps
from utils.data_processing.preprocess_data import preprocess_data
from utils.data_modification.modify_data import flatten_data_structure
from utils.data_simulation.data_simulation import PerlinSimulationDataset

from models.create_model import create_model
from models.SpatialNCDE.train import train_SpatialNCDE

from utils.setup import setup_target_folder, copy_parameterfile
from utils.set_seed import set_seed
import torch

import torch._dynamo

torch._dynamo.config.suppress_errors = True

def dict_to_default(param_dict, default=None):

    param_dict = defaultdict(lambda: default, param_dict)

    for key in param_dict:
        if isinstance(param_dict[key], dict):
            param_dict[key] = dict_to_default(param_dict[key], default=default)
        if isinstance(param_dict[key], list) and len(param_dict[key]) > 0:
            if isinstance(param_dict[key][0], dict):
                new_list = [dict_to_default(sub_dict) for sub_dict in param_dict[key]]
                param_dict[key] = new_list

    return param_dict

def select_device(target_device: str):
    if not torch.cuda.is_available():
        print("GPU Not Available, Running on CPU")
        device = torch.device("cpu")
    elif target_device == "gpu":
        print("Starting Training on GPU")
        device = torch.device("cuda")
    elif target_device == "cpu":
        print("Starting Training on CPU")
        device = torch.device("cpu")
    else:
        print("Unexpected Device Type, Defaulting to GPU")
        device = torch.device("cuda")

    return device


def train_function(args):

    path_to_parameterfile = args.parameterfile

    print(f"Using parameterfile at: {path_to_parameterfile}")

    with open(path_to_parameterfile) as f:
        parameters = yaml.load(f, Loader=yaml.Loader)

    # Turn parameterfile into default dictionary to prevent key errors
    parameters = dict_to_default(parameters, None)

    if parameters["experiment"]["save"]:
        target_folder = setup_target_folder(parameters, "")
        copy_parameterfile(path_to_parameterfile, target_folder)
    else:
        target_folder = None

    device = select_device(parameters["experiment"]["device"].lower())

    if args.seed is not None:
        parameters["experiment"]["seed"] = args.seed

    if parameters["experiment"]["seed"] is not None:
        if parameters["data"]["simulation"]["train"]:
           for sim_params in parameters["data"]["simulation"]["train"]:
               sim_params["seed"] = parameters["experiment"]["seed"]
        if parameters["data"]["simulation"]["validation"]:
            for sim_params in parameters["data"]["simulation"]["validation"]:
                sim_params["seed"] = parameters["experiment"]["seed"]

        set_seed(parameters["experiment"]["seed"])
        print(f"Set seed at value: {parameters['experiment']['seed']}")

    if not parameters["training"]["live_sampling"]:
        print("Loading Data")
        # if parameters["data"]["in_vivo_sim"]["train"]:
        #     data = ivim_in_vivo_simulation(parameters, parameters["training"]["bval_norm"])
        # else:
        data = dict()
        data = load_train_data(data, parameters)
        if parameters["training"]["parameter_maps"]:
            data = load_parametermaps(data, parameters)

        print("Finished loading data")

        if parameters["preprocessing"]:
            print("Starting Data Preprocessing")
            data = preprocess_data(data, parameters["preprocessing"])
            print("End Data Processing")
        else:
            print("No Preprocessing Applied")
        train_set, val_set, test_set = flatten_data_structure(data)
    else:
        train_set = PerlinSimulationDataset(parameters, "train")
        val_set = PerlinSimulationDataset(parameters, "validation")
        test_set = PerlinSimulationDataset(parameters, "test")

    model = create_model(parameters, device)

    # Loading model from checkpoint
    if parameters["experiment"]["checkpoint"]:
        print(f"Loading Model from checkpoint at: {parameters['experiment']['checkpoint']}")
        state_dict = torch.load(parameters["experiment"]["checkpoint"], weights_only=True)
        model.load_state_dict(state_dict)

    if parameters["model"]["family"].lower() == "spatialncde":
        if parameters["model"]["readout"]["freeze"]:
            print(f"Freezing weights of readout network")
            for param in model.readout.parameters():
                param.requires_grad_(False)
        if parameters["model"]["CDE"]["freeze"]:
            print("Freezing weights of CDE network")
            for param in model.func.parameters():
                param.requires_grad_(False)
        if parameters["model"]["initial"]["freeze"]:
            print("Freezing weights of initial network")
            for param in model.initial.parameters():
                param.requires_grad_(False)

    if parameters["training"]["forward_padding"] is None:
        forward_padding = 0
    else:
        forward_padding = parameters["training"]["forward_padding"]

    train_loader = create_patch_train_dataloaders(
        train_set,
        parameters["training"]["batch_size"],
        parameters["qmri_fit"]["model"],
        parameters["training"]["steps_per_epoch"],
        parameters["training"]["patch_size"] + 2*forward_padding,
        parameters["training"]["excl_dim"],
        True if parameters["training"]["parameter_maps"] else False,
        True if parameters["training"]["bval_masking"] else False,
        True if parameters["training"]["live_sampling"] else False,
        True if parameters["training"]["teacher_forcing"] else False
    )

    val_loader = create_patch_val_dataloaders(
        val_set,
        parameters["validation"]["batch_size"],
        parameters["qmri_fit"]["model"],
        parameters["validation"]["validation_steps"],
        parameters["validation"]["patch_size"] + 2*forward_padding,
        parameters["validation"]["excl_dim"],
        True if parameters["training"]["parameter_maps"] else False,
        True if parameters["training"]["bval_masking"] else False,
        True if parameters["training"]["live_sampling"] else False,
        True if parameters["training"]["teacher_forcing"] else False
    )

    if parameters["wandb"]:
        if parameters["wandb"]["images"]:

            with open(parameters["wandb"]["vis_params"]) as f:
                vis_params = yaml.load(f, Loader=yaml.Loader)

            vis_params["data"] = dict()
            vis_params["data"]["simulation"] = dict()
            vis_params["data"]["simulation"]["train"] = parameters["data"]["simulation"]["validation"]
            vis_params["data"]["simulation"]["validation"] = []
            vis_params["data"]["simulation"]["test"] = []

            vis_params["data"]["in_vivo"] = dict()
            vis_params["data"]["in_vivo"]["train"] = []
            vis_params["data"]["in_vivo"]["validation"] = []
            vis_params["data"]["in_vivo"]["test"] = []

            wandb_data = dict()
            wandb_data = load_train_data(wandb_data, vis_params)
            wandb_data = preprocess_data(wandb_data, parameters["preprocessing"])
            parameters["wandb"]["vis_params"] = vis_params
        else:
            wandb_data = None
    else:
        wandb_data = None
    #train_func = torch.compile(train_SpatialNCDE)
    train_func = train_SpatialNCDE

    print("Starting Training")
    model = train_func(
        model,
        parameters,
        train_loader,
        val_loader,
        device,
        target_folder,
        wandb_data
    )

    print("Finished Training")

    if parameters["experiment"]["save"]:
        print(f"Saving model at {os.getcwd() + target_folder + '/model.pt'}")
        torch.save(model.state_dict(), target_folder + "/model.pt")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--parameterfile", type=str,
                        default="parameters/demo/parameterfile_train.yaml",
                        help="Path to parameterfile")

    parser.add_argument("--seed", type=int,
                        default=None)
    args = parser.parse_args()
    train_function(args)

