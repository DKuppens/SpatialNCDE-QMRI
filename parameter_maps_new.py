import argparse
import yaml
import torch
import os
import pickle

from train_spatialNCDE import dict_to_default, select_device, set_seed

from models.create_model import create_model

from utils.data_loading.load_data import load_train_data
from utils.data_processing.preprocess_data import preprocess_data
from utils.data_modification.modify_data import flatten_data_structure

from qmri.simulation.ivim_in_vivo_simulation import ivim_in_vivo_simulation

from visualization.tmp_vis import gen_map_tmp_in_vivo, gen_map_LSQ


def main(vis_params: dict) -> dict:

    device = select_device(vis_params["experiment"]["device"])

    if "home" not in vis_params["experiment"]['path_to_run']:
        root = os.getcwd() + "/"
    else:
        root = ""

    print("Loading Data")

    if vis_params["data"]["in_vivo_sim"]["train"]:
        data = ivim_in_vivo_simulation(vis_params, 0.01)
    else:
        data: dict = dict()
        data = load_train_data(data, vis_params)
        train_set, _, _ = flatten_data_structure(data)
        print("Finished Loading Data")

    print("Preprocessing Data")

    if vis_params["preprocessing"]:
        data = preprocess_data(data, vis_params["preprocessing"])
    print("Finished Preprocessing data")

    if not vis_params["experiment"]["LSQ"]:

        training_root_path = vis_params["experiment"]["path_to_run"]

        if training_root_path[-3:] == ".pt":
            training_root_path = training_root_path.rsplit("/", 1)[0]

        if training_root_path[-11:] == "checkpoints":
            training_root_path = training_root_path.rsplit("/", 1)[0]

        path_to_training_parameterfile = training_root_path + "/parameterfile.yml"

        with open(path_to_training_parameterfile) as f:
            training_params = yaml.load(f, Loader=yaml.Loader)

        training_params = dict_to_default(training_params)

        model = create_model(training_params, device)

        model_path = root + vis_params["experiment"]["path_to_run"]
        if not os.path.isfile(model_path):
            model_path = model_path + "/model.pt"

        print("Loading Model")

        if vis_params["experiment"]["base_model"]:
            model = torch.load(model_path)

        else:
            state_dict = torch.load(model_path, weights_only=False)

            if vis_params["experiment"]["tmp"]:
                state_dict["precursor.final_upconv.weight"] = state_dict["precursor.upconv3.weight"]
                state_dict["precursor.final_upconv.bias"] = state_dict["precursor.upconv3.bias"]

                _ = state_dict.pop("precursor.upconv3.weight")
                _ = state_dict.pop("precursor.upconv3.bias")

            if vis_params["experiment"]["tmp_unet"]:
                state_dict["layers.final_upconv.weight"] = state_dict["layers.upconv3.weight"]
                state_dict["layers.final_upconv.bias"] = state_dict["layers.upconv3.bias"]

                _ = state_dict.pop("layers.upconv3.weight")
                _ = state_dict.pop("layers.upconv3.bias")

            model.load_state_dict(state_dict)

        model.eval()

        maps = gen_map_tmp_in_vivo(
            model,
            data,
            vis_params,
            training_params,
            device
        )
    else:
        maps = gen_map_LSQ(
            data,
            vis_params
        )

    dir_path = vis_params["experiment"]["target_folder"]
    # if vis_params["experiment"]["save_path"] is not None:
    #     pass
    # else:
    #     dir_path = root + vis_params["experiment"]["target_folder"] + "parametermaps"

    path = os.path.join(dir_path, vis_params["experiment"]["save_name"])
    os.makedirs(dir_path, exist_ok=True)
    #os.makedirs(root + vis_params["experiment"]["path_to_run"] + "parametermaps", exist_ok=True)
    #with open(root + vis_params["experiment"]["path_to_run"] + "parametermaps/" + vis_params["experiment"]["save_name"], "wb") as f:

    # add protection for the case the program crashes while writing
    tmp = path[:-5] + "_tmp_.pckl"
    with open(tmp, "wb") as f:
        pickle.dump(maps, f)
    # atomic move
    os.replace(tmp, path)

    print(f"Saved Parameter Maps at {path}")
    return maps



if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument("--parameterfile", type=str,
                        default="parameters/demo/parameterfile_evaluate.yml",
                        help="Path to visualization parameter file")
    parser.add_argument("--pid", type=str, default=None,
                        help="")

    args = parser.parse_args()

    path_to_parameterfile = args.parameterfile

    print(f"Using parameterfile at: {path_to_parameterfile}")

    with open(path_to_parameterfile) as f:
        vis_params = yaml.load(f, Loader=yaml.Loader)

    vis_params = dict_to_default(vis_params)
    if args.pid is not None:
        vis_params["data"]["in_vivo"]["train"][0]["patient_ids"] = [args.pid]
        # Worked for LSQ fit for job array
        # vis_params["experiment"]["path_to_run"] = os.path.join(vis_params["experiment"]["path_to_run"][:-5], args.pid)
        # vis_params["experiment"]["save_path"] = vis_params["experiment"]["path_to_run"]
        vis_params["experiment"]["save_path"] = os.path.join(vis_params["experiment"]["target_folder"][:-5], args.pid)
        vis_params["experiment"]["target_folder"] = vis_params["experiment"]["save_path"]

    if vis_params["experiment"]["seed"] is not None:
        print(f"Using seed {vis_params['experiment']['seed']}")
        set_seed(vis_params["experiment"]["seed"])

    main(vis_params)