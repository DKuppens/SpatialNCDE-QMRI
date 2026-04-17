import argparse
import yaml
import pickle
import numpy as np
import pandas as pd

from train_spatialNCDE import dict_to_default
from visualization.plotting import parametermaps_comparison, diff_maps, signal_and_curve, param_correlation, \
    metric_over_SNR, sequence_consistency, sequence_accuraccy_SNR, sequence_bins, sequence_scatter, parameter_density_scatter, \
    parameter_residuals, sequence_boxplot, sequence_violinplot

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--parameterfile", type=str,
                        default="parameters/plotting/parametermaps/parametermaps.yml",
                        help="Path to plotting parameterfile")

    args = parser.parse_args()

    path_to_parameterfile = args.parameterfile

    with open(path_to_parameterfile) as f:
        params = yaml.load(f, Loader=yaml.Loader)

    params = dict_to_default(params)


    if params["plotting"]["parametermaps"]:
        maps_dict = dict()
        for model, path in params["plotting"]["parametermaps"]["models"].items():
            with open(path, "rb") as f:
                maps = pickle.load(f)
                maps_dict[model] = maps

        study = params["plotting"]["parametermaps"].pop("study")
        pid = params["plotting"]["parametermaps"].pop("pid")
        parametermaps_comparison(maps_dict, study, pid)

    if params["plotting"]["residuals"]:
        maps_dict = dict()
        for model, path in params["plotting"]["residuals"]["models"].items():
            with open(path, "rb") as f:
                maps = pickle.load(f)
                maps_dict[model] = maps

        study = params["plotting"]["residuals"].pop("study")
        pid = params["plotting"]["residuals"].pop("pid")
        diff_maps(maps_dict, study, pid)

    if params["plotting"]["curve"]:
        maps_dict = dict()
        for model, path in params["plotting"]["curve"]["models"].items():
            with open(path, "rb") as f:
                maps = pickle.load(f)
                maps_dict[model] = maps

        study = params["plotting"]["curve"].pop("study")
        pid = params["plotting"]["curve"].pop("pid")
        signal_and_curve(maps_dict, study, pid)

    if params["plotting"]["param_correlation"]:
        maps_dict = dict()
        for model, path in params["plotting"]["param_correlation"]["models"].items():
            with open(path, "rb") as f:
                maps = pickle.load(f)
                maps_dict[model] = maps

        study = params["plotting"]["param_correlation"].pop("study")
        pid = params["plotting"]["param_correlation"].pop("pid")
        param_correlation(maps_dict, study, pid)

    if params["plotting"]["param_density"]:
        maps_dict = dict()
        for model, path in params["plotting"]["param_density"]["models"].items():
            with open(path, "rb") as f:
                maps = pickle.load(f)
                maps_dict[model] = maps

        study = params["plotting"]["param_density"].pop("study")
        pid = params["plotting"]["param_density"].pop("pid")
        parameter_density_scatter(maps_dict, study, pid)

    if params["plotting"]["metric"]:
        results_dict = dict()
        for model, path in params["plotting"]["metric"]["models"].items():
            with open(path, "rb") as f:
                results = pickle.load(f)
                results_dict[model] = results

        study = params["plotting"]["metric"].pop("study")
        pid = params["plotting"]["metric"].pop("pid")
        metric_over_SNR(results_dict, study, pid)

    if params["plotting"]["sequence_consistency"]:
        maps_dict = dict()
        for model, path in params["plotting"]["sequence_consistency"]["models"].items():
            with open(path, "rb") as f:
                maps = pickle.load(f)
                maps_dict[model] = maps

        study = params["plotting"]["sequence_consistency"].pop("study")
        pid = params["plotting"]["sequence_consistency"].pop("pid")
        sequence_consistency(maps_dict, study, pid)

    if params["plotting"]["sequence_metric"]:
        results_dict = dict()
        for model, paths in params["plotting"]["sequence_metric"]["models"].items():
            if type(paths) == str:
                with open(paths, "rb") as f:
                    results = pickle.load(f)
                    results_dict[model] = results
            else:
                results_dict[model] = []
                for path in paths:
                    with open(path, "rb") as f:
                        results = pickle.load(f)
                        results_dict[model].append(results)

        study = params["plotting"]["sequence_metric"].pop("study")
        pid = params["plotting"]["sequence_metric"].pop("pid")
        metric = params["plotting"]["sequence_metric"].pop("metric")

        sequence_dict = dict()

        for model in results_dict:
            model_name = " ".join(model.split("_")[:-1])
            sequence = model.split("_")[-1]

            model_dict = results_dict[model]

            weighting = 1 / len(model_dict)

            for seed_results in model_dict:
                for SNR in seed_results[study][pid]:
                    if SNR not in sequence_dict:
                        sequence_dict[SNR] = dict()

                    SNR_dict = seed_results[study][pid][SNR]

                    for param in SNR_dict:
                        if param not in sequence_dict[SNR]:
                            sequence_dict[SNR][param] = dict()

                        if model_name not in sequence_dict[SNR][param]:
                            sequence_dict[SNR][param][model_name] = [[0, 0, 0, 0], [0, 0, 0, 0]]

                        if sequence == "100":
                            idx = 0
                        if sequence == "75":
                            idx = 1
                        if sequence == "50":
                            idx = 2
                        if sequence == "25":
                            idx = 3

                        sequence_dict[SNR][param][model_name][0][idx] += weighting * np.mean(SNR_dict[param][metric])
                        sequence_dict[SNR][param][model_name][1][idx] += weighting * np.std(SNR_dict[param][metric])

        sequence_accuraccy_SNR(sequence_dict, study, pid)

    if params["plotting"]["sequence_bins"]:
        maps_dict = dict()
        for model, path in params["plotting"]["sequence_bins"]["models"].items():
            with open(path, "rb") as f:
                maps = pickle.load(f)
                maps_dict[model] = maps

        study = params["plotting"]["sequence_bins"].pop("study")
        pid = params["plotting"]["sequence_bins"].pop("pid")
        sequence_bins(maps_dict, study, pid)

    if params["plotting"]["sequence_scatter"]:
        maps_dict = dict()
        for model, path in params["plotting"]["sequence_scatter"]["models"].items():
            with open(path, "rb") as f:
                maps = pickle.load(f)
                maps_dict[model] = maps

        study = params["plotting"]["sequence_scatter"].pop("study")
        pid = params["plotting"]["sequence_scatter"].pop("pid")
        sequence_scatter(maps_dict, study, pid)

    if params["plotting"]["parameter_residuals"]:
        maps_dict = dict()
        for model, path in params["plotting"]["parameter_residuals"]["models"].items():
            with open(path, "rb") as f:
                maps = pickle.load(f)
                maps_dict[model] = maps

        study = params["plotting"]["parameter_residuals"].pop("study")
        pid = params["plotting"]["parameter_residuals"].pop("pid")
        parameter_residuals(maps_dict, study, pid)

    if params["plotting"]["sequence_boxplot"]:
        results_dict = dict()
        for model, paths in params["plotting"]["sequence_boxplot"]["models"].items():
            if type(paths) == str:
                with open(paths, "rb") as f:
                    results = pickle.load(f)
                    results_dict[model] = results
            else:
                results_dict[model] = []
                for path in paths:
                    with open(path, "rb") as f:
                        results = pickle.load(f)
                        results_dict[model].append(results)

        study = params["plotting"]["sequence_boxplot"].pop("study")
        pid = params["plotting"]["sequence_boxplot"].pop("pid")
        metric = params["plotting"]["sequence_boxplot"].pop("metric")

        new_dict = dict()

        for model in results_dict.keys():
            model_type = " ".join(model.split("_")[:-1])
            sequence = model.split("_")[-1]
            if model_type not in new_dict:
                new_dict[model_type] = dict()
            new_dict[model_type][sequence] = results_dict[model][0]['simulation']['P1']

        dfs = []
        for model, model_dict in new_dict.items():
            for sequence, sequence_dict in model_dict.items():
                for SNR, SNR_dict in sequence_dict.items():
                    for param, param_dict in SNR_dict.items():
                        df = pd.DataFrame.from_dict(param_dict)
                        df["parameter"] = param
                        df["SNR"] = SNR
                        df["sequence"] = sequence
                        df["model"] = model
                        dfs.append(df)

        df = pd.concat(dfs, ignore_index=True)
        sequence_boxplot(df, metric)

    if params["plotting"]["sequence_violinplot"]:
        results_dict = dict()
        for model, paths in params["plotting"]["sequence_violinplot"]["models"].items():
            if type(paths) == str:
                with open(paths, "rb") as f:
                    results = pickle.load(f)
                    results_dict[model] = results
            else:
                results_dict[model] = []
                for path in paths:
                    with open(path, "rb") as f:
                        results = pickle.load(f)
                        results_dict[model].append(results)

        study = params["plotting"]["sequence_violinplot"].pop("study")
        pid = params["plotting"]["sequence_violinplot"].pop("pid")
        metric = params["plotting"]["sequence_violinplot"].pop("metric")

        new_dict = dict()

        for model in results_dict.keys():
            model_type = " ".join(model.split("_")[:-1])
            sequence = model.split("_")[-1]
            if model_type not in new_dict:
                new_dict[model_type] = dict()
            new_dict[model_type][sequence] = results_dict[model][0]['simulation']['P1']

        dfs = []
        for model, model_dict in new_dict.items():
            for sequence, sequence_dict in model_dict.items():
                for SNR, SNR_dict in sequence_dict.items():
                    for param, param_dict in SNR_dict.items():
                        df = pd.DataFrame.from_dict(param_dict)
                        df["parameter"] = param
                        df["SNR"] = SNR
                        df["sequence"] = sequence
                        df["model"] = model
                        dfs.append(df)

        df = pd.concat(dfs, ignore_index=True)
        sequence_violinplot(df, metric)
