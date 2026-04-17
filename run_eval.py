import argparse
import yaml
import pickle
from tabulate import tabulate
import numpy as np
import torch

from pytorch_msssim import ssim, ms_ssim

import torch.nn.functional as F

def run_eval(maps, params, print_results=True, return_results=False):

    param_list: list = ["signal", "D", "Dp", "f", "S0"]

    metric_list: list = ["MSE", "RMSE", "MAE", "SSIM"]

    results: dict = dict()

    counter = 0

    for SNR in maps.keys():

        # Prep the dictionary in which to save the results
        results[SNR]: dict = dict()

        #print(f"{maps[SNR].keys()=}")

        for p_id, single_scan in maps[SNR].items():
            if p_id == "path":
                continue

            for param in param_list:
                # Make sure there is an entry for each parameter
                if param not in results[SNR].keys():
                    results[SNR][param]: dict = dict()

                for metric in metric_list:
                    # Make sure there is an entry for each metric
                    if metric not in results[SNR][param].keys():
                        results[SNR][param][metric]: list = []

                    if metric.lower() == "mse":
                        metric_func = F.mse_loss
                    elif metric.lower() == "mae":
                        metric_func = F.l1_loss
                    elif metric.lower() == "rmse":
                        metric_func = F.mse_loss
                    elif metric.lower() == "kl":
                        metric_func = F.kl_div
                    elif metric.lower() == "ssim":
                        metric_func = ssim
                    elif metric.lower() == "msssim":
                        metric_func = ms_ssim
                    else:
                        raise NotImplementedError

                    target = single_scan[f"{param}_gt"] if param != "signal" else single_scan["signals"]
                    pred = single_scan[param].unsqueeze(0) if param != "signal" else single_scan["signal_pred"]


                    if params["experiment"]["normalize"]:
                        # Normalize target and predictions to range [0 , 1] for comparable metrics
                        target -= target.min()
                        target /= target.max()
                        pred -= pred.min()
                        pred /= pred.max()

                    if target.shape != pred.shape:
                        pred = pred.squeeze(1)

                    metric_score = metric_func(target, pred)

                    if metric.lower() == "rmse":
                        metric_score = torch.sqrt(metric_score)
                    results[SNR][param][metric].append(metric_score.detach())

    if print_results:
        for SNR in results.keys():
            headers: list = [SNR]

            data: list = []

            for param in results[SNR]:
                param_data: list = [param]
                for metric in results[SNR][param].keys():
                    if metric not in headers:
                        headers.append(metric)
                    rounded_mean = round(np.mean(results[SNR][param][metric]), 4)
                    rounded_std = round(np.std(results[SNR][param][metric]), 4)
                    pretty_results = f"{rounded_mean:.4f}" + u"\u00B1" + f"{rounded_std:.4f}"
                    param_data.append(pretty_results)
                data.append(param_data)

            table = tabulate(data, headers=headers, tablefmt="grid")

            print(table)

    if return_results:
        return results






def run_metric(maps):

    pass




if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--parameterfile",
        type=str,
        default="parameters/evaluation/simulation/evaluate_sim.yml",
        help="Path to parameterfile"
    )
    args = parser.parse_args()

    path_to_parameterfile = args.parameterfile

    print(f"Using parameterfile at: {path_to_parameterfile}")

    with open(path_to_parameterfile) as f:
        params = yaml.load(f, Loader=yaml.Loader)

    with open(params["experiment"]["path"], "rb") as f:
        maps = pickle.load(f)

    run_eval(maps, params)
