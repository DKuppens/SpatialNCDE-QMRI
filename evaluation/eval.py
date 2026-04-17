from tabulate import tabulate
import numpy as np
import torch

import torch.nn.functional as F
from typing import Union


def compute_metric(metric: str, single_scan: dict, param: str, params: dict, norm_min: float, norm_max:float) -> float:

    metric = metric.lower()

    # Determine the metric function to use
    if metric == "mse":
        metric_func = F.mse_loss
    elif metric == "mae":
        metric_func = F.l1_loss
    elif metric == "rmse":
        metric_func = F.mse_loss
    elif metric == "nrmse":
        metric_func = F.mse_loss
    elif metric == "bias":
        metric_func = lambda target, pred, reduction: (target - pred).mean()
    elif metric == "variance":
        metric_func = lambda target, pred, reduction: (target - pred).var()
    else:
        raise NotImplementedError

    # Get target and prediction from the dictionary
    target = single_scan[f"{param}_gt"] if param != "signal" else single_scan["signals"]
    pred = single_scan[param].unsqueeze(0) if param != "signal" else single_scan["signal_pred"]
    pred = pred.squeeze(1)
    # Determine the masking to use for evaluation
    if params['evaluation']["zero_mask"]:
        zero_mask = single_scan["signals"][0, ...][None, ...]
        mask = zero_mask
    elif params["evaluation"]["mask"]:
        mask = single_scan["valid_mask"]
    else:
        mask = torch.ones_like(target)

    metric_score = metric_func(target * mask, pred * mask, reduction="none")
    metric_score = metric_score.sum() / mask.sum()

    if metric == "rmse":
        metric_score = torch.sqrt(metric_score)
    elif metric == "nrmse":
        metric_score = torch.sqrt(metric_score)/(norm_max - norm_min)
    return metric_score.detach().item()


def run_eval(maps: dict, params: dict) -> Union[dict, None]:

    param_list: list = params["evaluation"]["parameters"]
    metric_list: list = params["evaluation"]["metrics"]

    print_results: bool = params["evaluation"]["print_results"]
    return_results: bool = params["evaluation"]["return_results"]

    bounds = params["qmri_fit"]["parameter_ranges"]
    results: dict = dict()

    for study in maps.keys():

        # Prep the dictionary in which to save the results
        results[study]: dict = dict()

        for p_id, single_scan in maps[study].items():
            if p_id == "path":
                continue

            for param in param_list:
                # Make sure there is an entry for each parameter
                if param not in results[study].keys():
                    results[study][param]: dict = dict()

                for metric in metric_list:
                    # Make sure there is an entry for each metric
                    if metric not in results[study][param].keys():
                        results[study][param][metric]: list = []

                    metric_score = compute_metric(
                        metric,
                        single_scan,
                        param,
                        params,
                        bounds[param][0],
                        bounds[param][1]
                    )

                    results[study][param][metric].append(metric_score)

    if print_results:
        for study in results.keys():
            headers: list = [study]
            data: list = []
            for param in results[study]:
                param_data: list = [param]
                for metric in results[study][param].keys():
                    if metric not in headers:
                        headers.append(metric)
                    rounded_mean = round(np.mean(results[study][param][metric]), 4)
                    rounded_std = round(np.std(results[study][param][metric]), 4)
                    pretty_results = f"{rounded_mean:.4f}" + u"\u00B1" + f"{rounded_std:.4f}"
                    param_data.append(pretty_results)
                data.append(param_data)

            table = tabulate(data, headers=headers, tablefmt="grid")

            print(table)

    if return_results:
        return results

    return None
