import matplotlib.pyplot as plt
import matplotlib.ticker as tkr
import matplotlib.patheffects as pe
import numpy as np
import seaborn as sns
from matplotlib.widgets import Slider
import matplotlib
from tabulate import tabulate
from mpl_toolkits.axes_grid1 import AxesGrid


def get_curve(x, D, Dp, f, S0):
    return S0 * (f * np.exp(-x * Dp) + (1 - f) * np.exp(-x * D))

def signal_and_curve(maps_dict, study, pid):
    def on_click(event):
        if event.inaxes == axs[0]:
            x = int(event.xdata)
            y = int(event.ydata)

            axs[1].clear()
            axs[1].scatter(bvals, data[:, y, x, slider.val], color="black", label="Signal", alpha=0.5, s=8, marker="x")
            axs[1].plot(bvals_curve.squeeze(), max_curve, color="black", label="Bound", alpha=0.5)
            axs[1].plot(bvals_curve.squeeze(), min_curve, color="black", label="Bound", alpha=0.5)

            for model, model_maps in maps_dict.items():
                D = model_maps[study][pid]["D"].numpy()[y, x, slider.val]#.squeeze()[y, x, slider.val]
                Dp = model_maps[study][pid]["Dp"].numpy()[y, x, slider.val]#.squeeze()[y, x, slider.val]
                f = model_maps[study][pid]["f"].numpy()[y, x, slider.val]#.squeeze()[y, x, slider.val]
                S0 = model_maps[study][pid]["S0"].numpy()[y, x, slider.val]#.squeeze()[y, x, slider.val]

                curve = get_curve(bvals_curve, D, Dp, f, S0)
                axs[1].plot(bvals_curve.squeeze(), curve.squeeze(), label=model.replace("_", " "))

            if "D_gt" in model_maps[study][pid].keys():
                D_gt = model_maps[study][pid]["D_gt"].numpy().squeeze(0)[y, x, slider.val]
                f_gt = model_maps[study][pid]["f_gt"].numpy().squeeze(0)[y, x, slider.val]
                Dp_gt = model_maps[study][pid]["Dp_gt"].numpy().squeeze(0)[y, x, slider.val]
                S0_gt = model_maps[study][pid]["S0_gt"].numpy().squeeze(0)[y, x, slider.val]

                gt_curve = get_curve(bvals_curve, D_gt, Dp_gt, f_gt, S0_gt).squeeze()

                axs[1].plot(bvals_curve.squeeze(), gt_curve, label="Noiseless")

            asp = np.diff(axs[1].get_xlim())[0] / np.diff(axs[1].get_ylim())[0]
            axs[1].set_aspect(asp)
            axs[1].set_title(f"IVIM-curve at {x, y, slider.val}")
            axs[1].legend()
            fig.canvas.draw()

    def update(slice_idx):
        slice_idx = slider.val
        axs[0].clear()
        axs[0].imshow(data[1, ..., int(slice_idx)])
        axs[0].grid(False)
        axs[0].set_title(f"Signal slice {slice_idx}")
        axs[0].set_xticks([])
        axs[0].set_yticks([])
        fig.canvas.draw()

    #curves = get_curves(bvals, maps_dict, study, pid)

    for _, model_maps in maps_dict.items():
        data = model_maps[study][pid]["signals"].numpy()
        bvals = model_maps[study][pid]["xvals"].numpy().squeeze() * 100
        break

    bvals_curve = np.linspace(np.min(bvals), np.max(bvals), num=1000)[:, None, None, None]

    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    fig, axs = plt.subplots(1, 2, figsize=(10, 6))
    axs[0].imshow(data[1, :, :, 0])
    axs[0].grid(False)
    axs[0].set_xticks([])
    axs[0].set_yticks([])

    bounds = [(0.0003, 0.0035), (0.005, 0.1), (0, 0.75), (0.9, 1.1)]

    D_min, D_max = bounds[0][1], bounds[0][0]
    Dp_min, Dp_max = bounds[1][1], bounds[1][0]
    f_min, f_max = bounds[2][1], bounds[2][0]
    S0_min, S0_max = bounds[3][0], bounds[3][1]

    max_curve = get_curve(bvals_curve, D_max, Dp_max, f_max, S0_max).squeeze()
    min_curve = get_curve(bvals_curve, D_min, Dp_min, f_min, S0_min).squeeze()

    axs[1].scatter(bvals, data[:, 0, 0, 0], color="black", label="Signal", alpha=0.5, s=8, marker="x")
    axs[1].plot(bvals_curve.squeeze(), max_curve, color="black", label="Bound", alpha=0.5)
    axs[1].plot(bvals_curve.squeeze(), min_curve, color="black", label="Bound", alpha=0.5)

    for model, model_maps in maps_dict.items():
        D = model_maps[study][pid]["D"].numpy()[0, 0, 0]#.squeeze()[0, 0, 0]
        Dp = model_maps[study][pid]["Dp"].numpy()[0, 0, 0]#.squeeze()[0, 0, 0]
        f = model_maps[study][pid]["f"].numpy()[0, 0, 0]#.squeeze()[0, 0, 0]
        S0 = model_maps[study][pid]["S0"].numpy()[0, 0, 0]#.squeeze()[0, 0, 0]

        curve = get_curve(bvals_curve, D, Dp, f, S0)
        axs[1].plot(bvals_curve.squeeze(), curve.squeeze(), label=model.replace("_", " "))

    if "D_gt" in model_maps[study][pid].keys():
        D_gt = model_maps[study][pid]["D_gt"].numpy().squeeze(0)[0, 0, 0]
        f_gt = model_maps[study][pid]["f_gt"].numpy().squeeze(0)[0, 0, 0]
        Dp_gt = model_maps[study][pid]["Dp_gt"].numpy().squeeze(0)[0, 0, 0]
        S0_gt = model_maps[study][pid]["S0_gt"].numpy().squeeze(0)[0, 0, 0]

        gt_curve = get_curve(bvals_curve, D_gt, Dp_gt, f_gt, S0_gt).squeeze()

        axs[1].plot(bvals_curve.squeeze(), gt_curve, label="Noiseless")

    asp = np.diff(axs[1].get_xlim())[0] / np.diff(axs[1].get_ylim())[0]
    axs[1].set_aspect(asp)
    axs[1].set_title(f"IVIM-curve at {0, 0, 0}")
    axs[1].legend(fancybox=True, shadow=True)

    fig.tight_layout()
    fig.canvas.mpl_connect("button_press_event", on_click)


    slider = Slider(plt.axes((0.25, 0.1, 0.65, 0.03)), "slice", valmin=0, valmax=data.shape[-1] - 1, valinit=0,
                    valstep=1)
    slider.on_changed(update)

    plt.show()
    plt.draw()

def signal_and_mask(maps_dict, study, pid):

    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    models = list(maps_dict.keys())

    fig, axs = plt.subplots(1, 3)

    signal = maps_dict[models[0]][study][pid]["signals"].numpy().squeeze()
    signal_slice = signal[1, ..., 0]
    zero_mask = maps_dict[models[0]][study][pid]["zero_mask"].numpy().squeeze()
    zero_mask_slice = zero_mask[..., 0]
    curation_mask = maps_dict[models[0]][study][pid]["valid_mask"].numpy().squeeze()
    curation_mask_slice = curation_mask[..., 0]

    titles = ["Signal", r"$S(b=0)=0$ Mask", "Curation Mask"]

    imgs = [signal_slice, zero_mask_slice, curation_mask_slice]

    for i, ax in enumerate(axs):
        ax.imshow(imgs[i])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(titles[i])

    plt.show()

def diff_maps(maps_dict, study, pid):

    def update(val):
        for i in range(len(models)):
            model = models[i]

            signal = maps_dict[model][study][pid]["signals"].numpy()
            signal_slice = signal[bval_slider.val, ..., slice_slider.val]
            signal_pred = maps_dict[model][study][pid]["signal_pred"].numpy()
            signal_pred *= (signal[0, ...] > 0)
            signal_pred_slice = signal_pred[bval_slider.val, ..., slice_slider.val]
            diff = np.sqrt(np.abs(signal_slice - signal_pred_slice)**2)

            imgs = [signal_slice, signal_pred_slice, diff]
            vmins = [signal_slice.min(), signal_slice.min(), diff.min()]
            vmaxs = [signal_slice.max(), signal_slice.max(), diff.max()]

            if "D_gt" in maps_dict[model][study][pid].keys():
                imgs = [gt_signal[bval_slider.val, ..., slice_slider.val]] + imgs
                vmins = [gt_signal[bval_slider.val, ..., slice_slider.val].min()] + vmins
                vmaxs = [gt_signal[bval_slider.val, ..., slice_slider.val].max()] + vmaxs

            try:
                for j, img in enumerate(imgs):
                    im = axs[i, j].images
                    cb = im[-1].colorbar
                    cb.remove()
                    axs[i, j].clear()
                    im = axs[i, j].imshow(img, vmin=vmins[j], vmax=vmaxs[j])
                    axs[i, j].set_xticks([])
                    axs[i, j].set_yticks([])
                    axs[i, j].grid(False)
                    axs[i, j].set_title(model.replace("_", " ") + " " + titles[j])
                    fig.colorbar(im, ax=axs[i, j], fraction=0.046, pad=0.04)
                    fig.canvas.draw()
            except IndexError:
                for j, img in enumerate(imgs):
                    im = axs[j].images
                    cb = im[-1].colorbar
                    cb.remove()
                    axs[j].clear()
                    im = axs[j].imshow(img, vmin=vmins[j], vmax=vmaxs[j])
                    axs[j].set_xticks([])
                    axs[j].set_yticks([])
                    axs[j].grid(False)
                    axs[j].set_title(model.replace("_", " ") + " " + titles[j])
                    fig.colorbar(im, ax=axs[j], fraction=0.046, pad=0.04)
                    fig.canvas.draw()

    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    models = list(maps_dict.keys())

    titles = ["Signal", "Signal Prediction", "Diff"]

    # If plotting simulated data, we want to be able to show noiseless data
    if "D_gt" in maps_dict[models[0]][study][pid].keys():
        fig, axs = plt.subplots(len(models), 4)

        gt_signal = maps_dict[models[0]][study][pid]["noiseless_signals"]
        titles = ["Noiseless Signal"] + titles

    else:
        fig, axs = plt.subplots(len(models), 3)

    cbars = []

    for i in range(len(models)):
        cbars_model = []
        model = models[i]

        signal = maps_dict[model][study][pid]["signals"].numpy()
        mask = maps_dict[model][study][pid]["valid_mask"].numpy()
        signal_slice = signal[1, ..., 0]
        signal_pred = maps_dict[model][study][pid]["signal_pred"].numpy()
        signal_pred *= (signal[0, ...] > 0)
        signal_pred_slice = signal_pred[1, ..., 0]
        diff = np.abs(signal_slice - signal_pred_slice)

        total_diff = np.abs(signal - signal_pred)
        print(f"{model} mean residuals = {(total_diff * mask).sum()/(mask.sum() * total_diff.shape[0])}")

        imgs = [signal_slice, signal_pred_slice, diff]
        vmins = [signal_slice.min(), signal_slice.min(), diff.min()]
        vmaxs = [signal_slice.max(), signal_slice.max(), diff.max()]

        if "D_gt" in maps_dict[model][study][pid].keys():
            imgs = [gt_signal[1, ..., 0]] + imgs
            vmins = [gt_signal[1, ..., 0].min()] + vmins
            vmaxs = [gt_signal[1, ..., 0].max()] + vmaxs
            gt_diff = np.abs(gt_signal - signal_pred)
            print(f"{model} mean residuals on gt = {(gt_diff * mask).sum()/(mask.sum() * gt_diff.shape[0])}")

        try:
            for j, img in enumerate(imgs):
                im = axs[i, j].imshow(img, vmin=vmins[j], vmax=vmaxs[j])
                axs[i, j].set_xticks([])
                axs[i, j].set_yticks([])
                axs[i, j].grid(False)
                axs[i, j].set_title(model.replace("_", " ") + " " + titles[j])
                cbars_model.append(fig.colorbar(im, ax=axs[i, j], fraction=0.046, pad=0.04))

        except IndexError:
            for j, img in enumerate(imgs):
                im = axs[j].imshow(img, vmin=vmins[j], vmax=vmaxs[j])
                axs[j].set_xticks([])
                axs[j].set_yticks([])
                axs[j].grid(False)
                axs[j].set_title(model.replace("_", " ") + " " + titles[j])
                fig.colorbar(im, ax=axs[j], fraction=0.046, pad=0.04)

        cbars.append(cbars_model)

    bval_slider = Slider(
        plt.axes((0.25, 0.025, 0.65, 0.03)),
        "bval",
        valmin=0,
        valmax=signal.shape[0]-1,
        valinit=1,
        valstep=1
    )
    bval_slider.on_changed(update)
    slice_slider = Slider(
        plt.axes((0.25, 0.075, 0.65, 0.03)),
        "Slice",
        valmin=0,
        valmax=signal.shape[3] - 1,
        valinit=0,
        valstep=1
    )
    slice_slider.on_changed(update)

    plt.show()
    plt.draw()

def parametermaps_comparison(maps_dict, study, pid):

    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    parameters_titles = [r"$D$", r"$D^{*}$", r"$f$", r"$S0$"]
    parameters = ["D", "Dp", "f", "S0"]
    bounds = [(0.0003, 0.0035), (0.005, 0.1), (0, 0.75), (0.9, 1.1)]
    ticks = [
        [0.0005, 0.0015, 0.0025, 0.0035],
        [0.0075, 0.025, 0.05, 0.075, 0.1],
        [0, 0.25, 0.5, 0.75]
    ]
    models = list(maps_dict.keys())

    if "simulation" in study:
        n_columns = len(models) + 1
    else:
        n_columns = len(models)

    fig = plt.figure(figsize=(n_columns * 4, 12))

    grid = AxesGrid(
        fig,  111,
        nrows_ncols=(3, n_columns),
        axes_pad=0.10,
        share_all=True,
        label_mode="L",
        cbar_location="right",
        cbar_mode="edge",
        cbar_pad=0.25,
        cbar_size="5%",
        direction="column"
    )

    for i in range(n_columns * 3):
        idx = int(np.floor(i/3))
        param_idx = i % 3

        title = parameters_titles[param_idx]
        param = parameters[param_idx]
        vmin, vmax = bounds[param_idx]

        if "simulation" in study:
            if not idx:
                model_title = "Ground Truth"
                param_title = title
                param+="_gt"
                model = models[idx]
            else:
                model = models[idx-1]
                model_title = model.replace("_", " ")
                param_title = title
            param_map = maps_dict[model][study][pid][param].squeeze(0)[:, :, 0]

        else:
            model = models[idx]
            model_title = model.replace("_", " ")
            param_title = title
            param_map = maps_dict[model][study][pid][param].squeeze(0)[:, :, 15] # 15

        param_map *= (maps_dict[model][study][pid]["signals"][0, ..., 0] > 0)
        im = grid[i].imshow(param_map, vmin=vmin, vmax=vmax)
        # im = grid[i].imshow(np.gradient(param_map, axis=1), vmin=vmin, vmax=vmax)
        # im = grid[i].imshow(np.abs(np.gradient(param_map, axis=0) + np.gradient(param_map, axis=1)))#, vmin=0, vmax=vmax-vmin)
        if i < 3:
            grid[i].set_ylabel(param_title, rotation=0, labelpad=10, size=16)
        if i % 3 == 0:
            grid[i].set_title(model_title, size=16)
        if i // 3 == 0:
            cb = grid.cbar_axes[i%3].colorbar(im)
            cb.set_ticks(ticks[i%3])
            cb.ax.set_yticklabels(cb.ax.get_yticklabels(), fontsize=14)

    grid.axes_llc.set_xticks([])
    grid.axes_llc.set_yticks([])
    # fig.tight_layout()

    plt.show()

def metric_over_SNR(results_dict, study, pid, metric="NRMSE", total_score=False):
    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"
    fig, axs = plt.subplots(1, 3)
    parameters_titles = [r"$D$", r"$D^{*}$", r"$f$", r"$S0$"]
    parameters = ["D", "Dp", "f", "S0"]

    printing_dict = dict()

    for i, ax in enumerate(axs.flatten()):

        param_idx = i % 4
        for model, model_results in results_dict.items():
            if model not in printing_dict:
                printing_dict[model] = dict()
            if parameters[param_idx] not in printing_dict[model]:
                printing_dict[model][parameters[param_idx]] = dict()
            SNR_scores = []
            SNR_vals = []
            SNR_stds = []
            for SNR, scores in model_results[study][pid].items():
                try:
                    SNR_score= np.mean(scores[parameters[param_idx]][metric])
                    SNR_std = np.std(scores[parameters[param_idx]][metric])
                except KeyError:
                    SNR_score = np.mean(scores[parameters[param_idx]]["RMSE"])
                    SNR_std = np.std(scores[parameters[param_idx]]["RMSE"])
                printing_dict[model][parameters[param_idx]][SNR] = scores[parameters[param_idx]][metric]
                SNR_vals.append(int(SNR.split("SNR")[-1]))
                SNR_scores.append(SNR_score)
                SNR_stds.append(SNR_std)
            SNR_scores = np.array(SNR_scores)
            SNR_stds = np.array(SNR_stds)
            if "Diff Seq" in model:
                if "IVIM" in model:
                    color = ivimnet_color
                elif "NCDE" in model:
                    color = spatial_ncde_color
                elif "UNet" in model:
                    color = unet_color
                elif "LSQ" in model:
                    color = LSQ_color
                ax.plot(SNR_vals, SNR_scores, marker="s", linestyle="dashed", color=color)
            else:
                ax.plot(SNR_vals, SNR_scores, marker="s", label=model.replace("_", " "))

                if model == "2D-UNet":
                    unet_color = ax.get_lines()[-1].get_color()
                elif model == "IVIMNet":
                    ivimnet_color = ax.get_lines()[-1].get_color()
                elif model == "2D-NCDE_Readout":
                    spatial_ncde_color = ax.get_lines()[-1].get_color()
                elif model == "1D-NCDE":
                    ncde_color = ax.get_lines()[-1].get_color()
                elif model == "LSQ":
                    LSQ_color = ax.get_lines()[-1].get_color()

            ax.set_title(parameters_titles[param_idx], size=16)
            ax.set_xlabel("SNR", size=16)
            ax.set_ylabel(metric, size=16)
            ax.tick_params(axis="both", which="major", labelsize=16)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", fancybox=True, shadow=True, ncol=6, prop={"size": 14})

    data = []
    for model, model_results in printing_dict.items():
        headers = ["model", "param"]
        data.append([model, "", "", "", "", "", ""])
        for param, param_results in model_results.items():
            param_data = ["", param]
            means = []
            for SNR, SNR_results in param_results.items():
                if SNR not in headers:
                    headers.append(SNR)
                mean = np.mean(np.mean(SNR_results))
                means.append(mean)
                rounded_mean = round(mean, 4)
                rounded_std = round(np.std(SNR_results), 4)

                pretty_results = f"{rounded_mean:.4f}" + u"\u00B1" + f"{rounded_std:.4f}"
                param_data.append(pretty_results)
            if "Avg." not in headers:
                headers.append("Avg.")
            avg_mean = round(np.mean(means), 4)
            avg_std = round(np.std(means), 4)
            pretty_avg = f"{avg_mean:.4f}" + u"\u00B1" + f"{avg_std:.4f}"
            param_data.append(pretty_avg)
            data.append(param_data)
        data.append(["" for _ in headers])

    table = tabulate(data, headers=headers, tablefmt="fancygrid") #"latex_raw")
    print(table)

    plt.show()

def in_vivo_sim_curve(data_dict, study, pid):
    def on_click(event):
        # Only handle click if it is in the right plot
        if event.inaxes == axs[0]:
            # Get x and y coordinate of click
            x = int(event.xdata)
            y = int(event.ydata)

            # Plot scan again, with marker of location
            slice_idx = 0
            axs[0].clear()
            axs[0].imshow(scan[1, :, :, int(slice_idx)] * zero_mask[0, ..., int(slice_idx)])
            axs[0].grid(False)
            axs[0].set_title(f"Signal", fontsize=20)
            axs[0].set_xticks([])
            axs[0].set_yticks([])
            axs[0].scatter(x, y, marker="x", color="black")

            # Clear curve and plot it for the new coordinates
            axs[1].clear()
            gt_curve = get_curve(
                bvals_curve,
                D_gt[0, x, y, 0],
                Dp_gt[0, x, y,0],
                f_gt[0, x, y, 0],
                S0_gt[0, x, y, 0]
            )
            axs[1].plot(bvals_curve.squeeze(), gt_curve.squeeze(), label="Ground Truth Curve", color="black")
            axs[1].scatter(bvals, scan[:, x, y, 0], marker="x", color="black", label="Ground Truth Measurements")

            for i, (SNR, subject) in enumerate(data_dict.items()):
                signal = subject[0]["signals"].numpy()[:, x, y, 0]
                axs[1].scatter(bvals, signal, label=titles[-i], marker="x")

            asp = np.diff(axs[1].get_xlim())[0] / np.diff(axs[1].get_ylim())[0]
            axs[1].set_aspect(asp)
            axs[1].set_title(f"IVIM-curve and Noisy Acquisitions", fontsize=20)
            axs[1].legend(fancybox=True, shadow=True, prop={"size": 14})

            axs[1].set_ylabel("S(b)", fontsize=20)
            axs[1].set_xlabel("b-value", fontsize=20)
            axs[1].tick_params(axis="x", labelsize=18)
            axs[1].tick_params(axis="y", labelsize=18)

            fig.canvas.draw()

    titles = ["SNR Range [40, 50]", "SNR Range [40, 30]", "SNR Range [20, 30]", "SNR Range [10, 20]",
              "SNR Range [5, 10]"]

    for SNR_scan, subject in data_dict.items():
        D_gt = subject[0]['D_image'].numpy()
        Dp_gt = subject[0]['Dp_image'].numpy()
        f_gt = subject[0]['f_image'].numpy()
        S0_gt = subject[0]['S0_image'].numpy()
        bvals = subject[0]["xvals"].numpy().squeeze() * 100
        zero_mask = subject[0]["zero_mask"].numpy()
        break

    bvals_curve = np.linspace(np.min(bvals), np.max(bvals), num=1000)[:, None, None, None]

    scan = get_curve(bvals[:, None, None, None], D_gt, Dp_gt, f_gt, S0_gt)

    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    fig, axs = plt.subplots(1, 2, figsize=(10, 6))
    axs[0].imshow(scan[1, :, :, 0] * zero_mask[0, ..., 0])
    axs[0].set_title(f"Signal", fontsize=20)
    axs[0].grid(False)
    axs[0].set_xticks([])
    axs[0].set_yticks([])

    gt_curve = get_curve(
        bvals_curve,
        D_gt[0, 0, 0, 0],
        Dp_gt[0, 0, 0, 0],
        f_gt[0, 0, 0, 0],
        S0_gt[0, 0, 0, 0]
    )

    axs[1].plot(bvals_curve.squeeze(), gt_curve.squeeze(), label="Ground Truth Curve", color="black")
    axs[1].scatter(bvals, scan[:, 0, 0, 0], marker="x", color="black", label="Ground Truth Measurements")
    axs[1].set_ylim([0, 1.2])

    for SNR, subject in data_dict.items():
        signal = subject[0]["signals"].numpy()[:, 0, 0, 0]
        axs[1].scatter(bvals, signal)

    asp = np.diff(axs[1].get_xlim())[0] / np.diff(axs[1].get_ylim())[0]
    axs[1].set_aspect(asp)
    axs[1].set_title(f"IVIM-curve and Noisy Acquisitions", fontsize=20)
    axs[1].legend(fancybox=True, shadow=True, prop={"size": 14})

    axs[1].set_ylabel("S(b)", fontsize=20)
    axs[1].set_xlabel("b-value", fontsize=20)
    axs[1].tick_params(axis="x", labelsize=18)
    axs[1].tick_params(axis="y", labelsize=18)

    fig.tight_layout()
    fig.canvas.mpl_connect("button_press_event", on_click)

    plt.show()
    plt.draw()

def in_vivo_sim_SNR_comparison(data_dict, study, pid):
    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    fig, axs = plt.subplots(2, 3)

    for SNR_scan, subject in data_dict.items():
        D_gt = subject[0]['D_image'].numpy()
        Dp_gt = subject[0]['Dp_image'].numpy()
        f_gt = subject[0]['f_image'].numpy()
        S0_gt = subject[0]['S0_image'].numpy()
        bvals = subject[0]["xvals"].numpy().squeeze() * 100
        zero_mask = subject[0]["zero_mask"].numpy()
        break

    scan = get_curve(bvals[:, None, None, None], D_gt, Dp_gt, f_gt, S0_gt)

    axs.flatten()[0].imshow(scan[1, ..., 0] * zero_mask[0, ..., 0], vmin=0, vmax=1.5)
    axs.flatten()[0].set_title(f"Signal", fontsize=20)
    axs.flatten()[0].grid(False)
    axs.flatten()[0].set_xticks([])
    axs.flatten()[0].set_yticks([])

    titles = ["SNR Range [40, 50]", "SNR Range [40, 30]", "SNR Range [20, 30]", "SNR Range [10, 20]", "SNR Range [5, 10]"][::-1]

    for i, (SNR, subject) in enumerate(data_dict.items()):
        axs.flatten()[-(i+1)].imshow(subject[0]["signals"].numpy()[1, ..., 0], vmin=0, vmax=1.5)
        axs.flatten()[-(i+1)].grid(False)
        axs.flatten()[-(i + 1)].set_xticks([])
        axs.flatten()[-(i + 1)].set_yticks([])
        axs.flatten()[-(i + 1)].set_title(titles[i], fontsize=20)

    plt.show()

def show_in_vivo_scan(data_dict, study, pid, slice=15):
    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    fig, axs = plt.subplots(1, 3)

    for _, subject in data_dict.items():
        scan = subject[study][pid]["signals"].numpy()
        bvals = subject[study][pid]["xvals"].numpy().squeeze()
        break

    for i, ax in enumerate(axs):
        if i == 0:
            bval_idx = 1
        elif i == 1:
            bval_idx = 8
        else:
            bval_idx = -1

        ax.imshow(scan[bval_idx, ..., slice])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"$S(b = {round(bvals[bval_idx]*100, 1)})$", fontsize=20)

    plt.show()

def param_correlation(data_dict, study, pid, save=False):
    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    fig, axs = plt.subplots(len(list(data_dict.keys())) + 1,3)

    for i, (model, scans) in enumerate(data_dict.items()):
        valid_mask = scans[study][pid]["valid_mask"].data.numpy().squeeze()
        if valid_mask.shape[0] != valid_mask.shape[1]:
            valid_mask = valid_mask[0, ...].squeeze()

        if len(valid_mask.shape) == 2:
            xs, ys = np.where(valid_mask == 1)
            x_idxs = np.random.choice(np.arange(len(xs)), size=[48 * 48])
            y_idxs = np.random.choice(np.arange(len(ys)), size=[48 * 48])

            D = scans[study][pid]["D"].data.numpy().squeeze()[xs[x_idxs], ys[y_idxs]]
            Dp = scans[study][pid]["Dp"].data.numpy().squeeze()[xs[x_idxs], ys[y_idxs]]
            f = scans[study][pid]["f"].data.numpy().squeeze()[xs[x_idxs], ys[y_idxs]]
        else:
            xs, ys, zs = np.where(valid_mask == 1)
            x_idxs = np.random.choice(np.arange(len(xs)), size=[48 * 48])
            y_idxs = np.random.choice(np.arange(len(ys)), size=[48 * 48])
            z_idxs = np.random.choice(np.arange(len(zs)), size=[48 * 48])

            D = scans[study][pid]["D"].data.numpy().squeeze()[xs[x_idxs], ys[y_idxs], zs[z_idxs]]
            Dp = scans[study][pid]["Dp"].data.numpy().squeeze()[xs[x_idxs], ys[y_idxs], zs[z_idxs]]
            f = scans[study][pid]["f"].data.numpy().squeeze()[xs[x_idxs], ys[y_idxs], zs[z_idxs]]

        f = f[np.nonzero(D)]
        Dp = Dp[np.nonzero(D)]
        D = D[np.nonzero(D)]

        gt = False

        if "D_gt" in scans[study][pid].keys():
            gt = True
            if len(valid_mask.shape) == 2:
                D_gt = scans[study][pid]["D_gt"].data.numpy().squeeze()[xs[x_idxs], ys[y_idxs]]
                Dp_gt = scans[study][pid]["Dp_gt"].data.numpy().squeeze()[xs[x_idxs], ys[y_idxs]]
                f_gt = scans[study][pid]["f_gt"].data.numpy().squeeze()[xs[x_idxs], ys[y_idxs]]
            else:
                D_gt = scans[study][pid]["D_gt"].data.numpy().squeeze()[xs[x_idxs], ys[y_idxs], zs[z_idxs]]
                Dp_gt = scans[study][pid]["Dp_gt"].data.numpy().squeeze()[xs[x_idxs], ys[y_idxs], zs[z_idxs]]
                f_gt = scans[study][pid]["f_gt"].data.numpy().squeeze()[xs[x_idxs], ys[y_idxs], zs[z_idxs]]

            f_gt = f_gt[np.nonzero(D_gt)]
            Dp_gt = Dp_gt[np.nonzero(D_gt)]
            D_gt = D_gt[np.nonzero(D_gt)]
            comparisons_gt = [(D_gt, Dp_gt), (D_gt, f_gt), (Dp_gt, f_gt)]

        comparisons = [(D, Dp), (D, f), (Dp, f)]
        axis_labels = [(r"$D$", r"$D^{*}$"), (r"$D$", r"$f$"), (r"$D^{*}$", r"$f$")]

        if model == "LSQ":
            color = u"#4c72b0"
        elif model == "1D-NCDE":
            color = u"#55a868"
        elif model == "2D-NCDE Readout":
            color = u"#c44e52"
        else:
            color = u"#c44e52"

        for j, (first_param, second_param) in enumerate(comparisons):
            axs[i, j].scatter(first_param, second_param, alpha=0.3, s=3, color=color)
            if gt:
                axs[i, j].scatter(comparisons_gt[j][0], comparisons_gt[j][1], alpha=0.1, s=3, color="black")
            axs[i, j].set_xlabel(axis_labels[j][0], loc="right", size=16)
            axs[i, j].set_ylabel(axis_labels[j][1], rotation=0, loc="top", size=16)
            axs[i, j].set_title(model, size=16)
            if j ==0:
                if i == 0:

                    line_dict = {
                        "zorder": 10,
                        "linestyle": "solid",
                        "path_effects": [pe.Stroke(linewidth=3, foreground=u"#eaeaf2"), pe.Normal()]
                    }
                    if gt:
                        D_bins = np.histogram(D_gt, bins=20)[1]
                        Dp_bins = np.histogram(Dp_gt, bins=20)[1]
                        f_bins = np.histogram(f_gt, bins=20)[1]
                        sns.histplot(D_gt, bins=D_bins, color=u"#dd8452", ax=axs[-1][0], kde=True, alpha=1, line_kws=line_dict, label="Ground Truth")
                        sns.histplot(Dp_gt, bins=Dp_bins, color=u"#dd8452", ax=axs[-1][1], kde=True, alpha=1, line_kws=line_dict, label="Ground Truth")
                        sns.histplot(f_gt, bins=f_bins, color=u"#dd8452", ax=axs[-1][2], kde=True, alpha=1, line_kws=line_dict, label="Ground Truth")
                    else:
                        D_bins = np.histogram(D, bins=20)[1]
                        Dp_bins = np.histogram(Dp, bins=20)[1]
                        f_bins = np.histogram(f, bins=20)[1]

                sns.histplot(D, bins=D_bins, color=color, ax=axs[-1][0], kde=True, alpha=1, line_kws=line_dict, label=model)
                sns.histplot(Dp, bins=Dp_bins, color=color, ax=axs[-1][1], kde=True, alpha=1, line_kws=line_dict, label=model)
                sns.histplot(f, bins=f_bins, color=color, ax=axs[-1][2], kde=True, alpha=1, line_kws=line_dict, label=model)
    # Sort histogram bars by length, so shortest are at the front
    for i in range(3):
        for bars in zip(*axs[-1][i].containers):
            order = np.argsort([b.get_height() for b in bars])
            for bar, bar_order, in zip(bars, order):
                bar.set_zorder(2 + len(data_dict.keys()) + 1 - bar_order)

    axs[-1][0].set_title("Distribution  $D$", size=16)
    axs[-1][0].set_ylabel("")
    axs[-1][0].set_yticklabels([])
    axs[-1][1].set_title("Distribution  $D^{*}$", size=16)
    axs[-1][1].set_ylabel("")
    axs[-1][1].set_yticklabels([])
    axs[-1][2].set_title("Distribution  $f$", size=16)
    axs[-1][2].set_ylabel("")
    axs[-1][2].set_yticklabels([])
    plt.subplots_adjust(hspace=0.5)
    handles, labels = axs[-1][0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="outside lower center", fancybox=True, shadow=True, ncol=4, prop={"size": 14})

    if not save:
        plt.show()
    else:
        plt.savefig(save)
        plt.close()

def plot_sp(scan, bval, rotation, slice, parametermaps, mask_preds, slice_dim, patient_id):
    signals = parametermaps[scan][patient_id]["signals"]
    preds = parametermaps[scan][patient_id]["signal_pred"]
    bvals = np.around(parametermaps[scan][patient_id]["xvals"].numpy(), decimals=3)
    bval = np.where(bvals == bval)[0]
    mask = parametermaps[scan][patient_id]["valid_mask"]

    if slice_dim == 0:
        signal_slice = signals[bval, slice, :, :].squeeze()
        pred_slice = preds[bval, slice, :, :].squeeze()
        mask = mask[0, slice, :, :].squeeze()
    elif slice_dim == 1:
        signal_slice = signals[bval, :, slice, :].squeeze()
        pred_slice = preds[bval, :, slice, :].squeeze()
        mask = mask[0, :, slice, :].squeeze()
    else:
        signal_slice = signals[bval, :, :, slice].squeeze()
        pred_slice = preds[bval, :, :, slice].squeeze()
        mask = mask[0, :, :, slice].squeeze()

    signal_slice = np.rot90(signal_slice, k=rotation)
    pred_slice = np.rot90(pred_slice, k=rotation)
    mask = np.rot90(mask, k=rotation)

    diff = np.abs(signal_slice - pred_slice)

    vmin = np.min([np.min(signal_slice), np.min(pred_slice), np.min(diff)])
    vmax = np.max([np.max(signal_slice), np.max(pred_slice), np.max(diff)])

    if mask_preds:
        pred_slice *= mask
        diff *= mask

    imgs = [signal_slice, pred_slice, diff]
    titles = ["Original Signal", "Prediction", "Diff"]

    fig, axs = plt.subplots(1, 3, figsize=(12, 16))
    for ax, img, title in enumerate(zip(axs.flatten(), imgs, titles)):
        tmp = ax.imshow(img, vmin=vmin, vmax=vmax, cmap="viridis")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)

    cbar_ax = fig.add_axes([0.95, 0.4, 0.04, 0.2])
    plt.colorbar(tmp, cax=cbar_ax)

    plt.show()

def plot_parametermaps(scan, rotation, slice, parametermaps, mask_preds, slice_dim, patient_id):

    mask = parametermaps[scan][patient_id]["valid_mask"][0, :, :, :]
    D_map = parametermaps[scan][patient_id]["D"]
    Dp_map = parametermaps[scan][patient_id]["Dp"]
    f_map = parametermaps[scan][patient_id]["f"]
    S0_map = parametermaps[scan][patient_id]["S0"]

    pre_imgs = [D_map, Dp_map, f_map, S0_map]
    imgs = []

    if mask_preds:
        if slice_dim == 0:
            mask = mask[slice, :, :].squeeze()
        elif slice_dim == 1:
            mask = mask[:, slice, :].squeeze()
        else:
            mask = mask[:, :, slice].squeeze()

        mask = np.rot90(mask, k=rotation)

    for img in pre_imgs:
        if slice_dim == 0:
            img = img[slice, :, :].squeeze()
        elif slice_dim == 1:
            img = img[:, slice, :].squeeze()
        else:
            img = img[:, :, slice].squeeze()

        img = np.rot90(img, k=rotation)

        if mask_preds:
            img *= mask

        imgs.append(img)

    fig, axs = plt.subplots(1, 4, figsize=(12, 16))

    titles = [ "D", "Dp", "f", "S0"]

    for ax, map, title in zip(axs.flatten(), imgs, titles):
        tmp_ax = ax.imshow(map, cmap="viridis")

        cbar = plt.colorbar(tmp_ax, ax=ax,fraction=0.046, pad=0.04, location="bottom", format=tkr.FormatStrFormatter("%.2g"))#orientation="horizontal")
        cbar.ax.tick_params(labelsize=8)

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title)
    plt.show()

def parameter_residuals(data_dict, study, pid):
    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    parameters_titles = [r"$D$", r"$D^{*}$", r"$f$", r"$S0$"]
    parameters = ["D", "Dp", "f", "S0"]

    bounds = [(0.0003, 0.0035), (0.005, 0.1), (0, 0.75), (0.9, 1.1)]

    fig, axs = plt.subplots(4, 3)

    model = list(data_dict.keys())[0]

    for i, parameter in enumerate(parameters):
        gt = data_dict[model][study][pid][f"{parameter}_gt"].squeeze()
        pred = data_dict[model][study][pid][parameter].squeeze()

        gt_norm = (gt - bounds[i][0]) / (bounds[i][1] - bounds[i][0])
        pred_norm = (pred - bounds[i][0]) / (bounds[i][1] - bounds[i][0])

        res = gt_norm - pred_norm

        axs[i, 0].imshow(gt, vmin=bounds[i][0], vmax=bounds[i][1])
        axs[i, 1].imshow(pred, vmin=bounds[i][0], vmax=bounds[i][1])
        axs[i, 2].imshow(res, vmin=0, vmax=1)

        for j in range(3):
            axs[i, j].set_xticks([])
            axs[i, j].set_yticks([])
            axs[i, j].grid(False)

    plt.show()

def parameter_density_scatter(data_dict, study, pid_input):
    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    fig, axs = plt.subplots(len(list(data_dict.keys())), 4)

    for i, (model, scans) in enumerate(data_dict.items()):
        D_preds, D_gts = [], []
        Dp_preds, Dp_gts = [], []
        f_preds, f_gts = [], []
        S0_preds, S0_gts = [], []

        for pid in scans[study].keys():

            if (pid_input is not None) and pid != pid_input:
                continue

            D_preds.append(scans[study][pid]["D"].data.numpy().flatten())
            D_gts.append(scans[study][pid]["D_gt"].data.numpy().flatten())

            Dp_preds.append(scans[study][pid]["Dp"].data.numpy().flatten())
            Dp_gts.append(scans[study][pid]["Dp_gt"].data.numpy().flatten())

            f_preds.append(scans[study][pid]["f"].data.numpy().flatten())
            f_gts.append(scans[study][pid]["f_gt"].data.numpy().flatten())

            S0_preds.append(scans[study][pid]["S0"].data.numpy().flatten())
            S0_gts.append(scans[study][pid]["S0_gt"].data.numpy().flatten())

        D_preds = np.concat(D_preds)
        D_gts = np.concat(D_gts)

        Dp_preds = np.concat(Dp_preds)
        Dp_gts = np.concat(Dp_gts)

        f_preds = np.concat(f_preds)
        f_gts = np.concat(f_gts)

        S0_preds = np.concat(S0_preds)
        S0_gts = np.concat(S0_gts)

        comparisons = [(D_preds, D_gts), (Dp_preds, Dp_gts), (f_preds, f_gts), (S0_preds, S0_gts)]

        for j, (pred, gt) in enumerate(comparisons):
            if len(list(data_dict.keys())) > 1:
                axs[i, j].hist2d(pred, gt, bins=1000, cmap="viridis")
            else:
                axs[j].hist2d(pred, gt, bins=1000, cmap="viridis")
            # sns.jointplot(x=pred, y=gt, ax=axs[i, j])

    plt.show()

def curation_curves():
    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    fig, axs = plt.subplots(1,1)

    def get_curve(x, D, Dp, f, S0):
        return S0*(f*np.exp(-x*Dp) + (1-f)*np.exp(-x*D))

    bvals = np.linspace(0, 1200, num=1000)

    bounds = [(0.0003, 0.0035), (0.05, 0.1), (0, 0.6), (0.9, 1.1)]

    D_min, D_max = bounds[0][1], bounds[0][0]
    Dp_min, Dp_max = bounds[1][1], bounds[1][0]
    f_min, f_max = bounds[2][1], bounds[2][0]
    S0_min, S0_max = bounds[3][0], bounds[3][1]

    colors = ["skyblue", "coral", "mediumslateblue", "plum", "mediumseagreen", "palevioletred", "slategrey", "khaki"]

    factors = [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1]

    colors = plt.cm.plasma(factors)[::-1]

    for i, factor in enumerate(factors):
        min_bound = factor
        max_bound = 1 + (1 - factor)

        max_curve = get_curve(bvals, D_max * max_bound, Dp_max * max_bound, f_max * max_bound, S0_max).squeeze()
        min_curve = get_curve(bvals, D_min * min_bound, Dp_min * min_bound, f_min * min_bound, S0_min).squeeze()

        axs.plot(min_curve, color=colors[i], label=rf"$\lambda = {factor}$")
        axs.plot(max_curve, color=colors[i], label=rf"$\lambda = {factor}$")

    axs.set_ylabel("S(b)", fontsize=20)
    axs.set_xlabel("b-values", fontsize=20)
    axs.tick_params(axis="x", labelsize=18)
    axs.tick_params(axis="y", labelsize=18)


    fig.suptitle("IVIM Signal Curation Bounds", fontsize=20)

    handles, labels = axs.get_legend_handles_labels()
    unique = [(h, l) for i, (h, l) in enumerate(zip(handles, labels)) if l not in labels[:i]]
    axs.legend(
        *zip(*unique),
        fancybox=True,
        loc="upper center",
        ncol=4,
        shadow=True,
        bbox_to_anchor=(0.5, 1.06),
        prop={"size": 14}
    )
    #plt.legend()

    plt.show()

def sequence_consistency(data_dict, study, pid):

    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"
    fig, axs = plt.subplots(1, 3)
    parameter_titles = [r"$D$", r"$D^{*}$", r"$f$", r"$S0$", "Signal"]
    sequence_titles = [r"$100\%$", r"$75\%$", r"$50\%$", r"$25\%$"]
    parameters = ["D", "Dp", "f", "S0"]
    sequences = ["100", "75", "50", "25"]
    ranges = [(0.0003, 0.0035), (0.005, 0.1), (0, 0.75), (0.9, 1.1)]

    diff_dict = dict()
    for model, maps in data_dict.items():
        model_name = model.split("_")[0]
        sequence = model.split("_")[1]
        if model_name not in diff_dict:
            diff_dict[model_name] = dict()
        for parameter, param_range in zip(parameters, ranges):
            if parameter not in diff_dict[model_name]:
                diff_dict[model_name][parameter] = []
                diff_dict[model_name][f"{parameter}_gt"] = []

            # Load Data
            baseline = data_dict[f"{model_name}_100"][study][pid][parameter].numpy()
            data = data_dict[model][study][pid][parameter].numpy()
            gt = data_dict[model][study][pid][f"{parameter}_gt"].numpy()

            # Normalize
            baseline = (baseline - param_range[0]) / (param_range[1] - param_range[0])
            data = (data  - param_range[0]) / (param_range[1] - param_range[0])
            gt = (gt - param_range[0]) / (param_range[1] - param_range[0])

            # Compute differences
            diff_dict[model_name][parameter].append(np.mean(np.abs(data - baseline)))
            diff_dict[model_name][f"{parameter}_gt"].append(np.mean(np.abs(data - gt)))

    for i, (ax, parameter) in enumerate(zip(axs.flatten(), parameters)):
        for model, diffs in diff_dict.items():
            ax.plot(sequence_titles, diff_dict[model][parameter], "s-", label=model)
            # color = ax.get_lines()[-1].get_color()
            # ax.plot(sequence_titles, diff_dict[model][f"{parameter}_gt"], "s--", label=f"{model} Error", color=color)
        ax.set_title(parameter_titles[i])
    fig.suptitle("Avg. deviation from full sequence")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", fancybox=True, shadow=True, ncol=3)
    plt.show()

def sequence_violinplot(df, metric):
    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    fig, axs = plt.subplots(3, 5)

    parameters_titles = [r"$D$", r"$D^{*}$", r"$f$"]
    parameters = ["D", "Dp", "f"]
    sequence_titles = [r"$100\%$", r"$75\%$", r"$50\%$", r"$25\%$"]

    SNRs = ["SNR40", "SNR30", "SNR20", "SNR10", "SNR5"]

    for i, param in enumerate(parameters):
        param_df = df[df['parameter'] == param]
        for j, SNR in enumerate(SNRs):
            SNR_df = param_df[param_df["SNR"] == SNR]
            sns.violinplot(
                data=SNR_df,
                x="sequence",
                y=metric,
                hue="model",
                inner="quart",
                ax=axs[i, j],
                # whis=(0, 100)
            )
            axs[i, j].get_legend().remove()
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", fancybox=True, shadow=True, ncol=3)

    plt.show()

def sequence_boxplot(df, metric):
    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    fig, axs = plt.subplots(3, 5, sharey="row")

    parameters_titles = [r"$D$", r"$D^{*}$", r"$f$"]
    parameters = ["D", "Dp", "f"]
    sequence_titles = [r"$100\%$", r"$75\%$", r"$50\%$", r"$25\%$"]

    SNRs = ["SNR40", "SNR30", "SNR20", "SNR10", "SNR5"]

    for i, param in enumerate(parameters):
        param_df = df[df['parameter'] == param]
        for j, SNR in enumerate(SNRs):
            SNR_df = param_df[param_df["SNR"] == SNR]
            sns.boxplot(
                data=SNR_df,
                x="sequence",
                y=metric,
                hue="model",
                whis=(0, 100),
                ax=axs[i, j],
                showmeans=True,
                meanprops={'marker':'o',
                           "markerfacecolor":"white",
                           "markeredgecolor": "black",
                           "markersize": "2"}
            )
            axs[i, j].get_legend().remove()
            axs[i, j].set_xlabel("")
            axs[i, j].set_ylabel("")
            axs[i, j].set_xticklabels(sequence_titles)
            axs[i, j].yaxis.set_tick_params(labelbottom=True)
            if j == 0:
                axs[i, j].set_ylabel(f"{parameters_titles[i]} \n {metric}")
            if i ==0:
                axs[i, j].set_title(f"{SNRs[j]}")
            if i == (len(SNRs) - 1):
                axs[i, j].set_xlabel(f"Acquisition Sequence")

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", fancybox=True, shadow=True, ncol=5)

    plt.show()

def sequence_accuraccy_SNR(results_dict, study, pid, metric="NRMSE"):
    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"
    fig, axs = plt.subplots(5, 3)
    parameters_titles = [r"$D$", r"$D^{*}$", r"$f$"]
    parameters = ["D", "Dp", "f"]
    sequence_titles = [r"$100\%$", r"$75\%$", r"$50\%$", r"$25\%$"]

    SNRs = ["SNR40", "SNR30", "SNR20", "SNR10", "SNR5"]

    # colors = ["cornflowerblue", "darkorange", "mediumseagreen"]

    for i, SNR in enumerate(SNRs):
        for j, param in enumerate(parameters):
            for k, (model, results) in enumerate(results_dict[SNR][param].items()):
                # axs[i, j].plot(sequence_titles, results, "s-", label=model)#, color=colors[k])
                eb = axs[i, j].errorbar(
                    x=[r"100%", r"75%", r"50%", r"25%"],
                    y=results[0],
                    yerr=results[1],
                    marker="s",
                    label=model,
                    capsize=5
                )
                eb[-1][0].set_linestyle("--")
            if i == 0:
                axs[i, j].set_title(parameters_titles[j])
            if j ==0:
                axs[i, j].set_ylabel(f"{SNRs[i]} \n NRMSE")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", fancybox=True, shadow=True, ncol=3)
    fig.subplots_adjust(hspace=0.3)
    plt.show()

def sequence_bins(data_dict, study, pid):
    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    path_to_data = ""
    parameters = ["D", "Dp", "f", "S0"]
    parameter_titles = [r"$D$", r"$D^{*}$", r"$f$", r"$S0$"]
    sequence_titles = [r"$100\%$", r"$75\%$", r"$50\%$", r"$25\%$"]
    ranges = [(0.0003, 0.0035), (0.005, 0.1), (0, 0.75), (0.9, 1.1)]
    models, sequences = [], []
    for model in data_dict:
        model_name = model.split("_")[0]
        sequence = model.split("_")[1]
        if model_name not in models:
            models.append(model_name)
        if sequence not in sequences:
            sequences.append(sequence)

    line_dict = {
        "zorder": 10,
        "linestyle": "solid",
        "path_effects": [pe.Stroke(linewidth=3, foreground=u"#eaeaf2"), pe.Normal()]
    }

    fig, axs = plt.subplots(4, 4)

    for i, sequence in enumerate(sequences):
        for j, parameter in enumerate(parameters):
            if i == 0:
                axs[i, j].set_title(parameter_titles[j])
            for model in models:
                prediction = data_dict[f"{model}_{sequence}"][study][pid][parameter]
                bins = np.histogram(prediction.flatten(), bins=40)[1]
                sns.histplot(prediction.flatten(), bins=bins, ax=axs[i, j], kde=True, label=model, line_kws=line_dict)
            else:
                try:
                    gt = data_dict[f"{model}_{sequence}"][study][pid][f"{parameter}_gt"]
                    bins = np.histogram(gt.flatten(), bins=40)[1]
                    sns.histplot(gt.flatten(), bins=bins, ax=axs[i, j], kde=True, label="Ground Truth", line_kws=line_dict)
                except KeyError:
                    pass
                axs[i, j].set_ylabel(sequence_titles[i] if not j else "")

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", fancybox=True, shadow=True, ncol=4)

    plt.show()

def sequence_scatter(data_dict, study, pid):
    sns.set_theme(style="darkgrid")
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    matplotlib.rcParams["font.family"] = "STIXGeneral"

    path_to_data = ""
    parameters = ["D", "Dp", "f", "S0"]
    parameter_titles = [r"$D$", r"$D^{*}$", r"$f$", r"$S0$"]
    sequence_titles = [r"$100\%$", r"$75\%$", r"$50\%$", r"$25\%$"]
    ranges = [(0.0003, 0.0035), (0.005, 0.1), (0, 0.75), (0.9, 1.1)]

    comparisons_titles = [(r"$D$", r"$D^{*}$"), (r"$D$", r"$f$"), (r"$D^{*}$", r"$f$")]
    comparisons = [("D", "Dp"), ("D", "f"), ("Dp", "f")]


    models, sequences = [], []
    for model in data_dict:
        model_name = model.split("_")[0]
        sequence = model.split("_")[1]
        if model_name not in models:
            models.append(model_name)
        if sequence not in sequences:
            sequences.append(sequence)

    fig, axs = plt.subplots(4, 3)

    for i, sequence in enumerate(sequences):
        for j, (param1, param2) in enumerate(comparisons):
            for model in models:
                param1_data = data_dict[f"{model}_{sequence}"][study][pid][param1]
                param2_data = data_dict[f"{model}_{sequence}"][study][pid][param2]

                axs[i, j].scatter(param2_data, param1_data, alpha=0.3, s=3, label=model)

                axs[i, j].set_xlabel(comparisons_titles[j][1])
                axs[i, j].set_ylabel(comparisons_titles[j][0], rotation=0)
                axs[i, j].set_title(f"{comparisons_titles[j][0]} vs. {comparisons_titles[j][1]} {sequence_titles[i]}")
            else:
                try:
                    param1_data = data_dict[f"{model}_{sequence}"][study][pid][f"{param1}_gt"]
                    param2_data = data_dict[f"{model}_{sequence}"][study][pid][f"{param2}_gt"]

                    axs[i, j].scatter(param2_data, param1_data, alpha=0.1, s=3, label="Ground Truth")
                except KeyError:
                    pass

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", fancybox=True, shadow=True, ncol=4)
    fig.subplots_adjust(hspace=0.7)

    plt.show()