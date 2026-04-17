import torch
import pickle
import numpy as np
import torchio
from torchio import Subject

from qmri.simulation.ivim_perlin_simulation import create_SNR_array_patch, params_to_ivim_sim

def ivim_in_vivo_simulation(params, bval_norm): #training_params):
    # Set up data with structure to mimic training data
    data: dict = dict()
    data["in_vivo_sim"]: dict = dict()

    for dataset in params["data"]["in_vivo_sim"]:
        data["in_vivo_sim"][dataset]: dict = dict()
        # Iterate over the studies
        for scan in params["data"]["in_vivo_sim"][dataset]:
            # Open the parametermap predictions
            with open(scan["path"], "rb") as f:
                scan_data: dict = pickle.load(f)

            # Load the data from the specific study
            scan_data = scan_data[scan["study"]]
            # Loop over the patients
            for p_id in scan["patient_ids"]:
                scan_data_single_patient = scan_data[f"P{p_id}"]

                # 'Ground truth' parameter maps
                D: torch.Tensor = scan_data_single_patient["D"]
                Dp: torch.Tensor = scan_data_single_patient["Dp"]
                f: torch.Tensor = scan_data_single_patient["f"]
                S0: torch.Tensor = scan_data_single_patient["S0"]

                # The IVIM mask
                mask: torch.Tensor = scan_data_single_patient["valid_mask"]
                try:
                    zero_mask: torch.Tensor = scan_data_single_patient["signals"][0, ...][None, ...]
                except KeyError:
                    zero_mask: torch.Tensor = torch.ones_like(mask)
                # If specified use specified bvals
                if scan["bvals"]:
                    bvals: torch.Tensor = torch.Tensor(scan["bvals"])[:, None, None, None]/100
                # Else use bvals from original scan
                else:
                    # Measured b values
                    bvals: torch.Tensor = scan_data_single_patient["xvals"]

                # Iterate over the different SNR ranges we want to apply to the data
                for SNR_name, SNR_range in scan["SNRs"].items():
                    # Check if this specific study, patient, noise combination is already in the data, if not add it
                    if f"{scan['study']}_P{p_id}_{SNR_name}" not in data["in_vivo_sim"][dataset].keys():
                        data["in_vivo_sim"][dataset][f"{scan['study']}_P{p_id}_{SNR_name}"]: list = []

                    # Generate the noise array to add over the signal simulation
                    SNR_array: np.array = create_SNR_array_patch(SNR_range, 1, D.shape)

                    # Create simulated data from noise array and in-vivo data parameter predictions
                    sim_data: torch.Tensor = params_to_ivim_sim(
                        D.numpy(),
                        Dp.numpy(),
                        f.numpy(),
                        S0.numpy(),
                        bvals.numpy() / bval_norm,
                        SNR_array,
                        normalization=scan["normalization"] if scan["normalization"] else "S0"
                    )

                    sim_data = sim_data * scan_data_single_patient["signals"][0, ...][None, ...].numpy()

                    # Combine relevant data into a subject to mimic training data structure
                    test_subject: Subject = Subject(
                        signals=torchio.ScalarImage(tensor=sim_data),
                        xvals=torchio.ScalarImage(tensor=bvals),
                        valid_mask=torchio.ScalarImage(tensor=mask),
                        D_image=torchio.ScalarImage(tensor=D.unsqueeze(0)),  # *eval_mask),
                        Dp_image=torchio.ScalarImage(tensor=Dp.unsqueeze(0)),  # *eval_mask),
                        f_image=torchio.ScalarImage(tensor=f.unsqueeze(0)),  # *eval_mask),
                        S0_image=torchio.ScalarImage(tensor=S0.unsqueeze(0)),  # *eval_mask)
                        zero_mask=torchio.ScalarImage(tensor=zero_mask)
                    )
                    data["in_vivo_sim"][dataset][f"{scan['study']}_P{p_id}_{SNR_name}"].append(test_subject)

    return data
