from typing import Any
import logging
import pandas as pd
import numpy as np
from pandas import Series, DataFrame
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from rocauc_comparison import delong_roc_test


lsq_path = 'path/to/LSQ.csv'
ncde_path = 'path/to/2D_NCDE_finetuned.csv'

def load_diff_df(path, param, stat):
    # Load data
    df = pd.read_csv(path)

    # Keep only mean and median
    df = df[["PatientID", "MRI_nr", "Parameter", "Mean", "Median", "PCR"]]
    df_p = df[df["Parameter"] == param].pivot(index="PatientID", columns="MRI_nr", values=stat)
    df_p["PCR"] = df[df["Parameter"] == param].drop_duplicates("PatientID").set_index("PatientID")["PCR"]
    df_p["Diff_1_2"] = df_p[1] - df_p[2]
    return df_p

def load_df(path):
    # Load data
    df = pd.read_csv(path)

    # Keep only mean and median
    df = df[["PatientID", "MRI_nr", "Parameter", "Mean", "Median", "PCR"]]
    return df

# --- Helper function to get predicted probabilities ---
def get_pred_probs(X, y, reverse=False):
    model = LogisticRegression(max_iter=1000, solver='liblinear')
    model.fit(X, y)
    y_pred_prob = model.predict_proba(X)[:, 1]
    # REVERSE predictions if requested
    if reverse:
        y_pred_prob = 1 - y_pred_prob
    return y_pred_prob

# --- Load your data ---
# Example: df_lsq = pd.read_csv('LSQ_swapped.csv')
# Example: df_ncde = pd.read_csv('2D_NCDE_finetuned_swapped.csv')
# Make sure both dataframes have the same patients in the same order!

# --- Prepare your data ---
# For example, for MRI-1, parameter D, using 'Mean' as predictor:
# (You can adapt this part to your actual selection logic)

for param in ['D', 'f', 'Dp']:
    for mri_nr in [1, 2, 3]:

        df_lsq = load_df(lsq_path)
        df_ncde = load_df(ncde_path)

        lsq_subset = df_lsq[(df_lsq['Parameter'] == param) & (df_lsq['MRI_nr'] == mri_nr)].dropna(subset=['Mean', 'PCR'])
        ncde_subset = df_ncde[(df_ncde['Parameter'] == param) & (df_ncde['MRI_nr'] == mri_nr)].dropna(subset=['Mean', 'PCR'])

        # Ensure same patients and order
        common_ids = set(lsq_subset['PatientID']).intersection(ncde_subset['PatientID'])
        lsq_subset = lsq_subset[lsq_subset['PatientID'].isin(common_ids)].sort_values('PatientID')
        ncde_subset = ncde_subset[ncde_subset['PatientID'].isin(common_ids)].sort_values('PatientID')

        X_lsq = lsq_subset[['Mean']].values
        X_ncde = ncde_subset[['Mean']].values
        y = lsq_subset['PCR'].values  # Should be identical for both

        # --- Get predicted probabilities ---
        y_pred_lsq = get_pred_probs(X_lsq, y)
        auroc_lsq = roc_auc_score(y, y_pred_lsq)

        # --- Compute AUROCs ---
        if auroc_lsq < 0.5:
            y_pred_lsq = get_pred_probs(X_lsq, y, reverse=True)
            auroc_lsq = roc_auc_score(y, y_pred_lsq)

        # --- Get predicted probabilities ---
        y_pred_ncde = get_pred_probs(X_ncde, y)
        auroc_ncde = roc_auc_score(y, y_pred_ncde)

        # --- Compute AUROCs ---
        if auroc_ncde < 0.5:
            y_pred_ncde = get_pred_probs(X_ncde, y, reverse=True)
            auroc_ncde = roc_auc_score(y, y_pred_ncde)

        # print results
        print(f"Parameter: {param}, MRI_nr: {mri_nr}, estimated AUROC mean LSQ: {auroc_lsq:.3f}, mean NCDE: {auroc_ncde:.3f}")

        # --- DeLong test ---
        log_p_value = delong_roc_test(y, y_pred_lsq, y_pred_ncde)
        pval = 10 ** (log_p_value[0][0])
        print(f"DeLong test p-value: {pval:.4f}")

        X_lsq = lsq_subset[['Median']].values
        X_ncde = ncde_subset[['Median']].values
        y = lsq_subset['PCR'].values  # Should be identical for both

        # --- Get predicted probabilities ---
        y_pred_lsq = get_pred_probs(X_lsq, y)
        auroc_lsq = roc_auc_score(y, y_pred_lsq)

        # --- Compute AUROCs ---
        if auroc_lsq < 0.5:
            y_pred_lsq = get_pred_probs(X_lsq, y, reverse=True)
            auroc_lsq = roc_auc_score(y, y_pred_lsq)

        # --- Get predicted probabilities ---
        y_pred_ncde = get_pred_probs(X_ncde, y)
        auroc_ncde = roc_auc_score(y, y_pred_ncde)

        # --- Compute AUROCs ---
        if auroc_ncde < 0.5:
            y_pred_ncde = get_pred_probs(X_ncde, y, reverse=True)
            auroc_ncde = roc_auc_score(y, y_pred_ncde)
        print(
            f"Parameter: {param}, MRI_nr: {mri_nr}, estimated AUROC median LSQ: {auroc_lsq:.3f}, median NCDE: {auroc_ncde:.3f}")

        # --- DeLong test ---
        log_p_value = delong_roc_test(y, y_pred_lsq, y_pred_ncde)
        pval = 10 ** (log_p_value[0][0])
        print(f"DeLong test p-value: {pval:.4f}")

    df_diff_p_lsq = load_diff_df(lsq_path, param, 'Mean')
    df_diff_p_ncde = load_diff_df(ncde_path, param, 'Mean')

    # --- Keep only non-NaN entries for both ---
    all_ids_lsq = set(df_diff_p_lsq.index)
    all_ids_lsq = set(df_diff_p_ncde.index)
    nonnan_ids_lsq = set(df_diff_p_lsq.dropna(subset=['Diff_1_2']).index)
    nonnan_ids_ncde = set(df_diff_p_ncde.dropna(subset=['Diff_1_2']).index)
    nanids_lsq = all_ids_lsq - nonnan_ids_lsq
    nanids_ncde = all_ids_lsq - nonnan_ids_ncde
    logging.info(f"dropping {nanids_lsq} entries from LSQ "
                 f"and {nanids_lsq} entries from NCDE due to NaNs")
    nonnan_ids = set(df_diff_p_lsq.dropna(subset=['Diff_1_2']).index).intersection(set(df_diff_p_ncde.dropna(subset=['Diff_1_2']).index))
    df_diff_p_lsq = df_diff_p_lsq[df_diff_p_lsq.index.isin(nonnan_ids)]
    df_diff_p_ncde: Series | None | DataFrame | Any = df_diff_p_ncde[df_diff_p_ncde.index.isin(nonnan_ids)]

    X_lsq = df_diff_p_lsq[['Diff_1_2']].values
    X_ncde = df_diff_p_ncde[['Diff_1_2']].values

    y = df_diff_p_lsq['PCR'].values  # Should be identical for both

    # --- Get predicted probabilities ---
    y_pred_lsq = get_pred_probs(X_lsq, y)
    auroc_lsq = roc_auc_score(y, y_pred_lsq)

    # --- Compute AUROCs ---
    if auroc_lsq < 0.5:
        y_pred_lsq = get_pred_probs(X_lsq, y, reverse=True)
        auroc_lsq = roc_auc_score(y, y_pred_lsq)

    # --- Get predicted probabilities ---
    y_pred_ncde = get_pred_probs(X_ncde, y)
    auroc_ncde = roc_auc_score(y, y_pred_ncde)

    # --- Compute AUROCs ---
    if auroc_ncde < 0.5:
        y_pred_ncde = get_pred_probs(X_ncde, y, reverse=True)
        auroc_ncde = roc_auc_score(y, y_pred_ncde)

    # --- Compute AUROCs ---
    auroc_lsq = roc_auc_score(y, y_pred_lsq)
    auroc_ncde = roc_auc_score(y, y_pred_ncde)
    print(f"Parameter: {param}, MRI_nr: diff, estimated AUROC mean LSQ: {auroc_lsq:.3f}, mean NCDE: {auroc_ncde:.3f}")

    # --- DeLong test ---
    log_p_value = delong_roc_test(y, y_pred_lsq, y_pred_ncde)
    pval = 10 ** (log_p_value[0][0])
    print(f"DeLong test p-value: {pval:.4f}")

    df_diff_p_lsq = load_diff_df(lsq_path, param, 'Median')
    df_diff_p_ncde = load_diff_df(ncde_path, param, 'Median')

    # --- Keep only non-NaN entries for both ---
    all_ids_lsq = set(df_diff_p_lsq.index)
    all_ids_lsq = set(df_diff_p_ncde.index)
    nonnan_ids_lsq = set(df_diff_p_lsq.dropna(subset=['Diff_1_2']).index)
    nonnan_ids_ncde = set(df_diff_p_ncde.dropna(subset=['Diff_1_2']).index)
    nanids_lsq = all_ids_lsq - nonnan_ids_lsq
    nanids_ncde = all_ids_lsq - nonnan_ids_ncde
    print(f"dropping {nanids_lsq} entries from LSQ "
          f"and {nanids_ncde} entries from NCDE due to NaNs")
    nonnan_ids = set(df_diff_p_lsq.dropna(subset=['Diff_1_2']).index).intersection(set(df_diff_p_ncde.dropna(subset=['Diff_1_2']).index))
    df_diff_p_lsq = df_diff_p_lsq[df_diff_p_lsq.index.isin(nonnan_ids)]
    df_diff_p_ncde = df_diff_p_ncde[df_diff_p_ncde.index.isin(nonnan_ids)]

    X_lsq = df_diff_p_lsq[['Diff_1_2']].values
    X_ncde = df_diff_p_ncde[['Diff_1_2']].values
    y = df_diff_p_lsq['PCR'].values  # Should be identical for both

    # --- Get predicted probabilities ---
    y_pred_lsq = get_pred_probs(X_lsq, y)
    auroc_lsq = roc_auc_score(y, y_pred_lsq)

    # --- Compute AUROCs ---
    if auroc_lsq < 0.5:
        y_pred_lsq = get_pred_probs(X_lsq, y, reverse=True)
        auroc_lsq = roc_auc_score(y, y_pred_lsq)

    # --- Get predicted probabilities ---
    y_pred_ncde = get_pred_probs(X_ncde, y)
    auroc_ncde = roc_auc_score(y, y_pred_ncde)

    # --- Compute AUROCs ---
    if auroc_ncde < 0.5:
        y_pred_ncde = get_pred_probs(X_ncde, y, reverse=True)
        auroc_ncde = roc_auc_score(y, y_pred_ncde)

    # --- Compute AUROCs ---
    auroc_lsq = roc_auc_score(y, y_pred_lsq)
    auroc_ncde = roc_auc_score(y, y_pred_ncde)
    print(f"Parameter: {param}, MRI_nr: diff, estimated AUROC median LSQ: {auroc_lsq:.3f}, median NCDE: {auroc_ncde:.3f}")

    # --- DeLong test ---
    log_p_value = delong_roc_test(y, y_pred_lsq, y_pred_ncde)
    pval = 10 ** (log_p_value[0][0])
    print(f"DeLong test p-value: {pval:.4f}")

