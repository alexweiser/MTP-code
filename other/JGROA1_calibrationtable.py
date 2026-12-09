"""JGR OA1 calibration: real attenuation from power-meter data, polynomial fit of the deviation on a 0.01 dB grid."""

import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = "/Users/alexanderweiser/Documents/TUDelft/MTP/MTP-Workplace/MTP-code/Data/JGR_calibration"    # data folder

config = {
    "input_file": os.path.join(DATA_DIR, "JGROA1_calibrationtable_S154C_0_70_dB_20261208.csv"),
    "output_dir": os.path.join(DATA_DIR, "OUTPUT_jgr_calibration"),
    "step_dB": 0.01,    # JGR OA1 resolution in dB
    "P_min_W": 100e-12, # lower limit of the power Thorlabs S154C
    "fit_deg": 3,       # degree of the polynomial fit of the deviation
    "show_plot": True,  # show deviation plot (not saved)
}

def compute_attenuation(df):
    """Real attenuation from the measured power.

    A_true = 10 log10(P0 / P(A_set)),   delta = A_true - A_set,   P0 = mean P at A_set = 0 dB
    """
    df = df.copy()
    P0_W = df.loc[df["set_atten_dB"] == 0, "P_W"].mean()
    df["A_true_dB"] = 10 * np.log10(P0_W / df["P_W"])
    df["delta_dB"] = df["A_true_dB"] - df["set_atten_dB"]
    return df

def fit_calibration(df, step_dB, deg):
    """Smooth calibration curve A_true(A_set) on a grid with step step_dB.

    Polynomial of degree deg fitted to the deviation delta = A_true - A_set of all measured points,
    without constant term so that delta(0) = 0 (P0 is defined at A_set = 0):
    delta_fit = c_1 A_set + ... + c_deg A_set^deg,   A_true = A_set + delta_fit(A_set).
    """
    df = compute_attenuation(df)
    X = np.vander(df["set_atten_dB"], deg + 1)[:, :-1]      # columns A_set^deg ... A_set^1
    c = np.linalg.lstsq(X, df["A_true_dB"] - df["set_atten_dB"], rcond=None)[0]
    coeffs = np.append(c, 0.0)                              # constant term = 0

    A_set_dB = np.round(np.arange(df["set_atten_dB"].min(), df["set_atten_dB"].max() + step_dB / 2, step_dB), 2)
    A_true_dB = A_set_dB + np.polyval(coeffs, A_set_dB)
    return pd.DataFrame({"A_set_dB": A_set_dB, "A_true_dB": A_true_dB.round(3)})

if __name__ == "__main__":
    raw = pd.read_csv(config["input_file"])
    below = raw["P_W"] < config["P_min_W"]
    print(f"excluded (P < {config['P_min_W']:.0e} W): A_set = {sorted(raw.loc[below, 'set_atten_dB'].unique().tolist())} dB")
    raw = raw[~below]
    computed = compute_attenuation(raw.sort_values("set_atten_dB", kind="stable"))
    calib = fit_calibration(raw, config["step_dB"], config["fit_deg"])

    os.makedirs(config["output_dir"], exist_ok=True)
    name = f"JGROA1_calibration__{calib['A_set_dB'].min():.0f}_{calib['A_set_dB'].max():.0f}dB__{datetime.now():%Y%m%d_%H%M}"
    computed.to_csv(os.path.join(config["output_dir"], name + "__computed.csv"), index=False)
    calib.to_csv(os.path.join(config["output_dir"], name + "__calibration.csv"), index=False)

    print(f"rows: {len(raw)} raw, {len(calib)} calibration")
    print(f"A_set range: {calib['A_set_dB'].min():.2f} to {calib['A_set_dB'].max():.2f} dB")
    print("saved:", os.path.join(config["output_dir"], name))

    # Plot
    if config["show_plot"]:
        mean = compute_attenuation(raw.groupby("set_atten_dB", as_index=False)["P_W"].mean())
        plt.axhline(0, color="k", lw=0.8, label=r"ideal ($A_\mathrm{true} = A_\mathrm{set}$)")
        plt.plot(calib["A_set_dB"], calib["A_true_dB"] - calib["A_set_dB"], "-", label=f"fit (degree {config['fit_deg']})")
        plt.plot(computed["set_atten_dB"], computed["A_true_dB"] - computed["set_atten_dB"], "o", mfc="none", label="measured")
        plt.plot(mean["set_atten_dB"], mean["A_true_dB"] - mean["set_atten_dB"], "x", label="mean")
        plt.xlabel(r"Set attenuation $A_\mathrm{set}$ (dB)")
        plt.ylabel(r"$A_\mathrm{true} - A_\mathrm{set}$ (dB)")
        plt.legend()
        plt.grid(True)
        plt.show()