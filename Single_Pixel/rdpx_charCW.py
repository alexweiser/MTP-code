"""
Script: rdpx_charCW.py
Author: Alexander Weiser
Date: December 2026
AI use: Syntax, layout of the script and phrasing of the docstrings were supported by
Anthropic's Claude Opus 5.5.


Characterisation of a single SNSPD pixel ("random pixel", rdpx) with a CW laser, from the
count-rate files of the Single Quantum driver UI (no time tags): efficiency vs bias current,
fitted with Eq. 2 of Autebert et al. (2020), and count rate vs incident photon rate with the
recovery model (Eqs. 2-3) and the Monte Carlo of Autebert et al. (2020), I_drop = 0 as in
Rosenberg et al. (2013).

Inputs:  Single Quantum UI files in config["raw_dir"] (bias sweep with light and with the dark
         count rate, attenuation sweep, dark count rate at I_b), settings in `config` below
Outputs: in a new subfolder of config["output_dir"] per run, Run__<date>_<time>:
         results.json (results and `config`), bias_sweep.pdf, count_rate.pdf

References
Autebert, C., Gras, G., Amri, E., Perrenoud, M., Caloz, M., Zbinden, H., & Bussieres, F. (2020).
    Direct measurement of the recovery time of superconducting nanowire single-photon detectors.
    Journal of Applied Physics, 128(7), 074504. https://doi.org/10.1063/5.0007976
Rosenberg, D., Kerman, A. J., Molnar, R. J., & Dauler, E. A. (2013). High-speed and high-efficiency
    superconducting nanowire single photon detector array. Optics Express, 21(2), 1440-1447.
    https://doi.org/10.1364/OE.21.001440
"""

import os
import sys
import glob
import json
import re
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "Plotting"))
sys.path.insert(0, os.path.join(HERE, "..", "Toolbox"))
import figstyle as fs
import tb_SQ_drvUI as sq

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_DIR = "/Users/alexanderweiser/Documents/TUDelft/MTP/MTP-Workplace/MTP-code/Data"    # data folder

JGR_ACCURACY_dB = 0.1               # absolute accuracy of the JGR OA1 attenuation (spec sheet)

config = {
    # input
    "raw_dir": os.path.join(DATA_DIR, "rdpx_characterisation_CW", "raw", "roomdimmed"),   # folder with the UI files
    "channel": 7,                   # cryostat channel of the pixel # possible values: 1-8
    "I_b_uA": 10.5,                 # operating bias current of the attenuation sweep # possible values: float

    # bias sweep
    "I_fit_max_uA": None,           # highest bias current in the Eq. 2 fit # possible values: None (= I_b_uA) or a float below the region where the dark counts rise

    # count rate vs photon rate
    "Phi0_Hz": 1.25e14,             # PLACEHOLDER (not trusted) # photon rate at the cryostat input at JGR 0 dB # possible values: float

    # output
    "output_dir": os.path.join(DATA_DIR, "rdpx_characterisation_CW", "OUTPUT_rdpx_charCW"),   # each run saves in a subfolder
}

def find_file(folder, pattern):
    """Return the one file in folder that matches pattern (glob); error if none or several."""
    paths = sorted(glob.glob(os.path.join(folder, pattern)))
    if len(paths) != 1:
        raise FileNotFoundError(f"expected one file for '{pattern}' in {folder}, found {len(paths)}")
    return paths[0]

# ---------------------------------------------------------------------------
# Efficiency vs bias current
# ---------------------------------------------------------------------------

def eta_of_I(I_uA, eta_max, I0_uA, dI_uA):
    """Detection efficiency vs bias current, sigmoid of Autebert et al. (2020), Eq. 2."""
    return eta_max / 2 * (1 + erf((I_uA - I0_uA) / dI_uA))

def bias_sweep_fit(path_light, path_dark, channel, I_b_uA, I_fit_max_uA=None):
    """Fit of Eq. 2 of Autebert et al. (2020) to the photon count rate of a bias sweep.

    At constant photon rate Phi, PCR(I) = Phi * eta(I), so the fit gives I0, dI and
    PCR_max = Phi * eta_max. Fitted: all bias steps up to I_fit_max (default: the operating bias I_b).

    Parameters
    ----------
    path_light : str        IV Curve file, bias sweep with light
    path_dark : str         IV Curve file, bias sweep measuring the dark count rate
    channel : int           detector channel (1-8)
    I_b_uA : float          operating bias current
    I_fit_max_uA : float    highest bias current in the fit; None: I_b_uA

    Returns
    -------
    res : dict              fit results: PCR_max_Hz, I0_uA, dI_uA (each with _err), chi2_red,
                            n_fit, I_fit_max_uA (used), I_switch_uA, eta_rel_Ib = eta(I_b) / eta_max
    curves : dict           arrays for the plot: I_uA, R_light_Hz, R_dark_Hz, PCR_Hz,
                            PCR_err_Hz, fit (bool mask of the fitted points)
    """
    p = sq.pcr(path_light, path_dark, channel)
    I_uA = p["BC_uA"]
    PCR_Hz = p["PCR_Hz"]
    PCR_err_Hz = p["PCR_err_Hz"]

    switched = p["BV_V"] > 0.5                                           # voltage jumps when the wire switches
    I_switch_uA = float(I_uA[np.argmax(switched)]) if switched.any() else float("nan")

    if I_fit_max_uA is None:
        I_fit_max_uA = I_b_uA
    fit = I_uA <= I_fit_max_uA
    PCR_half = PCR_Hz[fit].max() / 2
    p0 = [2 * PCR_half, I_uA[fit][np.argmin(np.abs(PCR_Hz[fit] - PCR_half))], 1.0]
    popt, pcov = curve_fit(eta_of_I, I_uA[fit], PCR_Hz[fit], p0=p0,
                           sigma=PCR_err_Hz[fit], absolute_sigma=True)
    perr = np.sqrt(np.diag(pcov))
    chi2_red = np.sum(((PCR_Hz[fit] - eta_of_I(I_uA[fit], *popt)) / PCR_err_Hz[fit]) ** 2) / (fit.sum() - 3)

    res = {"PCR_max_Hz": popt[0], "PCR_max_err_Hz": perr[0],
           "I0_uA": popt[1], "I0_err_uA": perr[1],
           "dI_uA": popt[2], "dI_err_uA": perr[2],
           "chi2_red": chi2_red, "n_fit": int(fit.sum()), "I_fit_max_uA": I_fit_max_uA,
           "I_switch_uA": I_switch_uA,
           "eta_rel_Ib": eta_of_I(I_b_uA, 1.0, popt[1], popt[2])}
    res = {k: float(v) if k != "n_fit" else v for k, v in res.items()}
    curves = {"I_uA": I_uA, "R_light_Hz": p["R_light_Hz"], "R_dark_Hz": p["R_dark_Hz"],
              "PCR_Hz": PCR_Hz, "PCR_err_Hz": PCR_err_Hz, "fit": fit}
    return res, curves

def plot_bias_sweep(res, curves, I_b_uA):
    """(a) count rates vs bias current (log), (b) PCR / PCR_max with the Eq. 2 fit."""
    fs.use()
    I = curves["I_uA"]
    fit = curves["fit"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=fs.figsize(1.0, aspect=0.4))

    ax_a.plot(I, curves["R_light_Hz"], color=fs.COLORS[0], label=r"light $R_\mathrm{light}$")
    ax_a.plot(I, curves["R_dark_Hz"], color=fs.COLORS[1], label=r"dark $R_\mathrm{dark}$")
    ax_a.plot(I, curves["PCR_Hz"], color=fs.COLORS[2], label=r"PCR $= R_\mathrm{light} - R_\mathrm{dark}$")
    ax_a.set(xlabel=r"bias current $I$ [µA]", ylabel=r"count rate $R$ [Hz]", yscale="log", title="(a)")
    ax_a.legend()

    norm = res["PCR_max_Hz"]
    I_fine = np.linspace(I.min(), I.max(), 500)
    ax_b.errorbar(I[fit], curves["PCR_Hz"][fit] / norm, curves["PCR_err_Hz"][fit] / norm,
                  color=fs.COLORS[2], marker=fs.MARKERS[0], ls="none", ms=2, label="measured, in fit")
    ax_b.plot(I[~fit], curves["PCR_Hz"][~fit] / norm, color=fs.GREY, marker=fs.MARKERS[0],
              ls="none", ms=2, label="measured, not in fit")
    ax_b.plot(I_fine, eta_of_I(I_fine, 1.0, res["I0_uA"], res["dI_uA"]), color=fs.COLORS[0],
              label="fit, Eq. 2 (Autebert 2020)")
    ax_b.set(xlabel=r"bias current $I$ [µA]", ylabel=r"relative efficiency $\eta/\eta_\mathrm{max}$",
             ylim=(-0.05, 1.3), title="(b)")
    ax_b.legend()

    for ax in (ax_a, ax_b):
        ax.axvline(I_b_uA, color=fs.GREY, ls="--", lw=0.8)                       # operating bias
        if np.isfinite(res["I_switch_uA"]):
            ax.axvline(res["I_switch_uA"], color=fs.GREY, ls=":", lw=0.8)        # switching current
    return fig

# ---------------------------------------------------------------------------
# Count rate vs photon rate
# ---------------------------------------------------------------------------

def recovery(t_s, tau_s, I_b_uA, I0_uA, dI_uA, I_drop_uA=0.0):
    """Relative efficiency eta(t) / eta(I_b) after a click: Eq. 3 inserted in Eq. 2 of Autebert et al. (2020)."""
    I_uA = (I_b_uA - I_drop_uA) * (1 - np.exp(-t_s / tau_s)) + I_drop_uA
    return eta_of_I(I_uA, 1.0, I0_uA, dI_uA) / eta_of_I(I_b_uA, 1.0, I0_uA, dI_uA)

def monte_carlo(r_Hz, f, n_clicks=100_000, seed=1):
    """Count rate under CW (Poisson) light, Monte Carlo of Autebert et al. (2020), Sec. III C.

    Photons arrive with exponential waiting times; a photon at time t after the last click is
    detected with probability f(t); after a click the clock starts again.

    Parameters
    ----------
    r_Hz : float            photon rate times eta(I_b) (= count rate without recovery losses)
    f : callable            recovery f(t_s) = eta(t) / eta(I_b)
    n_clicks : int          number of simulated clicks
    seed : int              seed of the random numbers (same seed = same random numbers; for reproduceability)

    Returns
    -------
    R_Hz : float            count rate = clicks / total time
    """
    rng = np.random.default_rng(seed)
    t_s = np.zeros(n_clicks)                                    # time since the last click, one entry per click
    waiting = np.ones(n_clicks, dtype=bool)                     # True until this click happened
    while waiting.any():
        n = waiting.sum()
        t_s[waiting] += rng.exponential(1 / r_Hz, n)            # next photon arrives
        detected = rng.random(n) < f(t_s[waiting])              # detected with probability f(t)
        waiting[np.flatnonzero(waiting)[detected]] = False
    return n_clicks / t_s.sum()

def count_rate_fit(paths_light, path_dark, channel, I_b_uA, I0_uA, dI_uA, Phi0_Hz, accuracy_dB):
    """Recovery time from the attenuation sweep: Monte Carlo of Autebert et al. (2020) and a scan over tau.

    Photon rate Phi = Phi0 * 10^(-A/10) with the set attenuation A. a = Phi0 * eta(I_b) from the
    low-flux points; tau from the minimum of chi^2 over a grid; I_drop assumed to equal 0 (Rosenberg, 2013). Latched files are left out.

    Parameters
    ----------
    paths_light : list of str   Counts files of the attenuation sweep, attenuation in the name (JGR_<A>dB)
    path_dark : str             Counts file of the dark count rate at I_b
    channel : int               detector channel (1-8)
    I_b_uA : float              operating bias current
    I0_uA, dI_uA : float        sigmoid parameters from bias_sweep_fit
    Phi0_Hz : float             photon rate at the cryostat input at A = 0 dB
    accuracy_dB : float         accuracy of the attenuator, added to the Poisson error of every point

    Returns
    -------
    res : dict                  a_Hz, a_err_Hz, tau_ns, tau_low_ns, tau_high_ns, t50_ns, t50_low_ns,
                                t50_high_ns, chi2_red, n_fit, n_latched, PCR_meas_max_Hz, eta_rel_at_max,
                                SDE = a / Phi0
    curves : dict               arrays for the plot: x, PCR_Hz, sigma_Hz
    """
    A_dB, PCR_Hz, PCR_err_Hz = [], [], []
    n_latched = 0
    for path in paths_light:
        p = sq.pcr(path, path_dark, channel)
        if p["R_light_Hz"] == 0:                                   # detector latched: no counts at all
            n_latched += 1
            continue
        A_dB.append(float(re.search(r"JGR_([\d.]+)dB", os.path.basename(path)).group(1)))
        PCR_Hz.append(p["PCR_Hz"])
        PCR_err_Hz.append(p["PCR_err_Hz"])
    A_dB, PCR_Hz, PCR_err_Hz = np.array(A_dB), np.array(PCR_Hz), np.array(PCR_err_Hz)
    x = 10 ** (-A_dB / 10)                                         # relative photon rate Phi / Phi0
    rel_err = 10 ** (accuracy_dB / 10) - 1                         # 0.1 dB = 2.3 % in rate
    sigma_Hz = np.sqrt(PCR_err_Hz ** 2 + (rel_err * PCR_Hz) ** 2)  # Poisson and attenuator accuracy

    low = PCR_Hz < 1e5                                             # low flux: recovery losses below ~1 %
    w = (x[low] / sigma_Hz[low]) ** 2
    a_Hz = np.sum(w * PCR_Hz[low] / x[low]) / np.sum(w)            # weighted mean of PCR / x
    a_err_Hz = 1 / np.sqrt(np.sum(w))

    tau_grid_ns = np.arange(50.0, 251.0, 1.0)
    chi2 = np.zeros(len(tau_grid_ns))
    for i, tau_ns in enumerate(tau_grid_ns):
        f = lambda t_s: recovery(t_s, tau_ns * 1e-9, I_b_uA, I0_uA, dI_uA)
        R_mc_Hz = np.array([monte_carlo(a_Hz * xi, f, seed=j) for j, xi in enumerate(x)])
        chi2[i] = np.sum(((PCR_Hz - R_mc_Hz) / sigma_Hz) ** 2)
    i_best = np.argmin(chi2)
    if i_best in (0, len(tau_grid_ns) - 1):
        print("WARNING: best tau at the edge of the grid, widen tau_grid_ns")
    inside = tau_grid_ns[chi2 <= chi2[i_best] + 1]                 # 1 sigma: chi^2 within +1 of the minimum

    t_s = np.arange(1, 20001) * 0.1e-9                             # 0.1 ns ... 2 us after a click
    t50_ns = lambda tau_ns: t_s[np.argmax(recovery(t_s, tau_ns * 1e-9, I_b_uA, I0_uA, dI_uA) >= 0.5)] * 1e9 # recovery time at 50 % of the efficiency
    i_max = np.argmax(PCR_Hz)
    res = {"a_Hz": a_Hz, "a_err_Hz": a_err_Hz,
           "tau_ns": tau_grid_ns[i_best], "tau_low_ns": inside.min(), "tau_high_ns": inside.max(),
           "t50_ns": t50_ns(tau_grid_ns[i_best]), "t50_low_ns": t50_ns(inside.min()), "t50_high_ns": t50_ns(inside.max()),
           "chi2_red": chi2[i_best] / (len(x) - 2), "n_fit": len(x), "n_latched": n_latched,
           "PCR_meas_max_Hz": PCR_Hz[i_max], "eta_rel_at_max": PCR_Hz[i_max] / (a_Hz * x[i_max]),
           "SDE": a_Hz / Phi0_Hz}
    res = {k: v if k in ("n_fit", "n_latched") else float(v) for k, v in res.items()}
    curves = {"x": x, "PCR_Hz": PCR_Hz, "sigma_Hz": sigma_Hz}
    return res, curves

def plot_count_rate(res, curves, I_b_uA, I0_uA, dI_uA, Phi0_Hz):
    """(a) count rate vs photon rate with the Monte Carlo, (b) relative efficiency, (c) recovery after a click."""
    fs.use()
    x, PCR, sigma = curves["x"], curves["PCR_Hz"], curves["sigma_Hz"]
    a, Phi0, tau_s = res["a_Hz"], Phi0_Hz, res["tau_ns"] * 1e-9
    f = lambda t_s: recovery(t_s, tau_s, I_b_uA, I0_uA, dI_uA)
    x_fine = np.logspace(np.log10(x.min()), np.log10(x.max()), 40)
    R_mc = np.array([monte_carlo(a * xi, f, seed=j) for j, xi in enumerate(x_fine)])
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=fs.figsize(1.0, aspect=0.33))

    ax_a.errorbar(Phi0 * x, PCR, sigma, color=fs.COLORS[2], marker=fs.MARKERS[0], ls="none", ms=3, label="measured")
    ax_a.plot(Phi0 * x_fine, R_mc, color=fs.COLORS[0], label="Monte Carlo")
    ax_a.plot(Phi0 * x_fine, a * x_fine, color=fs.GREY, ls="--", label=r"ideal detector")
    ax_a.set(xlabel=r"photon rate $\Phi$ [1/s] (placeholder $\Phi_0$)", ylabel=r"photon count rate PCR [Hz]",
             xscale="log", yscale="log", title="(a)")
    ax_a.legend(loc="upper left")

    ax_b.errorbar(PCR, PCR / (a * x), sigma / (a * x), color=fs.COLORS[2], marker=fs.MARKERS[0], ls="none", ms=3)
    ax_b.plot(R_mc, R_mc / (a * x_fine), color=fs.COLORS[0])
    ax_b.set(xlabel=r"photon count rate PCR [Hz]", ylabel=r"relative efficiency $\eta_\mathrm{rel}$",
             xscale="log", ylim=(0.8, 1.05), title="(b)")

    t_ns = np.linspace(0, 200, 300)                                 # first 200 ns after a click
    ax_c.plot(t_ns, f(t_ns * 1e-9), color=fs.COLORS[0])
    ax_c.axhline(0.5, color=fs.GREY, ls=":", lw=0.8)
    ax_c.axvline(res["t50_ns"], color=fs.GREY, ls="--", lw=0.8,
                 label=rf"$t_{{50}} = {res['t50_ns']:.0f}^{{+{res['t50_high_ns'] - res['t50_ns']:.0f}}}_{{-{res['t50_ns'] - res['t50_low_ns']:.0f}}}$ ns")
    ax_c.set(xlabel=r"time after a click $t$ [ns]", ylabel=r"relative efficiency $\eta(t)/\eta(I_\mathrm{b})$",
             title="(c)")
    ax_c.legend(loc="lower right")
    return fig

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ch = config["channel"]
    run_dir = os.path.join(config["output_dir"], f"Run__{datetime.now():%Y%m%d_%H%M}")
    os.makedirs(run_dir)

    # efficiency vs bias current
    path_light = find_file(config["raw_dir"], "rdpx__biassweep__CW__JGR_*dB_*.txt")
    path_dark = find_file(config["raw_dir"], "rdpx__DCRsweep__CW__JGR_infdB_*.txt")
    res_bias, curves_bias = bias_sweep_fit(path_light, path_dark, ch, config["I_b_uA"], config["I_fit_max_uA"])

    print("Bias sweep (Autebert 2020, Eq. 2):")
    for key, value in res_bias.items():
        print(f"  {key:15s} {value:.4g}")

    fig = plot_bias_sweep(res_bias, curves_bias, config["I_b_uA"])
    fig.savefig(os.path.join(run_dir, "bias_sweep.pdf"))

    # count rate vs photon rate
    paths_atten = sorted(glob.glob(os.path.join(config["raw_dir"], "rdpx__attensweep__CW_JGR_*dB_*.txt")))
    path_dcr = find_file(config["raw_dir"], "rdpx__DCR__CW__JGR_infdB__Ib_*uA_*.txt")
    res_rate, curves_rate = count_rate_fit(paths_atten, path_dcr, ch, config["I_b_uA"],
                                           res_bias["I0_uA"], res_bias["dI_uA"], config["Phi0_Hz"], JGR_ACCURACY_dB)
    print("Count rate vs photon rate (Monte Carlo, Autebert 2020):")
    for key, value in res_rate.items():
        print(f"  {key:15s} {value:.4g}")
    fig = plot_count_rate(res_rate, curves_rate, config["I_b_uA"], res_bias["I0_uA"], res_bias["dI_uA"], config["Phi0_Hz"])
    fig.savefig(os.path.join(run_dir, "count_rate.pdf"))
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump({"config": config, "bias_sweep": res_bias, "count_rate": res_rate}, f, indent=2)

    print(f"Saved in {run_dir}")