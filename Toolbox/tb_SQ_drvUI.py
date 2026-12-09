"""
Script: tb_SQ_drvUI.py
Author: Alexander Weiser
License: TBD
Date: December 2026
AI use: Syntax, layout of the script and phrasing of the docstrings were supported by
Anthropic's Claude Opus 5.5.


Toolbox for the text files exported from the Single Quantum SNSPD driver UI: bias sweeps
("IV Curve": BC, BV1-8, C1-8, IT) and count measurements ("Counts": C1-8, BC1-8, IT, T).
Reads a file into a pandas DataFrame, computes the count rate of a channel and makes
quick-look plots.

Usage (in another script):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Toolbox"))
    import tb_SQ_drvUI as sq
    meta, df = sq.read_sq(path)
"""

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Plotting"))
import figstyle as fs


def read_sq(path, columns=None):
    """Read one file exported from the Single Quantum driver UI.

    Takes the file type and start time from the header and reads the data table;
    the timestamp column T is converted to datetime.

    Parameters
    ----------
    path : str              path of the .txt file
    columns : list of str   column keys to keep (e.g. ["C7", "IT"]); None: all columns

    Returns
    -------
    meta : dict             file, kind ("IV Curve" or "Counts"), start (datetime), n_rows
    df : pandas.DataFrame   one row per bias step (IV Curve) or counting window (Counts)

    Raises
    ------
    ValueError              if the file type in the header is unknown
    KeyError                if a key in columns is not in the file
    """
    with open(path) as f:
        lines = f.read().splitlines()
    kind = lines[3].strip()
    if kind not in ("IV Curve", "Counts"):
        raise ValueError(f"unknown file type '{kind}' in {path}")

    header_row = next(i for i, line in enumerate(lines) if line.startswith(("BC\t", "C1\t")))
    df = pd.read_csv(path, sep="\t", skiprows=header_row, index_col=False)
    if "T" in df.columns:
        df["T"] = pd.to_datetime(df["T"], format="%d-%b-%y %H:%M:%S.%f")
    if columns is not None:
        df = df[columns]

    meta = {"file": os.path.basename(path),
            "kind": kind,
            "start": datetime.strptime(lines[0].strip(), "%Y-%m-%d %H:%M:%S"),
            "n_rows": len(df)}
    return meta, df


def count_stats(df, channel):
    """Mean count rate of one channel in a counts file, with two uncertainties.

    Rate = total counts / total counting time; the error from the scatter between windows
    is compared with the shot-noise (Poisson) error.

    Parameters
    ----------
    df : pandas.DataFrame   from read_sq of a counts file (needs C<channel> and IT)
    channel : int           detector channel (1-8)

    Returns
    -------
    stats : dict            n_windows, counts_total, t_count_s, rate_Hz,
                            rate_err_scatter_Hz, rate_err_poisson_Hz

    Raises
    ------
    ValueError              if df is from an IV Curve file (column BC)
    """
    if "BC" in df.columns:
        raise ValueError("count_stats needs a Counts file, not an IV Curve file")
    C = df[f"C{channel}"].to_numpy(dtype=float)
    t_win_s = df["IT"].to_numpy(dtype=float) / 1e3

    n_windows = len(C)
    counts_total = C.sum()
    t_count_s = t_win_s.sum()
    rate_Hz = counts_total / t_count_s
    rate_err_scatter_Hz = np.std(C / t_win_s, ddof=1) / np.sqrt(n_windows)
    rate_err_poisson_Hz = np.sqrt(counts_total) / t_count_s

    return {"n_windows": n_windows,
            "counts_total": int(counts_total),
            "t_count_s": float(t_count_s),
            "rate_Hz": float(rate_Hz),
            "rate_err_scatter_Hz": float(rate_err_scatter_Hz),
            "rate_err_poisson_Hz": float(rate_err_poisson_Hz)}


def plot_sq(path, channels=None):
    """Quick-look plot of one file from the Single Quantum driver UI.

    IV Curve: (a) count rate and (b) bias voltage vs bias current. Counts: count rate vs
    time, mean rate in the legend. File name and start time as title.

    Parameters
    ----------
    path : str                path of the .txt file
    channels : list of int    channels to plot; None: all 8 channels

    Returns
    -------
    fig : matplotlib.figure.Figure
    """
    meta, df = read_sq(path)
    if channels is None:
        channels = list(range(1, 9))                                    # all 8 channels
        # channels = [ch for ch in channels if df[f"C{ch}"].any()]      # only channels with counts
    rate_Hz = {ch: df[f"C{ch}"] / (df["IT"] / 1e3) for ch in channels}

    fs.use()
    if meta["kind"] == "IV Curve":
        fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=fs.figsize(1.0, aspect=0.4))
        for ch in channels:
            ax_a.plot(df["BC"], rate_Hz[ch], color=fs.COLORS[ch - 1], label=f"channel {ch}")
            ax_b.plot(df["BC"], df[f"BV{ch}"], color=fs.COLORS[ch - 1], label=f"channel {ch}")
        ax_a.set(xlabel=r"bias current $I_\mathrm{b}$ [µA]", ylabel=r"count rate $R$ [Hz]", yscale="log", title="(a)")
        ax_b.set(xlabel=r"bias current $I_\mathrm{b}$ [µA]", ylabel=r"bias voltage $V_\mathrm{b}$ [V]", title="(b)")
        ax_b.legend()
    else:
        fig, ax = plt.subplots(figsize=fs.figsize(0.6, aspect=0.7))
        t_s = (df["T"] - df["T"].iloc[0]).dt.total_seconds()
        for ch in channels:
            stats = count_stats(df, ch)
            label = f"channel {ch}: {stats['rate_Hz'] / 1e3:.2f} ± {stats['rate_err_scatter_Hz'] / 1e3:.2f} kHz"
            ax.plot(t_s, rate_Hz[ch], color=fs.COLORS[ch - 1], marker=fs.MARKERS[0], label=label)
        ax.set(xlabel="time since first window [s]", ylabel=r"count rate $R$ [Hz]")
        ax.legend()

    for ax in fig.axes:
        ax.xaxis.set_minor_locator(AutoMinorLocator())     # unlabelled ticks between the labelled ones
    fig.suptitle(f"{meta['file']}\nstart: {meta['start']}", fontsize=7)
    return fig


if __name__ == "__main__":
    # test
    path = "/Users/alexanderweiser/Documents/TUDelft/MTP/MTP-Workplace/MTP-code/Data/rdpx_characterisation_CW/raw/roomdimmed/rdpx__DCRsweep__CW__JGR_infdB_2026-12-09--16-39-56.txt"

    meta, df = read_sq(path)
    print(meta)
    print(df.head())
    if meta["kind"] == "Counts":
        print(count_stats(df, channel=7))

    fig = plot_sq(path)
    plt.show()
