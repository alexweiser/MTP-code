MTP-code
========

Python code for the Master Thesis Project (Applied Physics, TU Delft):
"Effects of Atmospheric Turbulence on the Detection Performance and Throughput
of an SNSPD Array for Laser Satellite Communication".
Contains simulations and analysis scripts.


Owner and point of contact
--------------------------
Alexander Weiser (alexander.weiser@outlook.at)
Supervisors: Dr. Iman Esmaeil Zadeh (QuPSI, Faculty of Applied Sciences),
             Dr.ir. Rudolf Saathof (FSOC, Faculty of Aerospace Engineering)


Directory contents
------------------
MTP-code/
  README.txt            This file
  requirements.txt      Python packages needed to run the code
  Turbulence_Propagation_Simulation/
    TPSimulation.py     Split-step propagation of a plane wave from the satellite through
                        the turbulent atmosphere (HV5/7 Cn2 profile, phase screens,
                        angular-spectrum propagation) onto the telescope focal plane.
                        Saves the pupil and focal field of every realisation to one .h5 file.
    TPSim_Analysis.py   Validation of the simulation: statistics over the realisations,
                        per simulation pixel, compared with theory and with
                        Saathof and Zadeh (2025). Optional tip-tilt correction.
  Single_Pixel/
    px_scintillation.py Synthetic scintillation seen by one SNSPD pixel (SQ1): p(u) and
                        time series per case; per repetition rate, mean click probability,
                        pixel efficiency and slot errors (P_out, P_in) under scintillation;
                        live view along u(t); exports the time series for the VOA.
    px_sequence.py      Slow-motion replay of one exported time series on the VOA (SQ1,
                        dynamic check): bins u(t) into levels, attenuation per level
                        (clipped to the VOA range), lab times; optionally plays them with
                        the driver. Local only (git-ignored: contains lab network details).
    rdpx_charCW.py      CW characterisation of one SNSPD pixel from Single Quantum UI files:
                        efficiency vs bias current (Autebert 2020, Eq. 2) and recovery time
                        from the count rate vs photon rate (Monte Carlo of Autebert 2020).
  Toolbox/              Functions used by several scripts
    tb_SQ_drvUI.py      Reads the text files exported from the Single Quantum driver UI
                        ("IV Curve" and "Counts"): read_sq (table, header info, UI settings),
                        count_stats (mean count rate of one channel, with errors), rates_Hz
                        (count rate per row), pcr (photon count rate = light minus dark),
                        plot_sq (quick-look plot of one file).
  other/
    JGROA1_calibrationtable.py  Calibration of the JGR OA1 VOA from power-meter data:
                        real vs set attenuation, polynomial fit on a 0.01 dB grid.
  Drivers/              Instrument drivers (drv_<device>.py), not in this repository
                        (git-ignored: they contain lab network details). Lab scripts
                        (e.g. the VOA playback in Single_Pixel/) import them, so they
                        only run where Drivers/ exists, i.e. on the QuPSI lab PC.
  Plotting/             Common style for all thesis figures (see Plotting/HOWTO.md)
    thesis.mplstyle     matplotlib style
    figstyle.py         use(), figsize(), COLORS, MARKERS, GREY (look only; scripts
                        plot and save themselves)
    example_figstyle.py template plotting script with dummy data
    fonts/              TeX Gyre Heros .otf files (thesis font, GUST Font License)


Usage
-----
1. Create the virtual environment and install the packages (macOS):
     python3 -m venv MTPvenv
     source MTPvenv/bin/activate
     pip install -r requirements.txt

2. Data is not stored in this repository. Measurement data lives on the QuPSI U:drive.
   Output of the scripts is written to a local folder Data/ (git-ignored). Its path is set
   by DATA_DIR at the top of each script: change it to your own folder before running.

3. All settings are in the dictionary `config` at the top of each script (units in the
   key names); there are no command-line options. Run from the MTP-code folder.

   a) Simulation
        python Turbulence_Propagation_Simulation/TPSimulation.py
      Main settings: target_D_over_r0 (0, 2, 8), n_realisations, master_seed.
      Writes one file per run to Data/OUTPUT_TPSimulation/:
        TPSimulation__model_<Cn2 model>__Dr0_<D/r0>__M_<realisations>__seed_<seed>__<date_time>.h5
      One realisation takes about 0.3-0.4 s; 4000 realisations give about 4 GB.

   b) Analysis
        python Turbulence_Propagation_Simulation/TPSim_Analysis.py
      Reads the newest .h5 file for each D/r0 in D_over_r0_cases (0 is needed as the
      reference). Main settings: n_realisations_max, tip_tilt_correction.
      Prints per D/r0 the pupil and power scintillation index, the Strehl ratio and the
      focal/pupil power, each next to its theory value. Saves the figures and
      results.json to a new subfolder of Data/OUTPUT_TPSim_Analysis/:
        Analysis_Run__model_<model>__Dr0_<D/r0 list>__M_<M>__tiptilt_<on/off>__<date_time>/

   c) Single pixel under scintillation (SQ1)
        python Single_Pixel/px_scintillation.py
      Main settings: cases (distribution and sigma_R2 per case), f_c_Hz, duration_s,
      seed, pointing, sweep_dir (folder with P_click__frep_<f_rep>Hz.csv and
      P_out__frep_<f_rep>Hz.csv; None: placeholder detector). One run takes about 10 s.
      Prints the cases, the checks of the time series, the attenuation range per series
      (VOA), per repetition rate the mean click probability, the change of P_out by
      scintillation and the range check, and the live view at live_n_mean, live_f_rep_Hz.
      Saves results.json, the figures pdf_cases, series_cases, click_curves__frep_<f_rep>Hz
      and live__<case>__n_<n>__frep_<f_rep>Hz, and (save_sequences) sequence_<case>.csv
      (t_s, u, delta_A_dB) to a new subfolder of Data/OUTPUT_px_scintillation/:
        Run__fc_<f_c>Hz__pointing_<on/off>__seed_<seed>__<date_time>/

   d) Slow-motion replay on the VOA (SQ1, dynamic check)
        python Single_Pixel/px_sequence.py
      Reads sequence_<case>.csv from the newest px_scintillation run (or run_dir).
      Main settings: case, t_start_s, duration_s, bin_s, A_mean_dB, voa, dwell_s, play.
      Saves levels.csv (step, t_sim_s, t_lab_s, u, u_played, A_dB, clipped),
      results.json and levels.png to a new subfolder of Data/OUTPUT_px_sequence/:
        Run__<case>__bin_<bin>ms__dwell_<dwell>s__<date_time>/
      With play = True (lab PC only, asks before it starts) it steps the VOA through the
      levels and saves play_log.csv (step, t_lab_s, t_set_s, A_dB, A_read_dB, unix_time_s).

   e) Quick look at a Single Quantum UI file
        python Toolbox/tb_SQ_drvUI.py
      Set the file in `path` at the bottom of the script. Prints the header info, the first
      rows and the count rate of channel 7, and shows the plot. In other scripts, import it
      (see the top of the file).

   f) JGR OA1 calibration table
        python other/JGROA1_calibrationtable.py
      Reads the power-meter csv (set_atten_dB, P_W, std_W) given in `config` and saves
      <name>__computed.csv and <name>__calibration.csv (A_set_dB, A_true_dB) to
      Data/JGR_calibration/OUTPUT_jgr_calibration/.

   g) CW characterisation of a single pixel
        python Single_Pixel/rdpx_charCW.py
      Reads the bias sweeps (light and dark count rate), the attenuation sweep and the dark
      count rate at I_b from raw_dir. Main settings: channel, I_b_uA, I_fit_max_uA, Phi0_Hz
      (placeholder until the power calibration). One run takes about 20 s.
      Prints the Eq. 2 fit (I0, dI, eta(I_b)/eta_max) and the recovery results (tau, t50,
      relative efficiency at the highest count rate). Saves results.json, bias_sweep.pdf and
      count_rate.pdf to a new subfolder of Data/rdpx_characterisation_CW/OUTPUT_rdpx_charCW/:
        Run__<date_time>/


Tests
-----
   For the simulation, remove the "#" before run_checks(config) at the end of
   TPSimulation.py. It runs one realisation, checks the diffraction-limited spot, the
   propagation without phase screens (|E| = 1, flat phase) and the pupil scintillation
   index, and shows the images.

   px_scintillation.py checks itself on every run: the mean click probability for an
   exponential p(u) is compared with its closed form (self-test), and every time series
   is compared with its model (mean, scintillation index, correlation time).
   With the placeholder detector, P_out is constant, so the "P_out change" column must be
   about 0 (integration tolerance 1e-7): this checks the slot-error weighting.
