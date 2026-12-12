- MATLAB R2021b is used for all experiments. Run the scripts from this directory. The driver scripts call the corresponding experiment functions and helper functions in the same directory.

- Section 5.1.1, Parameter tuning for beta and q: run `driver_exp1_betaq(2000,2000,50)` and `driver_exp1_betaq(200,2000,50)` for the underdetermined and overdetermined systems, respectively. The driver calls `exp1_betaq.m` and `plot_exp1_betaq.m`.

- Section 5.1.2, Parameter tuning for gamma: run `driver_exp1_gamma.m`. Set `n=2000` and `n=200` for the two matrix dimensions, and set `gamma_values=[0.001,0.01,0.05,0.1,0.5,1,10]`. The driver calls `exp1_gamma.m` and saves the results and plots.

- Section 5.2.1, Noisy linear systems: run `driver_exp5_noise.m`. For 1% noise, set `noiselev=0.01` and `target_error=1e-2`; for 5% noise, set `noiselev=0.05` and `target_error=1e-1`. The driver calls `exp5_noise.m`.

- Section 5.2.2, Corrupted linear systems: run `driver_exp5_corrupt.m`. Use `target_error=1e-6` for the underdetermined systems and `target_error=1e-4` for the overdetermined systems. The driver calls `exp5_corrupt.m`.

- Section 5.2.3, Stopping rules: run `example_noise.m` for the noisy systems and `example_corrupt.m` for the corrupted systems. These scripts train and compare the monotone-error (ME) and discrepancy-principle (DP) stopping rules.

- Section 5.3.1, Exact linear systems: run `driver_exp4_suite_uncorrupt.m`. Change the input file to `ash219.mat`, `Trefethen_300.mat`, `Trefethen_700.mat`, or `flower_5_1.mat` to reproduce the four test matrices. The driver calls `exp4_suite_uncorrupt.m`.

- Section 5.3.2, Corrupted linear systems: run `driver_exp4_suite_corrupt.m`. Change the input file to `ash219.mat`, `ash608.mat`, or `Franz1.mat`; set `num_repeats=50`. The driver calls `exp4_suite_corrupt.m`.

- Section 5.4, Tomographic reconstruction: run `ct_reconstruction_experiment.m` with `N=30`, `maxiter=10000`, and `num_trials=50`. This experiment uses `paralleltomo.m` and `phantomgallery.m`; it saves the trial results and reconstruction figures.
