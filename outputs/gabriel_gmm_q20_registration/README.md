# Fixed q = 20 template registration (K = 2–9)

This folder contains the configuration, report, and summary tables from a supplementary experiment. Per-airfoil results, templates, and registration checkpoints are not included.

**This is not a controlled comparison for the main GMM results.** PCA was fitted to 400-dimensional contour coordinates here, whereas the main workflow uses 1,800-dimensional registration coefficients. Differences between the two experiments cannot be attributed to q alone.

With q fixed at 20, average Dirichlet energy was 0.0108 at K = 7 and 0.0102 at K = 8, without a sharp drop. It generally decreased as K increased, with a rise at K = 5. One target, `fx79w660a.dat`, had an invalid registration at K = 2, 7, 8, and 9.

The "variable-q" comparison in the report refers to a separate coordinate-PCA experiment, not the main registration-coefficient workflow.

The code is `archive/coordinate_pca_gmm/run_gabriel_gmm_q20_registration.py`. It needs intermediate files that are not included in this repository.
