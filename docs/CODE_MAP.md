# Code map

The numbered folders under `scripts/` follow the main research workflow. Run commands from the repository root.

## Data acquisition and preprocessing

- `scripts/01_data/download_airfoils.py`: downloads and safely extracts the UIUC coordinate archive.
- `src/airfoil_data.py`: parses, normalizes, and resamples the earlier direct-coordinate representation.
- `src/gabriel_pinned_registration.py`: Gabriel-format parsing, pinned resampling, contour validation, SVF registration, and diagnostics.
- `scripts/01_data/run_gabriel_pinned_registration_dev.py`: constructs and validates the 1,652-contour Gabriel dataset.
- `references/pinned_registration.py`: retained reference implementation used by the source-faithfulness checks.

## K-means analysis

- `scripts/02_kmeans/run_airfoil_kmeans.py`: direct-coordinate K-means workflow.
- `scripts/02_kmeans/run_airfoil_kmeans_stability.py`: multi-seed K-means stability and inertia figures for the 1,654-sample dataset.
- `scripts/02_kmeans/run_gabriel_pinned_kmeans_r200.py`: repeated K-means fits on the 1,652 Gabriel representation.
- `scripts/02_kmeans/analyse_airfoil_kmeans_modal_assignments_r200.py`: modal-partition analysis.
- `scripts/04_template_evaluation/run_gabriel_modal_kmeans_registration.py`: registration to cluster-mean K-means templates and deformation diagnostics.

## Registration-field PCA and GMM analysis

- `scripts/03_registration_pca_gmm/run_gabriel_globalmean_field_pca_gmm.py`: global-mean registration coefficients, training-only PCA, GMM grid, BIC, ICL, and held-out likelihood.
- `scripts/04_template_evaluation/run_gabriel_big_registration_k2_k7_full_leftmost.py`: selected `K=2–7` GMM-template branches.
- `scripts/04_template_evaluation/run_gabriel_big_registration_k8_k11.py`: selected `K=8–11` GMM-template branches.
- `scripts/04_template_evaluation/coordinator_gabriel_big_registration_k2_k7_full_leftmost.py`: combines the branch summaries and creates the physical-cost figure.
- `scripts/05_stability/run_gabriel_task2_assignment_consistency_refit.py`: fixed-`K` assignment stability across PCA dimensions.

## Shape interpretation and poster figures

- `scripts/06_figures/plot_gabriel_airfoil_clusters_k1_k11.py`: cluster mean geometry across `K=1–11`.
- `scripts/05_stability/analyze_gabriel_cross_k_cluster_evolution.py`: contingency and movement analysis across `K=8–11`.
- `scripts/06_figures/revise_gabriel_sankey_lineage_colours.py`: final alluvial/Sankey rendering.
- `scripts/06_figures/reproduce_poster_figures.py`: lightweight entry point for recreating the poster figures from saved artifacts.

## Auxiliary programs

These four programs stay beside the workflow they support, but the poster figures do not depend on them.

- `scripts/04_template_evaluation/analyse_gabriel_big_registration_energy_magnitude.py`: further analysis of deformation energy and magnitude for `K=8–11`.
- `scripts/04_template_evaluation/status_gabriel_big_registration_k2_k7_full_leftmost.py`: progress display for the `K=2–7` registration run.
- `scripts/05_stability/analyse_gabriel_cross_k_assignment_stability.py`: comparison of assignments across `K` at the same PCA dimension.
- `scripts/06_figures/plot_gabriel_airfoil_clusters_k1_k11_with_members.py`: alternative cluster-mean figure that also shows the cluster members.

## Main programs that read earlier results

Two main programs read results from archived experiments. The result folders below are not included in this repository, so neither program can be rerun from start to finish using only the included files. Redrawing the poster figures from the saved results is not affected.

### Adjacent-q ARI

`scripts/05_stability/run_gabriel_task2_assignment_consistency_refit.py` reads:

- `outputs/gabriel_kulfan8_gmm/`, created by `archive/kulfan/run_gabriel_kulfan8_gmm.py`
- `outputs/gabriel_kulfan8_gmm_k30/`, created by `archive/kulfan/run_gabriel_kulfan8_gmm_k30.py`

The adjacent-q ARI values in the poster compare PCA-SVF assignments only; Kulfan assignments are not used to calculate them. The same program also compares PCA-SVF with Kulfan, and it reads the Kulfan files before writing `adjacent_q_ari.csv`. It therefore stops before writing that table if those files are missing.

### The 1,652-contour dataset

The `prepare` phase of `scripts/01_data/run_gabriel_pinned_registration_dev.py` reads:

- `outputs/airfoil_registration_improvement/development_subset/`, created by `archive/early_airfoil/run_airfoil_registration_improvement.py`: the indices and filenames of the development cases, checked against a fixed list and matched to the new dataset
- `outputs/airfoil_registration_improvement_stage2/direct_coordinate_mean/coordinates.npy`, created by `archive/early_airfoil/run_airfoil_registration_improvement_stage2.py`: the earlier mean, used only for a file hash that checks it has not changed

Neither input is used to calculate the 1,652 contours or their global mean. The contours come from the raw coordinate files, and the mean is calculated from those contours. However, `prepare` stops at the start if the earlier mean is missing. If only the development-case files are missing, it stops after saving the contours but before saving the global mean. The resulting dataset and global mean are included under `data/airfoils/processed_gabriel/`.

## Additional research code

`archive/` holds earlier, alternative, and exploratory work, including analyses used to check or extend the main workflow. See [archive/README.md](../archive/README.md) for the contents and known limitations.

Some scripts need large intermediate outputs that are not included in this repository. Only the poster-figure workflow is set up to run directly from the included files.
