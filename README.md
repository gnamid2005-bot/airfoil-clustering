# Unsupervised Analysis of Aircraft Airfoil Shapes

## At a glance

- **Question:** Can clustering help us find representative airfoil shapes to use as registration templates?
- **Data:** 1,652 airfoils, each represented by 200 corresponding points.
- **Methods:** SVF registration → PCA → GMM clustering, with coordinate-based K-means as a baseline.
- **Main result:** PCA and GMM clustering of registration-derived deformation features revealed recurring airfoil shape families, and the cluster means were used as candidate registration templates. We examined four candidate numbers of templates (K = 8, 9, 10, and 11), but did not identify a single best K.
- **More:** [Research poster](poster/MARS_Leo_poster_A1_landscape.pdf) · [My contributions](#my-contributions)

This repository presents a [MARS summer research project](https://www.lancaster.ac.uk/mathematics-for-ai-in-real-world-systems/summer-internships/) on unsupervised learning for aircraft airfoil geometry. The project aims to identify groups of geometrically similar airfoils and use these groupings to guide the selection of representative registration templates. Using a dataset of 1,652 airfoils, each represented by 200 corresponding two-dimensional points, we explored registration-based deformation features, principal component analysis (PCA), K-means clustering, and Gaussian mixture models (GMMs). We compared candidate clustering configurations using statistical model-selection criteria and further evaluated potential registration templates through physical deformation measures.

The repository contains the research poster, raw and processed datasets, selected source code, model-selection and validation results, and scripts for reproducing the poster figures.

![Airfoil cluster means](figures/poster/07_airfoil_cluster_means_K01_K11.png)

## Research question

Can a collection of airfoil geometries be summarized by a small number of representative shape groups, and how sensitive are those groups to the registration template, PCA dimension, clustering model, and model-selection criterion?

The project also asks whether adding more registration templates reduces the deformation needed to align individual airfoils, and whether statistically preferred clusterings remain stable when the PCA dimension changes.

## Methods

1. Download Selig-format airfoil coordinates from the UIUC Airfoil Data Site.
2. Normalize and resample each accepted contour to 200 corresponding points.
3. Construct registration-based stationary velocity field (SVF) features using pinned airfoil contours and B-spline coefficients.
4. Apply PCA to the registration coefficient fields.
5. Apply K-means clustering to the resampled airfoil coordinates as a shape-based baseline.
6. Fit full-covariance Gaussian mixture models (GMMs) to the PCA-reduced registration coefficients across candidate numbers of clusters (K) and PCA dimensions (q).
7. Compare candidate clustering configurations using BIC, ICL, held-out log likelihood, assignment stability, cluster size, and deformation-based physical diagnostics, where applicable.
8. Examine cluster mean shapes and how membership changes across selected values of K.

## Key findings

- **Multiple shape-specific templates reduced registration deformation in this dataset.** With K-means mean templates, average Dirichlet energy fell from 0.0154 at K = 2 to 0.0057 at K = 9, and average SVF magnitude also fell at every step. The templates were computed from the same airfoils that were registered, so this does not test generalisation to unseen airfoils or identify a preferred number of templates.
- **The GMM drop near K = 8 is exploratory.** Average Dirichlet energy fell from 0.0176 at K = 7 (q = 5) to 0.0068 at K = 8 (q = 27). K and q both changed between these two points, so the drop cannot be attributed to K alone. Energy was similar across K = 8–11 (0.0068–0.0072), but q still varied and SVF magnitude was less flat. These results do not establish a threshold at K = 8 or a best K.
- **The GMM templates did not lower Dirichlet energy relative to K-means.** Over K = 2–9, where both were evaluated, K-means templates had lower average Dirichlet energy at every K. The two methods cluster different features with different objectives, so this comparison does not rank their overall clustering quality.
- **Registration-derived deformation features reveal distinct airfoil shape families.** PCA and GMM clustering of registration-derived SVF coefficients identified recurring patterns of geometric variation among the airfoils. The PCA/GMM analysis used 1,651 valid global-mean registrations (1,322 for fitting and 329 held out). Cluster-mean visualisations showed broad shape families that became more finely separated as the number of components increased.
- **Clustering results depend on model complexity.** BIC, ICL, and held-out log likelihood favoured different GMM component counts depending on the retained PCA dimension. Adjacent-dimension ARI analysis also showed changes in cluster assignments, indicating that no single clustering configuration was consistently preferred across all criteria.
* **Major shape families persist despite further subdivisions.** Cluster-mean and alluvial visualisations across K = 8–11 showed that several major shape families remained recognisable, while additional components introduced finer subdivisions and reassigned some airfoils.

Overall, this is an exploratory study. The K-means results support using multiple templates to reduce deformation within this dataset. Registration-feature GMMs are useful for exploring shape families, but their results depend on the PCA dimension, and the number of templates remains undetermined.

The poster is preserved as originally produced. Please read it with these notes:

- Its statement that deformation falls until about K = 8 and then plateaus should be read with the qualifications above.
- Section 4 says that the leftmost post-spike rule "remains under review". The project supervisor has confirmed this rule for K = 8–11.
- Section 4 also says that BIC and ICL generally increase for q = 1–10. It is the number of components they prefer that generally increases. The minimum BIC and ICL values generally decrease over this range, but values at different q should not be compared to choose q because the data dimension changes.

## My contributions

- **Research ideas:** Our initial K-means approach clustered contour coordinates and did not use deformation features. I helped propose combining clustering with registration-derived deformation features through PCA and Gaussian mixture models (GMMs).
- **Research work:** I discussed the research aims and methods with my supervisors and carried out the resulting research tasks.
- **Research poster:** I created the research poster, working on its analysis, text, and layout.
- **Code:** I developed the Python workflows for data preparation, clustering, evaluation, and figure generation with help from AI coding tools, mainly Codex.
- **Repository organization:** After the main research work, I used Claude mainly to help organize the project for this repository. This included restructuring the code, adding tests, checking the saved results, and revising the documentation, including how the findings and limitations are explained.

This project was supervised by Gabriel Diaz-Aylwin and Dr Henry Moss. The registration method and wider scientific decisions were developed within the MARS research setting. 

## Use and attribution

This repository is shared to present a research project. It has no open-source licence. Public access does not by itself give permission to reuse its contents, except as allowed by GitHub's terms or applicable law. Third-party materials remain subject to their own terms.

`references/pinned_registration.py` was written by Gabriel Diaz-Aylwin. The preprocessing and registration sections of `src/gabriel_pinned_registration.py` were transcribed from that reference. The file also includes additional validation and diagnostic code.

The raw airfoil coordinates come from the UIUC Airfoil Data Site.

## Code guide

These four programs cover the main analysis:

| Step | Program | What it does |
|---|---|---|
| 1. Prepare the data | [Dataset preparation](scripts/01_data/run_gabriel_pinned_registration_dev.py) | Builds 1,652 airfoil contours with 200 points each and calculates their global mean |
| 2. Find shape groups | [Registration, PCA, and GMM](scripts/03_registration_pca_gmm/run_gabriel_globalmean_field_pca_gmm.py) | Registers the global mean to each airfoil, applies PCA to the deformation features, and compares GMMs across K and q |
| 3. Evaluate templates | [Template registration for K = 8–11](scripts/04_template_evaluation/run_gabriel_big_registration_k8_k11.py) | Uses cluster means as templates and measures the deformation needed to match each airfoil |
| 4. Check stability | [Cluster stability](scripts/05_stability/run_gabriel_task2_assignment_consistency_refit.py) | Measures how consistent the groups are as the PCA dimension q changes |

Some file names reflect how the project developed. `gabriel` generally refers to work using the 200-point airfoil representation based on Gabriel Diaz-Aylwin's reference code. It does not mean that Gabriel wrote those files. `task2` is an internal name for the stability analysis. Some report text in the code and saved reports is in Chinese.

See the [code map](docs/CODE_MAP.md) for the other programs and their dependencies.

## Repository structure

```text
.
├── src/                             # Shared preprocessing and registration code
├── scripts/
│   ├── 01_data/                     # Download data and build the 1,652-contour dataset
│   ├── 02_kmeans/                   # K-means fits and stability
│   ├── 03_registration_pca_gmm/     # Global-mean registration, PCA, and GMM grid
│   ├── 04_template_evaluation/      # Template registration and deformation metrics
│   ├── 05_stability/                # Stability across q and membership across K
│   └── 06_figures/                  # Poster-figure reproduction
├── archive/                         # Earlier, alternative, and exploratory experiments
├── data/                            # Raw UIUC files and processed NumPy datasets
├── outputs/                         # Saved tables, labels, templates, audits, and model artifacts
├── figures/
│   ├── poster/                      # Preserved poster figures
│   └── generated/                   # Figures redrawn by the reproduction script
├── poster/                          # A1 research poster
├── references/                      # Reference registration implementation
├── tests/
└── docs/                            # Code map, figure provenance, validation, and file moves
```

Start with [docs/CODE_MAP.md](docs/CODE_MAP.md). If you are looking for a file from the earlier layout, see [docs/FILE_MOVES.md](docs/FILE_MOVES.md). Run all commands from the repository root.

## Data

The original UIUC archive and its extracted `.dat` files are included under `data/airfoils/raw/`. Two processed datasets are retained because they were used at different stages:

- `data/airfoils/processed/airfoils_n100_seed0.npz`: 1,654 airfoils used by the earlier direct-coordinate K-means experiment.
- `data/airfoils/processed_gabriel/airfoils_pinned_arclength_n200.npz`: 1,652 airfoils used by the main registration, PCA, GMM, and downstream shape analyses.

See [data/README.md](data/README.md) for provenance, array contents, filtering, and checksums.

## Recreating the poster figures

Create an environment and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then run:

```bash
python scripts/06_figures/reproduce_poster_figures.py
```

The pinned versions were checked with Python 3.13.9.

The script redraws the poster charts from saved CSV/NPY/NPZ artifacts and writes them to `figures/generated/`. It leaves saved outputs unchanged. It does not rerun registration or refit PCA/GMM models. The main analysis programs are in `scripts/`, with shared code in `src/`. Earlier experiments are kept in `archive/` for inspection.

Run the tests and check the saved files with:

```bash
python -m unittest discover -s tests -v
shasum -a 256 -c data/checksums.sha256
shasum -a 256 -c ARTIFACTS.sha256
```

See [docs/VALIDATION.md](docs/VALIDATION.md) for what these checks cover.

## Scope of the included outputs

The repository includes the data and scientific artifacts needed to inspect the analysis and recreate the poster figures: model-selection grids, PCA state, the global-mean coefficient matrix, assignments, templates, summary tables, audits, and figure inputs.

Per-airfoil registration checkpoint directories and the ten large branch-level coefficient matrices are not included. They were approximately 1 GB of mechanically generated intermediate files and are not inputs to the poster plotting scripts. Their generation code, configurations, summaries, and validation reports are included.

A supplementary fixed q = 20 experiment is summarised in [outputs/gabriel_gmm_q20_registration](outputs/gabriel_gmm_q20_registration/README.md). It used coordinate PCA rather than registration coefficients, so it is not a controlled comparison for the main GMM results.

## Limitations

- The early K-means inertia figure uses 1,654 airfoils, while the main Gabriel pipeline uses 1,652 airfoils selected through a separate validation procedure. Results from these two datasets should not be treated as if they came from an identical sample.
- The global-mean registration of `fx79w660a.dat` was diagnostically invalid, so it was excluded from the 1,651-row coefficient matrix and its 1,322/329 fitting/held-out split. Its saved registration was later projected and assigned by the fitted GMMs, so the assignments, template means, and cluster figures cover all 1,652 airfoils.
- The combined `K=2–11` deformation figure uses two q-selection rules. K = 8–11 use the leftmost post-spike rule, which the project supervisor has confirmed. It skips the initial rise in the preferred number of components. The code implements it as the smallest q > 10 at which BIC or ICL selects that K (q = 27, 14, 17, 15). The exploratory K = 2–7 extension instead searches the full range from q = 1 (q = 1, 89, 5, 3, 2, 5). The full-range rule would give the same q for K = 8 and K = 10, but q = 7 for K = 9 and q = 6 for K = 11. The rule difference therefore does not explain the drop from K = 7 to K = 8, but q still changes from 5 to 27. Separating the effects of K and q requires registration-coefficient GMMs compared across K at the same fixed q values, with repeated clustering seeds.
- Error bars on the deformation figures show variation across airfoils. They do not include uncertainty from refitting clusters or changing q.
- BIC, ICL, held-out likelihood, cluster stability, and physical deformation cost answer different questions and need not select the same model.
- Deformation energy and SVF magnitude are registration diagnostics, not lift, drag, or other aerodynamic measurements.
- The repository supports reproducing the poster figures from saved analysis outputs. The full registration pipeline is computationally intensive and has not been independently rerun end-to-end in a fresh environment.

## Poster

The full poster is available at [poster/MARS_Leo_poster_A1_landscape.pdf](poster/MARS_Leo_poster_A1_landscape.pdf).

