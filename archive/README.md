# Archived experiments

These programs record the development of the project. They are not needed to redraw the poster figures. Many require intermediate outputs that are not included in this repository, so they are kept for inspection and are not expected to run as they are.

| Folder | Contents |
|---|---|
| `early_airfoil/` | Early coordinate-based PCA/GMM, registration, LDDMM, and template-number experiments on the 1,654-airfoil dataset |
| `coordinate_pca_gmm/` | PCA/GMM on 400-dimensional contour coordinates, including the fixed q = 20 template registrations |
| `kulfan/` | Experiments with an eight-coefficient Kulfan/CST representation. The coefficient convention is a working choice that has not been confirmed with the project supervisor |
| `registration_followups/` | Second-stage PCA/GMM, audits, and additional cluster plots |
| `synthetic_shapes/` | PCA/GMM checks on synthetic closed curves |
| `bunny_registration/` | 3D cube-to-bunny registration experiments, separate from the airfoil study |
| `job_control/` | Benchmarking and scripts used to resume long runs |

## Programs with missing modules

These six programs depend on modules from a separate 3D registration project (`data.py`, `losses.py`, `svf.py`, and `train.py`) that are not part of this repository, so they cannot be imported here:

- all five programs in `bunny_registration/`
- `early_airfoil/validate_airfoil_registration.py`
