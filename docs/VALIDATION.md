# Repository validation

This file records checks on the repository. Passing these checks does not mean the full analysis has been reproduced from scratch.

## Checks after reorganization (28 November 2026)

The following commands completed successfully in a separate copy of the repository, using Python 3.13.9 and the package versions in `requirements.txt`. The packages came from an existing environment. A fresh installation was not tested.

```bash
python scripts/06_figures/reproduce_poster_figures.py
python -m compileall -q src scripts archive tests
python -m unittest discover -s tests -v
shasum -a 256 -c data/checksums.sha256
shasum -a 256 -c ARTIFACTS.sha256
```

- Both checksum lists passed before and after the figures were redrawn. The figure script changed only files in `figures/generated/`.
- Ten of the 11 redrawn figures matched the included versions pixel for pixel. Figure 05 was one pixel different in width. The code from before the reorganization produced the same version of Figure 05 in this environment, so the reorganization did not cause the difference.
- All ten unit tests passed. Seven cover contour resampling, deformation metrics, the B-spline velocity field, BIC/ICL, saved sample counts, and q-selection rules. The other three cover job-name matching.
- Of the 79 Python programs in `src/`, `scripts/`, and `archive/`, 73 loaded successfully. The other six need modules that are not in this repository. See [archive/README.md](../archive/README.md). Loading a program does not run its analysis.

## Checksum coverage

`data/checksums.sha256` covers the data files. `ARTIFACTS.sha256` covers saved outputs, poster figures, the poster, and the reference implementation. Checksums for files already in the list were kept, not recalculated. Four files from the fixed q = 20 experiment were added. Code is tracked by Git, and regenerated figures can vary by environment, so neither is included in `ARTIFACTS.sha256`.

## Not checked

Registration, PCA, and the full GMM grid were not rerun. The unit test fits only a small synthetic GMM. These checks do not resolve the q-selection question or show that K caused the drop near K = 8. See the limitations in the [main README](../README.md#limitations).

## Earlier checks (19 November 2026)

When the repository was first assembled, the figure script ran successfully, the three tests present at the time passed, and poster figures were traced to their source files and plotting code. Raw and processed data were copied without changing the originals. The two dataset sizes (1,654 and 1,652) were documented separately. Large per-airfoil registration checkpoints were excluded.
