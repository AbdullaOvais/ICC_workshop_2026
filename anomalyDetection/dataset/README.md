# README.md

# DBSCAN Visualization

This project runs a Python script (`visualization_dbscan.py`) for visualizing DBSCAN clustering results.
It sets environment variables to control the number of threads used by OpenBLAS and OpenMP for better
performance and reproducibility.

## How to Run
From the project root directory, run:

```bash
export OPENBLAS_NUM_THREADS=4
export OMP_NUM_THREADS=4
python3 visualization_dbscan.py
```
Or in a single command:
```bash
export OPENBLAS_NUM_THREADS=4 && export OMP_NUM_THREADS=4 python3 visualization_dbscan.py
```
## Notes

1. OPENBLAS_NUM_THREADS and OMP_NUM_THREADS limit the number of CPU threads used by numerical libraries.

2. You can change the value (4) depending on the number of CPU cores available on your machine.