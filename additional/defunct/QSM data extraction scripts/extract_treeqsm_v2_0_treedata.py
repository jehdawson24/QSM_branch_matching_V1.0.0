#!/usr/bin/env python3
"""
Same as your original script but: if `mat_file` is set to a path,
only that file will be processed. If it's None, the script falls back
to processing all .mat files in mat_dir.
"""

import os
import glob
import numpy as np
import pandas as pd
import scipy.io

# ------------------------------------------------------------
# EDIT THESE LINES BEFORE RUNNING
mat_dir = r"D:\Jack\Raw\DATA_QSM_opt"
out_dir = r"/path/to/Wytham/Processed/treedata_2016"
# If you want to process ONLY one file, set mat_file to the full path.
# Otherwise set to None to process the whole folder.
mat_file = r"D:\Jack\Raw\DATA_QSM_opt\wytham_winter_8a-0.2-0.22-4-0.055-0.0605-2-5-1-9.mat"
# ------------------------------------------------------------

LABELS = [
    "Total Vol (litres)","Trunk Vol (litres)","Branch Vol (litres)","Total height (m)","Trunk length (m)","Total Branch Length (m)","Branch count",
    "Max Branch order","Total cylinder area (m^2)","DBH cylinder (cm)","DBH triangulation (cm)","Trunk vol cylinder (litres)","Trunk vol triangulation (litres)","Trunk length cylinder (m)",
    "Trunk length triangulation (m)","No. 1st order","No. 2nd order","No. 3rd order","No. 4th order","No. 5th order","No. 6th order",
    "Vol 1st order","Vol 2nd order","Vol 3rd order","Vol 4th order","Vol 5th order","Vol 6th order",
    "Length 1st order","Length 2nd order","Length 3rd order","Length 4th order","Length 5th order","Length 6th order"
]

if len(LABELS) != 33:
    raise SystemExit("ERROR: LABELS must contain exactly 33 entries. Edit the script.")

os.makedirs(out_dir, exist_ok=True)

# choose file list: single file if mat_file is set and exists, otherwise all .mat files in mat_dir
if mat_file:
    if not os.path.isfile(mat_file):
        raise SystemExit(f"ERROR: mat_file does not exist: {mat_file}")
    mats = [mat_file]
else:
    mats = sorted(glob.glob(os.path.join(mat_dir, "*.mat")))
    if not mats:
        raise SystemExit(f"No .mat files found in {mat_dir}")

def load_treedata(path):
    mat = scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)
    for key in ('TreeData','treedata'):
        if key in mat:
            arr = np.asarray(mat[key])
            if arr.size == 33:
                return arr.ravel().astype(float)
    for k, v in mat.items():
        if k.startswith('__'):
            continue
        try:
            arr = np.asarray(v)
            if arr.ndim == 1 and arr.size == 33:
                return arr.astype(float)
            if arr.ndim == 2 and (arr.shape == (33,1) or arr.shape == (1,33)):
                return arr.ravel().astype(float)
        except Exception:
            continue
    raise ValueError(f"No TreeData (length 33) found in {os.path.basename(path)}")

for m in mats:
    try:
        td = load_treedata(m)
    except Exception as e:
        print(f"Skipping {os.path.basename(m)}: {e}")
        continue

    df = pd.DataFrame({'Measure': LABELS, 'Value': td})
    out_path = os.path.join(out_dir, os.path.splitext(os.path.basename(m))[0] + "_treedata.csv")
    df.to_csv(out_path, index=False)
    print(f"Wrote: {out_path}")
