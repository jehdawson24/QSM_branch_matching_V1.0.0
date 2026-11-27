# %%
"""
Jupyter notebook: extract_treeqsm_branch_metrics_patched.ipynb
Purpose: Load TreeQSM-style .mat files and extract per-branch metrics into a single CSV.

This patched version uses the cylinder START coordinates (`Sta`) for branch height (Z-start),
not the cylinder center. It avoids using `Cen` at all for height extraction.

Expected MAT variables (adjust FIELD_NAMES if your file uses different mnemonics):
- Rad  : radii of cylinders (n_cyl x 1 double)
- Sta  : start points of cylinders (n_cyl x 3 double) (columns: X, Y, Z)
- Len  : lengths of cylinders (n_cyl x 1 double)
- FCB  : first cylinders of the branches (n_branch x 1 double) (MATLAB 1-based indices)
- BOrd : branch order (n_branch x 1 double)
- BVol : volumes of the branches (n_branch x 1 double)
- CPar : parent cylinder of each branch (n_branch x 1 double) (MATLAB 1-based, 0 or NaN means none)

Outputs (per branch):
- source_file
- branch_idx (1-based branch index to match MAT)
- branch_order
- height_first_cyl (Z start coordinate from Sta)
- cumul_volume_from_first_cyl (BVol)
- diameter_first_cyl (2 * Rad[FCB])
- parent_diameter_at_branch_height (2 * Rad[CPar])
- trunk_dbh (2 * Rad at Z ~ 1.3 m on main stem; NaN if not found)

Notes:
- Uses only scipy.io.loadmat. Will raise if file is v7.3 HDF5.
- Be sure FIELD_NAMES match your MAT variables.
"""

# %%
# Imports
import os
import glob
import numpy as np
import pandas as pd
from scipy import io as sio

# %%
# --------- USER SETTINGS (edit these) ----------
INPUT_FOLDER = r"D:\Jack\Wytham\2015\Testing\Inputs\large_tree_ex"   # folder containing your .mat files
# Directory where per-mat CSVs will be written
OUTPUT_FOLDER = r"D:\Jack\Wytham\2015\Testing\Outputs"
BREAST_HEIGHT = 1.3            # meters (change if units differ)
# If your files use different mnemonics, change these names
FIELD_NAMES = {
    'rad': 'Rad',    # radii of cylinders
    'sta': 'Sta',    # start points (n x 3)
    'len': 'Len',    # lengths of cylinders
    'fcb': 'FCB',    # first cylinder indices per branch (1-based)
    'bord': 'BOrd',  # branch order per branch
    'bvol': 'BVol',  # branch volumes per branch
    'cpar': 'CPar'   # parent cylinder index per branch (1-based)
}
# ------------------------------------------------

# %%
# Minimal scipy-only MAT loader

def _clean_scipy_mat(mat):
    if not isinstance(mat, dict):
        return mat
    for k in ('__header__', '__version__', '__globals__'):
        mat.pop(k, None)
    return mat


def load_mat(path):
    """Load a .mat file using scipy only. Raises any exceptions from scipy.loadmat."""
    mat = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    return _clean_scipy_mat(mat)

# %%
# Array helpers

def as_np(x):
    if x is None:
        return None
    return np.asarray(x)


def as_1d(x):
    x = as_np(x)
    if x is None:
        return None
    if x.ndim == 0:
        return x.reshape(1)
    if x.ndim > 1 and 1 in x.shape:
        return x.ravel()
    if x.ndim == 2 and x.shape[1] == 1:
        return x[:,0]
    return x.ravel()


def get_var(mat, name):
    if name not in mat:
        raise KeyError(f"Variable '{name}' not found in MAT file. Available keys: {list(mat.keys())}")
    return mat[name]

# %%
# Core extraction using Sta (start of cylinder) for height

def extract_from_mat_dict(mat):
    """Extract branch-level metrics using Sta for cylinder start (height)."""
    # map field names
    rad_name = FIELD_NAMES['rad']
    sta_name = FIELD_NAMES['sta']
    len_name = FIELD_NAMES['len']
    fcb_name = FIELD_NAMES['fcb']
    bord_name = FIELD_NAMES['bord']
    bvol_name = FIELD_NAMES['bvol']
    cpar_name = FIELD_NAMES['cpar']

    # load required vars
    rad = as_1d(get_var(mat, rad_name)).astype(float)          # n_cyl
    sta = as_np(get_var(mat, sta_name)).astype(float)          # n_cyl x 3
    leng = as_1d(get_var(mat, len_name)).astype(float)         # n_cyl
    fcb = as_1d(get_var(mat, fcb_name))                        # n_branch (MATLAB 1-based)
    bord = as_1d(get_var(mat, bord_name))                      # n_branch
    bvol = as_1d(get_var(mat, bvol_name))                      # n_branch
    cpar = as_1d(get_var(mat, cpar_name))                      # n_branch (MATLAB 1-based)

    # validations
    n_cyl = rad.shape[0]
    if sta.ndim != 2 or sta.shape[1] < 3:
        raise ValueError(f"Sta must be (n_cyl x 3). Found shape {getattr(sta,'shape',None)}")
    if not (sta.shape[0] == n_cyl and leng.shape[0] == n_cyl):
        raise ValueError("Mismatch in cylinder counts between Sta/Len/Rad")

    # Convert MATLAB 1-based indices to 0-based indices; treat 0/nan as -1 (no index)
    def mat_to_idx_array(mat_idx):
        arr = np.asarray(mat_idx)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        idxs = []
        for x in arr.ravel():
            try:
                if np.isnan(x) or x == 0:
                    idxs.append(-1)
                else:
                    idxs.append(int(x) - 1)
            except Exception:
                idxs.append(-1)
        return np.array(idxs, dtype=int)

    fcb_idx = mat_to_idx_array(fcb)
    cpar_idx = mat_to_idx_array(cpar)

    # Build branch rows
    n_branch = len(fcb_idx)
    rows = []
    for i in range(n_branch):
        bid = i + 1
        bo = float(bord[i]) if not np.isnan(bord[i]) else np.nan

        hz = np.nan
        diam_first = np.nan
        if 0 <= fcb_idx[i] < n_cyl:
            hz = float(sta[fcb_idx[i], 2])         # Z start coordinate
            diam_first = float(2.0 * rad[fcb_idx[i]])

        cumul_vol = float(bvol[i]) if not np.isnan(bvol[i]) else np.nan

        parent_diam = np.nan
        if 0 <= cpar_idx[i] < n_cyl:
            parent_diam = float(2.0 * rad[cpar_idx[i]])

        rows.append({
            'branch_idx': bid,
            'branch_order': bo,
            'height_first_cyl': hz,
            'cumul_volume_from_first_cyl': cumul_vol,
            'diameter_first_cyl': diam_first,
            'parent_diameter_at_branch_height': parent_diam
        })

    # Estimate trunk DBH using branches with min branch order (often 0)
    try:
        min_order = np.nanmin(bord)
    except Exception:
        min_order = 0

    trunk_cyl_indices = [fcb_idx[i] for i in range(n_branch)
                         if (not np.isnan(bord[i]) and bord[i] == min_order and 0 <= fcb_idx[i] < n_cyl)]
    trunk_dbh = np.nan
    if len(trunk_cyl_indices) > 0:
        unique_idx = np.unique([int(x) for x in trunk_cyl_indices if x >= 0])
        if len(unique_idx) > 0:
            z_vals = sta[unique_idx, 2]  # use start Z values for trunk
            idx = np.argmin(np.abs(z_vals - BREAST_HEIGHT))
            chosen_cyl = unique_idx[idx]
            trunk_dbh = float(2.0 * rad[chosen_cyl])

    df = pd.DataFrame(rows)
    return df, trunk_dbh

# %%
# Main loop: process all .mat files in input folder

all_rows = []
mat_files = glob.glob(os.path.join(INPUT_FOLDER, '*.mat'))
if len(mat_files) == 0:
    print('No .mat files found in', INPUT_FOLDER)
else:
    for fpath in mat_files:
        print('Processing:', fpath)
        try:
            mat = load_mat(fpath)
        except Exception as e:
            print('  Failed to load MAT:', e)
            continue
        try:
            df_branch, trunk_dbh = extract_from_mat_dict(mat)
        except Exception as e:
            print('  Failed to extract branch metrics:', e)
            continue
        try: 
            sta_arr = as_np(get_var(mat, FIELD_NAMES['sta'])).astype(float)
            if sta_arr.ndim == 2 and sta_arr.shape[1] >= 3:
                base_z = float(np.nanmin(sta_arr[:, 2]))   # lowest start-Z across all cylinders
            else:
                base_z = np.nan
        except Exception:
            base_z = np.nan
            continue
        df_branch['height_first_cyl_m'] = df_branch['height_first_cyl'] - base_z
        df_branch['trunk_dbh'] = trunk_dbh
        df_branch['branch_diam_to_dbh_ratio'] = (df_branch['diameter_first_cyl'] / df_branch['trunk_dbh'])
        df_branch['branch_diam_to_parent_ratio'] = (df_branch['diameter_first_cyl'] / df_branch['parent_diameter_at_branch_height'])
        df_branch.replace([np.inf, -np.inf], np.nan, inplace=True)

        # store tuple (source_mat_path, dataframe) so we can save per-source reliably
        all_rows.append((fpath, df_branch))

        # Ensure output folder exists
        os.makedirs(OUTPUT_FOLDER, exist_ok=True)

        # Save each mat file's branch table to a separate CSV using the requested naming scheme
        for mat_path, df_branch in all_rows:
            mat_basename = os.path.basename(mat_path)
            # desired name: everything after 'wytham_winter_' + '_branch_metrics.csv'
            if 'wytham_winter_' in mat_basename:
                suffix = mat_basename.split('wytham_winter_', 1)[1]
                # strip file extension if present
                suffix = os.path.splitext(suffix)[0]
            else:
                # fallback to using the basename without extension
                suffix = os.path.splitext(mat_basename)[0]
            out_name = suffix + '_branch_metrics.csv'
            out_path = os.path.join(OUTPUT_FOLDER, out_name)

            # add source_file column (basename) if not present
            if 'source_file' not in df_branch.columns:
                df_branch['source_file'] = mat_basename

            # reorder columns consistently where possible
            cols = ['source_file','branch_idx','branch_order','height_first_cyl',
                    'height_first_cyl_m','cumul_volume_from_first_cyl','diameter_first_cyl','parent_diameter_at_branch_height',
                    'trunk_dbh','branch_diam_to_dbh_ratio','branch_diam_to_parent_ratio']
            cols = [c for c in cols if c in df_branch.columns]
            df_branch = df_branch[cols]

            df_branch.to_csv(out_path, index=False)
            print('Saved per-file CSV to', out_path)
    else:
        print('No branch data extracted.')

# End of notebook

# %%
