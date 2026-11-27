#!/usr/bin/env python3
import os
import glob
import numpy as np
import scipy.io
import pandas as pd

def _as_array(x):
    """Simple helper: return squeezed numpy array or None."""
    if x is None:
        return None
    a = np.asarray(x)
    # unwrap single-element object wrappers
    while a.dtype == np.dtype('O') and a.size == 1:
        a = np.asarray(a.flatten()[0])
    return np.asarray(a).squeeze()

def _prep_sta(sta_raw):
    """Return Sta as (m x 3) float array or None."""
    if sta_raw is None:
        return None
    Sta = _as_array(sta_raw)
    if Sta is None:
        return None
    if Sta.ndim == 1 and Sta.size % 3 == 0:
        Sta = Sta.reshape((-1, 3))
    if Sta.ndim != 2 or Sta.shape[1] < 3:
        return None
    return Sta.astype(float)

def extract_branch_arrays(mat):
    """
    Minimal extraction of BOrd, BPar, BVol, Segs, Sta, FCB from loaded mat (v2.0).
    Accepts either a dict from scipy.io.loadmat or the 'QSM' sub-struct.
    Returns (BOrd, BPar, BVol, Segs, Sta, FCB) as numpy arrays or None.
    """
    # support top-level or mat['QSM']
    if isinstance(mat, dict) and "QSM" in mat:
        root = mat["QSM"]
    else:
        root = mat

    def get(name):
        # direct dict lookup where available, else attribute-like
        try:
            if isinstance(root, dict) and name in root:
                return root[name]
        except Exception:
            pass
        try:
            return getattr(root, name)
        except Exception:
            return None

    BOrd = _as_array(get('BOrd'))
    BPar = _as_array(get('BPar'))
    BVol = _as_array(get('BVol'))
    Segs = _as_array(get('Segs'))
    Sta  = _as_array(get('Sta'))
    FCB  = _as_array(get('FCB'))
    return BOrd, BPar, BVol, Segs, Sta, FCB

def compute_branch_heights(n_br, Sta_raw, Segs_raw, FCB_raw):
    """
    Compute height per branch (length n_br).
    Prefer FCB when available; else median Z from Segs nodes. Returns float array length n_br.
    """
    Sta_arr = _prep_sta(Sta_raw)
    # If FCB present and Sta usable, use it
    if FCB_raw is not None and Sta_arr is not None:
        fcb = _as_array(FCB_raw)
        # ensure 1D ints
        if np.ndim(fcb) == 0:
            fcb = np.array([int(fcb)])
        else:
            fcb = np.asarray(fcb).astype(int)
        heights = np.full((n_br,), np.nan, dtype=float)
        for i in range(n_br):
            if i < fcb.shape[0]:
                idx = int(fcb[i])
                # MATLAB 1-based -> 0-based where applicable
                if 1 <= idx <= Sta_arr.shape[0]:
                    idx_py = idx - 1
                elif 0 <= idx < Sta_arr.shape[0]:
                    idx_py = idx
                else:
                    idx_py = None
                if idx_py is not None:
                    heights[i] = float(Sta_arr[idx_py, 2])
        # fallback to Segs for NaNs below
        if np.any(np.isnan(heights)):
            heights = _segs_median_heights_fill(heights, Sta_arr, Segs_raw)
        # replace remaining NaN with 0.0
        heights = np.nan_to_num(heights, nan=0.0)
        return heights

    # else use Segs median approach
    Sta_arr_local = _prep_sta(Sta_raw)
    if Sta_arr_local is None:
        return np.zeros((n_br,), dtype=float)
    return _segs_median_heights(Sta_arr_local, Segs_raw, n_br)

def _segs_median_heights(Sta_arr, Segs_raw, n_br):
    """Compute median z per branch from Segs -> Sta mapping."""
    Segs_arr = _as_array(Segs_raw)
    heights = np.zeros((n_br,), dtype=float)
    for i in range(n_br):
        seg_entry = None
        try:
            seg_entry = Segs_arr[i]
        except Exception:
            try:
                seg_entry = Segs_arr.flatten()[i]
            except Exception:
                seg_entry = None
        if seg_entry is None:
            heights[i] = 0.0
            continue
        sarr = _as_array(seg_entry)
        if sarr is None:
            heights[i] = 0.0
            continue
        if np.ndim(sarr) == 0:
            seg_idxs = [int(sarr)]
        else:
            seg_idxs = np.asarray(sarr).astype(int).tolist()
        seg_idxs_py = []
        for s in seg_idxs:
            try:
                s_int = int(s)
                if 1 <= s_int <= Sta_arr.shape[0]:
                    seg_idxs_py.append(s_int - 1)
                elif 0 <= s_int < Sta_arr.shape[0]:
                    seg_idxs_py.append(s_int)
            except Exception:
                continue
        if len(seg_idxs_py) > 0:
            zs = Sta_arr[seg_idxs_py, 2]
            heights[i] = float(np.median(zs))
        else:
            heights[i] = 0.0
    return heights

def _segs_median_heights_fill(heights, Sta_arr, Segs_raw):
    """Fill NaN entries in heights using Segs median method."""
    n_br = len(heights)
    Segs_arr = _as_array(Segs_raw)
    for i in range(n_br):
        if not np.isnan(heights[i]):
            continue
        seg_entry = None
        try:
            seg_entry = Segs_arr[i]
        except Exception:
            try:
                seg_entry = Segs_arr.flatten()[i]
            except Exception:
                seg_entry = None
        if seg_entry is None:
            heights[i] = 0.0
            continue
        sarr = _as_array(seg_entry)
        if sarr is None:
            heights[i] = 0.0
            continue
        if np.ndim(sarr) == 0:
            seg_idxs = [int(sarr)]
        else:
            seg_idxs = np.asarray(sarr).astype(int).tolist()
        seg_idxs_py = []
        for s in seg_idxs:
            try:
                s_int = int(s)
                if 1 <= s_int <= Sta_arr.shape[0]:
                    seg_idxs_py.append(s_int - 1)
                elif 0 <= s_int < Sta_arr.shape[0]:
                    seg_idxs_py.append(s_int)
            except Exception:
                continue
        if len(seg_idxs_py) > 0:
            zs = Sta_arr[seg_idxs_py, 2]
            heights[i] = float(np.median(zs))
        else:
            heights[i] = 0.0
    return heights

def get_br_order_details(mat_file):
    """Main minimal pipeline: load .mat and return (br_order_details array)."""
    mat = scipy.io.loadmat(mat_file, struct_as_record=False, squeeze_me=True)
    BOrd, BPar, BVol, Segs, Sta, FCB = extract_branch_arrays(mat)

    if BOrd is None:
        raise RuntimeError(f"BOrd missing in {mat_file}")

    # ensure integer arrays for order/parent/vol
    BOrd_arr = np.asarray(BOrd).astype(int).squeeze()
    if BOrd_arr.ndim == 0:
        BOrd_arr = BOrd_arr.reshape((1,))
    n = BOrd_arr.shape[0]

    # parent
    if BPar is None:
        BPar_arr = np.zeros((n,), dtype=int)
    else:
        BPar_arr = np.asarray(BPar).squeeze().astype(int)
        if BPar_arr.ndim == 0:
            BPar_arr = np.full((n,), int(BPar_arr), dtype=int)
        elif BPar_arr.shape[0] < n:
            BPar_arr = np.pad(BPar_arr, (0, n - BPar_arr.shape[0]), 'constant', constant_values=0)
        else:
            BPar_arr = BPar_arr[:n]

    # volume
    if BVol is None:
        BVol_arr = np.zeros((n,), dtype=float)
    else:
        BVol_arr = np.asarray(BVol).squeeze().astype(float)
        if np.ndim(BVol_arr) == 0:
            BVol_arr = np.full((n,), float(BVol_arr), dtype=float)
        elif BVol_arr.shape[0] < n:
            BVol_arr = np.pad(BVol_arr, (0, n - BVol_arr.shape[0]), 'constant', constant_values=0.0)
        else:
            BVol_arr = BVol_arr[:n]

    # heights: use FCB when present, else Segs median
    br_height_arr = compute_branch_heights(n, Sta, Segs, FCB)

    # assemble: [order, real_index(1-based), parent_index, height, volume]
    br_order_details = np.zeros((n, 5), dtype=float)
    for i in range(n):
        br_order_details[i, 0] = int(BOrd_arr[i])
        br_order_details[i, 1] = i + 1
        br_order_details[i, 2] = int(BPar_arr[i]) if i < BPar_arr.shape[0] else 0
        br_order_details[i, 3] = float(br_height_arr[i]) if i < br_height_arr.shape[0] else 0.0
        br_order_details[i, 4] = float(BVol_arr[i]) if i < BVol_arr.shape[0] else 0.0

    return br_order_details

def get_child_branch_details(br_order_details):
    """Same logic as before: sum volumes for first-order branches including children."""
    br_order = br_order_details[:,0]
    max_br_order = int(max(br_order)) if br_order.size > 0 else 0
    no_of_first_order_br = int(np.count_nonzero(br_order == 1))
    fo_branch_details = np.zeros((no_of_first_order_br,3))
    count = 0
    for i in range(br_order_details.shape[0]):
        if br_order_details[i,0] == 1:
            curr_br_vol = br_order_details[i, 4]
            index = br_order_details[i,1]
            # gather child indices recursively
            child_idx = []
            # first-level children
            direct = np.where(br_order_details[:,2] == index)[0].tolist()
            child_idx.extend(direct)
            # deeper children
            for depth in range(2, max_br_order+1):
                newkids = []
                for ci in direct:
                    grand = np.where(br_order_details[:,2] == br_order_details[ci,1])[0].tolist()
                    if grand:
                        newkids.extend(grand)
                direct = newkids
                if newkids:
                    child_idx.extend(newkids)
            child_idx = np.array(child_idx, dtype=int)
            if child_idx.size > 0:
                child_br_volume = br_order_details[child_idx,4]
            else:
                child_br_volume = np.array([0.0])
            total_vol = curr_br_vol + np.sum(child_br_volume)
            fo_branch_details[count, 0] = br_order_details[i,0]
            fo_branch_details[count, 1] = br_order_details[i,3]
            fo_branch_details[count, 2] = total_vol * 1000.0
            count += 1
    return fo_branch_details

if __name__ == "__main__":
    model_dir = r'D:/Jack/Raw/DATA_QSM_opt/'
    save_dir  = r'/path/to/Wytham/Processed/'
    os.makedirs(save_dir, exist_ok=True)

    fnames = glob.glob(os.path.join(model_dir, "*.mat"))
    for fpath in fnames:
        basename = os.path.basename(fpath)
        file_root = os.path.splitext(basename)[0]
        csv_name = os.path.join(save_dir, f"{file_root}_fo_branch_vol_dist.csv")
        print("Processing:", basename)
        br_order_details = get_br_order_details(fpath)
        fo_branch_details = get_child_branch_details(br_order_details)

        new_df = pd.DataFrame({'Order': range(np.shape(fo_branch_details)[0])})
        new_df['Order'] = pd.Series(fo_branch_details[:, 0].tolist(), index=new_df.index[:len(fo_branch_details[:, 0])])
        new_df['Height (Z)'] = pd.Series(fo_branch_details[:, 1].tolist(), index=new_df.index[:len(fo_branch_details[:, 1])])
        new_df['Total vol (L)'] = pd.Series(fo_branch_details[:, 2].tolist(), index=new_df.index[:len(fo_branch_details[:, 2])])
        new_df.to_csv(csv_name, index=False)
        print("Wrote:", csv_name)


