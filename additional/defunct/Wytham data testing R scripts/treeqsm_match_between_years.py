"""
treeqsm_match_between_years.py

Adapted to the example .mat file you provided.
- Robust handling of MATLAB cell-like object arrays (numpy.object_)
- Uses 'SoC' point->cylinder mapping (uint array) to collect cylinder pointclouds
- Hungarian matching + voxel overlap check

Usage:
    python3 treeqsm_match_between_years.py --src "path/to/tree_2016.mat" --tgt "path/to/tree_2022.mat"
"""
import numpy as np
import scipy.io as sio
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from collections import defaultdict
import math, argparse, csv
from typing import List, Dict

# --------------------------
# MATLAB helpers
# --------------------------
def load_mat(path: str):
    """Load .mat file with squeeze; returns dictionary of variables (filtered)."""
    data = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    # remove matlab meta-entries
    out = {k: v for k, v in data.items() if not k.startswith('__')}
    return out

def matlab_cell_to_pylist(obj):
    """
    Convert a MATLAB cell-style numpy.object_ array to a Python list.
    If obj is not an object array, returns it unchanged.
    """
    if isinstance(obj, np.ndarray) and obj.dtype == object:
        # flatten and convert to python lists/arrays where possible
        return [ np.asarray(el) for el in obj.flat ]
    return obj

# --------------------------
# Cylinder-point mapping helpers
# --------------------------
def build_cylinder_point_index_from_SoC(P: np.ndarray, SoC: np.ndarray) -> Dict[int, np.ndarray]:
    """
    Build mapping cylinder_id -> point indices, given point cloud P (Nx3) and SoC (N,).
    SoC may be 0-based or 1-based; we preserve whatever ids exist.
    """
    SoC = np.asarray(SoC).astype(int)
    mapping = defaultdict(list)
    for idx, cid in enumerate(SoC):
        mapping[int(cid)].append(idx)
    # convert lists to numpy arrays
    for k in list(mapping.keys()):
        mapping[k] = np.asarray(mapping[k], dtype=int)
    return dict(mapping)

# --------------------------
# Feature extraction
# --------------------------
def orientation_angles(axe):
    a = np.asarray(axe, dtype=float)
    if a.size == 0:
        return 0.0, 0.0
    a = a / (np.linalg.norm(a) + 1e-12)
    theta = math.degrees(math.acos(np.clip(a[2], -1.0, 1.0)))
    phi = math.atan2(a[1], a[0])
    return theta, phi

def compute_voxel_overlap(points_a, points_b, voxel_size=0.02):
    """Voxel overlap ratio between two point clouds."""
    def voxels(pts):
        if pts.size == 0:
            return set()
        idx = np.floor(pts / voxel_size).astype(int)
        return set(map(tuple, idx))
    A = voxels(np.asarray(points_a))
    B = voxels(np.asarray(points_b))
    if not A and not B:
        return 1.0
    inter = A.intersection(B)
    union = A.union(B)
    return len(inter) / max(1, len(union))

# --------------------------
# Base cylinder extraction 
# --------------------------
def extract_base_cylinders_from_mat(mat: dict, max_order:int=4):
    """
    Extract base-cylinder items from a TreeQSM .mat content dict.
    Returns list of dicts for each base cylinder:
      { 'cyl_id', 'branch_idx', 'sta', 'axe', 'len', 'rad', 'centroid', 'npoints', 'point_indices' }
    This function expects keys: P, SoC, FCB, Sta, Axe, Len, Rad, BOrd (if present).
    """
    P = mat.get('P', None)
    SoC = mat.get('SoC', None)
    FCB = mat.get('FCB', None)
    Sta = mat.get('Sta', None)
    Axe = mat.get('Axe', None)
    Len = mat.get('Len', None)
    Rad = mat.get('Rad', None)
    BOrd = mat.get('BOrd', None)

    if P is None or SoC is None or FCB is None:
        raise ValueError("MAT file must contain at least 'P', 'SoC', and 'FCB' variables.")

    P = np.asarray(P, dtype=float)
    SoC = np.asarray(SoC).astype(int)
    fcb_arr = np.asarray(FCB).ravel()
    n_branches = fcb_arr.size

    # build cylinder->point index mapping
    cyl_to_points = build_cylinder_point_index_from_SoC(P, SoC)

    # normalize shapes of Sta, Axe, Len, Rad if present (they may be column vectors)
    def safe_index_array(arr, idx):
        if arr is None:
            return None
        a = np.asarray(arr)
        # if a is 1D and its length equals #cylinders then shape accordingly
        if a.ndim == 1:
            # if each element is a small array of 3 numbers (object), convert:
            if a.dtype == object:
                try:
                    # attempt to extract as Nx3 numeric array
                    arr3 = np.vstack([np.asarray(el).ravel() for el in a])
                    return arr3[idx]
                except:
                    return np.asarray(a[idx])
            else:
                # 1D numeric array, index gives scalar
                return a[idx]
        if a.ndim == 2:
            # shape: (M,3) expected for Sta/Axe or (M,1) for Len
            return a[idx]
        # fallback
        return np.asarray(a[idx])

    base_info = []
    for bidx in range(n_branches):
        # check branch order if present
        b_ord = int(np.asarray(BOrd).ravel()[bidx]) if (BOrd is not None and np.asarray(BOrd).size > bidx) else 0
        if b_ord > max_order:
            continue
        c_id = int(fcb_arr[bidx])
        # attempt to fetch cylinder geometry by indexing c_id
        try:
            sta = safe_index_array(Sta, c_id) if Sta is not None else np.zeros(3)
        except Exception:
            sta = np.zeros(3)
        try:
            axe = safe_index_array(Axe, c_id) if Axe is not None else np.array([0.0,0.0,1.0])
        except Exception:
            axe = np.array([0.0,0.0,1.0])
        try:
            length = float(np.asarray(Len).ravel()[c_id]) if Len is not None else 0.0
        except Exception:
            length = 0.0
        try:
            radius = float(np.asarray(Rad).ravel()[c_id]) if Rad is not None else 0.0
        except Exception:
            radius = 0.0

        pt_idx = cyl_to_points.get(c_id, np.array([], dtype=int))
        pts = P[pt_idx] if pt_idx.size>0 else np.zeros((0,3))
        centroid = np.mean(pts, axis=0) if pts.size>0 else (np.asarray(sta).ravel() + np.asarray(axe).ravel()*length/2.0)

        base_info.append({
            'cyl_id': int(c_id),
            'branch_idx': int(bidx),
            'sta': np.asarray(sta, dtype=float).ravel(),
            'axe': np.asarray(axe, dtype=float).ravel(),
            'len': float(length),
            'rad': float(radius),
            'centroid': np.asarray(centroid, dtype=float).ravel(),
            'npoints': int(pts.shape[0]),
            'point_indices': pt_idx
        })
    return base_info

# --------------------------
# Feature vector + similarity + matching
# --------------------------
def compute_features(base_info: List[dict]):
    """Return ids list and feature matrix X for matching, and meta list."""
    ids = []
    X = []
    meta = []
    for item in base_info:
        ids.append(item['cyl_id'])
        rad = item['rad']
        length = item['len']
        theta, phi = orientation_angles(item['axe'])
        cx, cy, cz = item['centroid']
        npts = max(1, item['npoints'])
        log_n = math.log(npts+1)
        feat = [rad, length, theta, phi, cx, cy, cz, log_n]
        X.append(feat)
        meta.append(item)
    return ids, np.array(X, dtype=float), meta

def similarity_matrix(Xs, Xt, weights=None):
    scaler = StandardScaler()
    allx = np.vstack([Xs, Xt])
    scaler.fit(allx)
    Xs_s = scaler.transform(Xs)
    Xt_s = scaler.transform(Xt)
    if weights is None:
        weights = np.ones(Xs_s.shape[1])
    w = np.sqrt(np.asarray(weights))
    Xs_w = Xs_s * w
    Xt_w = Xt_s * w
    xs2 = np.sum(Xs_w**2, axis=1)[:,None]
    xt2 = np.sum(Xt_w**2, axis=1)[None,:]
    cross = Xs_w.dot(Xt_w.T)
    D2 = xs2 + xt2 - 2*cross
    D2 = np.maximum(D2, 0.0)
    d = np.sqrt(D2.flatten())
    sigma = np.median(d) if d.size else 1.0
    if sigma <= 0: sigma = 1.0
    S = np.exp(-D2 / (2.0*sigma*sigma))
    return S

def hungarian_from_similarity(S, max_cost=1.0):
    cost = 1.0 - S
    n_src, n_tgt = cost.shape
    n = max(n_src, n_tgt)
    big = cost.max() + 100.0
    cost_padded = np.full((n,n), big, dtype=float)
    cost_padded[:n_src,:n_tgt] = cost
    row_ind, col_ind = linear_sum_assignment(cost_padded)
    matches = []
    for r,c in zip(row_ind, col_ind):
        if r < n_src and c < n_tgt:
            cst = cost_padded[r,c]
            if cst <= max_cost:
                matches.append((r,c,1.0-cst))
    return matches

# --------------------------
# End-to-end runner
# --------------------------
def match_two_mats(src_path, tgt_path, opts=None):
    mat_src = load_mat(src_path)
    mat_tgt = load_mat(tgt_path)
    base_src = extract_base_cylinders_from_mat(mat_src, max_order=opts.get('max_order',4))
    base_tgt = extract_base_cylinders_from_mat(mat_tgt, max_order=opts.get('max_order',4))
    print(f"Found {len(base_src)} base cylinders in SRC, {len(base_tgt)} in TGT")

    ids_s, Xs, meta_s = compute_features(base_src)
    ids_t, Xt, meta_t = compute_features(base_tgt)

    # weights: emphasise rad, len, orientation
    weights = np.array([3.0, 2.5, 2.0, 1.5, 0.6, 0.6, 0.6, 0.4])
    S = similarity_matrix(Xs, Xt, weights=weights)
    matches = hungarian_from_similarity(S, max_cost=1.0)

    # build point mappings for overlap checks
    P_src = np.asarray(mat_src.get('P', np.zeros((0,3))))
    SoC_src = np.asarray(mat_src.get('SoC', np.zeros((0,))))
    P_tgt = np.asarray(mat_tgt.get('P', np.zeros((0,3))))
    SoC_tgt = np.asarray(mat_tgt.get('SoC', np.zeros((0,))))
    map_src = build_cylinder_point_index_from_SoC(P_src, SoC_src) if P_src.size else {}
    map_tgt = build_cylinder_point_index_from_SoC(P_tgt, SoC_tgt) if P_tgt.size else {}

    results = []
    for (i_s, i_t, sim) in matches:
        m_s = meta_s[i_s]; m_t = meta_t[i_t]
        cid_s = m_s['cyl_id']; cid_t = m_t['cyl_id']
        idx_s = map_src.get(cid_s, np.array([], dtype=int)); idx_t = map_tgt.get(cid_t, np.array([], dtype=int))
        pts_s = P_src[idx_s] if idx_s.size else np.zeros((0,3))
        pts_t = P_tgt[idx_t] if idx_t.size else np.zeros((0,3))
        overlap = compute_voxel_overlap(pts_s, pts_t, voxel_size=opts.get('voxel_size',0.02)) if pts_s.size and pts_t.size else 0.0
        accepted = (overlap >= opts.get('overlap_thresh',0.05)) or (sim >= 0.6)
        results.append({
            'src_index': i_s, 'tgt_index': i_t,
            'src_cyl': int(cid_s), 'tgt_cyl': int(cid_t),
            'sim_score': float(sim), 'voxel_overlap': float(overlap), 'accepted': bool(accepted)
        })
    return results, meta_s, meta_t, S

# --------------------------
# CLI
# --------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='source .mat (year1)')
    ap.add_argument('--tgt', required=True, help='target .mat (year2)')
    ap.add_argument('--max_order', type=int, default=4)
    ap.add_argument('--voxel_size', type=float, default=0.02)
    ap.add_argument('--overlap_thresh', type=float, default=0.05)
    args = ap.parse_args()
    opts = {'max_order': args.max_order, 'voxel_size': args.voxel_size, 'overlap_thresh': args.overlap_thresh}
    res, meta_s, meta_t, S = match_two_mats(args.src, args.tgt, opts=opts)
    # print accepted matches
    accepted = [r for r in res if r['accepted']]
    print(f"Accepted matches: {len(accepted)} / {len(res)}")
    for r in accepted:
        print(f"SRC cyl {r['src_cyl']} <-> TGT cyl {r['tgt_cyl']}, sim={r['sim_score']:.3f}, overlap={r['voxel_overlap']:.3f}")
    # --------------------------
    # Save results to CSV
    # --------------------------
    out = "matches_results.csv"
    with open(out, "w", newline="") as fh:
        writer = csv.writer(fh)
        # header
        writer.writerow([
            "src_index", "tgt_index", "src_cyl", "tgt_cyl",
            "sim_score", "voxel_overlap", "accepted"
        ])
        # rows
        for r in res:
            writer.writerow([
                int(r["src_index"]),
                int(r["tgt_index"]),
                int(r["src_cyl"]),
                int(r["tgt_cyl"]),
                float(r["sim_score"]),
                float(r["voxel_overlap"]),
                int(r["accepted"])
            ])
    print("Saved CSV:", out)


'''Test usage: python3 treeqsm_match_between_years.py --src "/Volumes/Seagate Backup Plus Drive/Jack/Wytham/2015/Testing/Inputs/large_tree_ex/wytham_winter_8a-0.2-0.22-4-0.055-0.0605-2-5-1-0.mat" --tgt "/Volumes/Seagate Backup Plus Drive/Jack/Wytham/2022/Testing/Inputs/large_tree_ex/2022_wytham_winter_8a-0.2-0.22-4-0.065-0.0715-2-5-1-0.mat"'''