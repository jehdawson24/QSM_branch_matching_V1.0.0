"""
Shared TreeQSM v2.0 .mat file loader for all QSM manipulation scripts.

This module provides a single, canonical function for loading TreeQSM .mat files
into a standardised Python dictionary. All scripts in this project should import
and use this function to ensure consistency.

VARIABLE NAMING CONVENTION
--------------------------
Dict keys match the raw .mat variable names for transparency:

  Cylinder-level arrays (length = n_cyl):
    'Sta'  : np.ndarray (n_cyl, 3) float   - Cylinder start points (x, y, z)
    'Axe'  : np.ndarray (n_cyl, 3) float   - Cylinder axis direction vectors
    'Rad'  : np.ndarray (n_cyl,)   float   - Cylinder radii (metres)
    'Len'  : np.ndarray (n_cyl,)   float   - Cylinder lengths (metres)
    'CPar' : np.ndarray (n_cyl,)   int64   - Parent cylinder index (0-indexed, -1 = root)
    'BoC'  : np.ndarray (n_cyl,)   int64   - Branch-of-cylinder: 0-indexed branch ID for each cylinder

  Branch-level arrays (length = n_branches):
    'BOrd' : np.ndarray (n_branches,) int64   - Branch order (0=trunk, 1=first-order, …)
    'BPar' : np.ndarray (n_branches,) int64   - Parent branch index (0-indexed, -1 = no parent)
    'BChi' : object ndarray (n_branches,)     - Children branch indices (each element is a 0-indexed int array)
    'BVol' : np.ndarray (n_branches,) float   - Branch volume (litres, as output by TreeQSM)
    'BLen' : np.ndarray (n_branches,) float   - Branch length (m)
    'FCB'  : np.ndarray (n_branches,) int64   - First cylinder of branch (0-indexed into Sta)

  Metadata:
    'TreeData' : np.ndarray (varies,) float  - Tree-level summary data (if present)
    'n_cyl'      : int                        - Number of cylinders
    'n_branches'  : int                        - Number of branches

INDEXING
--------
ALL index arrays are 0-indexed in the returned dict.  The raw .mat files use
MATLAB 1-indexed values; this loader handles the conversion so downstream code
never needs to.

BoC HANDLING
------------
TreeQSM v2.0 .mat files store BoC as an (n_cyl, 3) matrix.  Column 0 is the
1-indexed branch ID; columns 1–2 hold secondary info.  This loader extracts
column 0 and converts to 0-indexed, returning a 1-D array.  The raw 2-D BoC
is also available as 'BoC_raw' if needed.
"""

import numpy as np
import scipy.io


def load_treeqsm(mat_path: str) -> dict:
    """
    Load a TreeQSM v2.0 .mat file and return a standardised dictionary.

    All integer index arrays are converted to signed int64 and 0-indexed.
    Geometry arrays are converted to float64.

    Args:
        mat_path: Path to the .mat file.

    Returns:
        dict with standardised keys (see module docstring).

    Raises:
        ValueError: If the file cannot be loaded.
        KeyError:   If required variables are missing.
    """
    try:
        mat = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    except Exception as e:
        raise ValueError(f"Failed to load .mat file {mat_path}: {e}")

    # ------------------------------------------------------------------
    # Check required keys
    # ------------------------------------------------------------------
    required_keys = ['Sta', 'Rad', 'Len', 'BOrd', 'BPar', 'BoC', 'FCB']
    missing = [k for k in required_keys if k not in mat]
    if missing:
        raise KeyError(
            f"Missing required variables in {mat_path}: {missing}. "
            f"Keys present: {[k for k in mat if not k.startswith('__')]}"
        )

    # ------------------------------------------------------------------
    # Cylinder-level geometry (float)
    # ------------------------------------------------------------------
    qsm = {}
    qsm['Sta'] = np.asarray(mat['Sta'], dtype=float)          # (n_cyl, 3)
    qsm['Rad'] = np.asarray(mat['Rad'], dtype=float).ravel()  # (n_cyl,)
    qsm['Len'] = np.asarray(mat['Len'], dtype=float).ravel()  # (n_cyl,)

    n_cyl = qsm['Sta'].shape[0]
    qsm['n_cyl'] = n_cyl

    if 'Axe' in mat:
        qsm['Axe'] = np.asarray(mat['Axe'], dtype=float)      # (n_cyl, 3)

    # ------------------------------------------------------------------
    # Cylinder parent (0-indexed, -1 = root)
    # ------------------------------------------------------------------
    if 'CPar' in mat:
        cpar = np.asarray(mat['CPar'], dtype=np.int64).ravel()
        cpar = cpar - 1          # Convert from 1-indexed to 0-indexed
        cpar[cpar < 0] = -1     # Mark roots
        qsm['CPar'] = cpar

    # ------------------------------------------------------------------
    # Branch-of-cylinder (0-indexed branch ID per cylinder)
    # ------------------------------------------------------------------
    boc_raw = np.asarray(mat['BoC'], dtype=np.int64)
    if boc_raw.ndim == 2:
        qsm['BoC_raw'] = boc_raw.copy()              # Keep full matrix
        qsm['BoC'] = boc_raw[:, 0].ravel() - 1       # 0-indexed branch IDs
    else:
        qsm['BoC_raw'] = boc_raw.copy()
        qsm['BoC'] = boc_raw.ravel() - 1

    # ------------------------------------------------------------------
    # Branch-level arrays
    # ------------------------------------------------------------------
    qsm['BOrd'] = np.asarray(mat['BOrd'], dtype=np.int64).ravel()
    n_branches = len(qsm['BOrd'])
    qsm['n_branches'] = n_branches

    # Parent branch (0-indexed, -1 = no parent)
    bpar = np.asarray(mat['BPar'], dtype=np.int64).ravel()
    bpar = bpar - 1
    bpar[bpar < 0] = -1
    qsm['BPar'] = bpar

    # First cylinder of branch (0-indexed)
    qsm['FCB'] = np.asarray(mat['FCB'], dtype=np.int64).ravel() - 1

    # Branch volume
    if 'BVol' in mat:
        qsm['BVol'] = np.asarray(mat['BVol'], dtype=float).ravel()

    # Branch length
    if 'BLen' in mat:
        qsm['BLen'] = np.asarray(mat['BLen'], dtype=float).ravel()

    # Branch children — convert cell array entries to 0-indexed int arrays
    if 'BChi' in mat:
        bchi_raw = mat['BChi']
        bchi = np.empty(n_branches, dtype=object)
        for i in range(n_branches):
            entry = bchi_raw[i] if bchi_raw.ndim == 1 else bchi_raw
            if entry is None or (isinstance(entry, np.ndarray) and entry.size == 0):
                bchi[i] = np.array([], dtype=np.int64)
            else:
                arr = np.atleast_1d(entry).astype(np.int64) - 1   # 0-indexed
                bchi[i] = arr
        qsm['BChi'] = bchi

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------
    if 'TreeData' in mat:
        qsm['TreeData'] = np.asarray(mat['TreeData'], dtype=float).ravel()

    return qsm


def save_treeqsm(qsm: dict, output_path: str, original_mat_path: str = None) -> None:
    """
    Save a QSM dict back to a .mat file, converting 0-indexed values back to
    MATLAB 1-indexed convention.

    If *original_mat_path* is given, the original file is loaded first
    **without squeeze_me** so that all variable shapes (N,1) and dtypes
    (logical/uint8, double/float64, single/float32, int32, cell/object,
    uint16) are perfectly preserved for every pass-through variable.
    Only the arrays that we have actually modified are overwritten.

    ALL branch-level arrays are ALWAYS written from *qsm* to ensure
    consistency when branches have been added/removed.

    MATLAB-compatible output guarantees:
        - Every 1-D variable is saved as (N, 1) column vector
        - Multi-column variables stay (N, 3) etc.
        - dtypes: double (float64), logical (uint8), int32, single (float32),
          uint16, cell (object) — matching original MATLAB output exactly
        - No variables are dropped; every variable from the original is kept

    Args:
        qsm:              Dict with standardised keys (from load_treeqsm).
        output_path:      Path for the output .mat file.
        original_mat_path: Optional path to the original .mat to preserve extra variables.
    """
    # ------------------------------------------------------------------
    # Load original WITHOUT squeeze_me so all shapes and dtypes survive
    # ------------------------------------------------------------------
    if original_mat_path is not None:
        out = scipy.io.loadmat(original_mat_path, squeeze_me=False)
    else:
        out = {}

    # Remove scipy metadata keys (they get re-added by savemat)
    for k in list(out.keys()):
        if k.startswith('__'):
            del out[k]

    # Helper: ensure (N,) → (N, 1) column vector, preserve dtype
    def _col(arr, dtype=None):
        a = np.asarray(arr, dtype=dtype) if dtype else np.asarray(arr)
        if a.ndim == 1:
            return a.reshape(-1, 1)
        return a

    # ------------------------------------------------------------------
    # Write back cylinder-level arrays (dtype = float64 = MATLAB double)
    # ------------------------------------------------------------------
    if 'Sta' in qsm:
        out['Sta'] = np.asarray(qsm['Sta'], dtype=np.float64)     # (N, 3)
    if 'Axe' in qsm:
        out['Axe'] = np.asarray(qsm['Axe'], dtype=np.float64)     # (N, 3)
    if 'Rad' in qsm:
        out['Rad'] = _col(qsm['Rad'], np.float64)                 # (N, 1)
    if 'Len' in qsm:
        out['Len'] = _col(qsm['Len'], np.float64)                 # (N, 1)

    # CPar: 0-indexed → 1-indexed (roots become 0), dtype = float64
    if 'CPar' in qsm:
        cpar_out = np.asarray(qsm['CPar'], dtype=np.float64).copy() + 1
        cpar_out[qsm['CPar'] == -1] = 0
        out['CPar'] = _col(cpar_out, np.float64)

    # BoC: if we have the raw version, prefer writing that back with updates
    if 'BoC_raw' in qsm:
        boc_out = np.asarray(qsm['BoC_raw'], dtype=np.float64).copy()
        if boc_out.ndim == 2:
            boc_out[:, 0] = qsm['BoC'] + 1  # 0-indexed → 1-indexed
        else:
            boc_out = np.asarray(qsm['BoC'] + 1, dtype=np.float64)
            boc_out = _col(boc_out)
        out['BoC'] = boc_out
    elif 'BoC' in qsm:
        out['BoC'] = _col(qsm['BoC'] + 1, np.float64)

    # ------------------------------------------------------------------
    # Write back branch-level arrays
    # IMPORTANT: Always write these from qsm to ensure consistency,
    # even if original file had different array sizes (e.g., due to
    # branch additions in trunk matching).  All numeric branch arrays
    # are saved as float64 (MATLAB double) to match TreeQSM convention.
    # ------------------------------------------------------------------
    branch_arrays = {'BOrd', 'BPar', 'BVol', 'BLen', 'FCB', 'BChi'}
    for key in branch_arrays:
        if key in out:
            del out[key]

    if 'BOrd' in qsm:
        out['BOrd'] = _col(qsm['BOrd'], np.float64)

    if 'BPar' in qsm:
        bpar_out = np.asarray(qsm['BPar'], dtype=np.float64).copy() + 1
        bpar_out[qsm['BPar'] == -1] = 0
        out['BPar'] = _col(bpar_out, np.float64)

    if 'FCB' in qsm:
        out['FCB'] = _col(np.asarray(qsm['FCB'], dtype=np.float64) + 1)

    if 'BVol' in qsm:
        out['BVol'] = _col(qsm['BVol'], np.float64)

    if 'BLen' in qsm:
        out['BLen'] = _col(qsm['BLen'], np.float64)

    if 'BChi' in qsm:
        bchi = qsm['BChi']
        n = len(bchi)
        # Build as (N, 1) object array so MATLAB sees an Nx1 cell column
        bchi_out = np.empty((n, 1), dtype=object)
        for i in range(n):
            if bchi[i] is None or len(bchi[i]) == 0:
                bchi_out[i, 0] = np.array([], dtype=np.float64)
            else:
                bchi_out[i, 0] = (np.asarray(bchi[i], dtype=np.float64) + 1)
        out['BChi'] = bchi_out

    if 'TreeData' in qsm:
        out['TreeData'] = _col(qsm['TreeData'], np.float64)

    # Compressed (MATLAB v5 with zlib, as TreeQSM itself writes): about a third
    # of the uncompressed size; loads back identically in Python and MATLAB.
    scipy.io.savemat(output_path, out, oned_as='column', do_compression=True)


def parse_filename(filename: str) -> dict:
    """
    Parse a TreeQSM filename to extract year, QSM ID, and tree ID.

    ========================================================================
    TREE ID FORMATS (ALL SUPPORTED)
    ========================================================================
    
    Tree IDs can be in ANY of these formats after "wytham_winter_":
    
    1. PURE NUMERIC:
       - 10, 973, 491, 1242
       - Format: digit(s) only
    
    2. NUMERIC WITH SINGLE LETTER SUFFIX (lowercase):
       - 1009a, 122b, 927a, 1861a, 8115b, 1268a
       - Format: digit(s) + single lowercase letter
    
    3. TWO-CHARACTER UPPERCASE CODE (NOT PART OF TREE ID):
       - 1242_AP, 8371_CA, 8211_FE, 225_QR (2016 data)
       - Format: tree_id + underscore + TWO UPPERCASE LETTERS (measurement code, NOT tree ID)
       - These codes (AP, CA, FE, QR, etc.) are METADATA ONLY
       - The actual tree ID is ONLY the numeric part: 1242, 8371, 8211, 225
    
    AFTER TREE ID, THE NEXT CHARACTER MUST BE:
    - DASH "-" (most common): wytham_winter_491-0.2-0.22-...
    - UNDERSCORE "_" (only when followed by 2 UPPERCASE letters then dash):
      wytham_winter_1242_AP-0.2-0.22-...
      In this case: tree_id=1242 (NOT 1242_AP)
    
    ========================================================================
    FULL FILENAME PATTERNS (ALL SUPPORTED)
    ========================================================================
    
    Pattern A - 2016 data (NO year prefix, WITH two-letter codes):
      wytham_winter_{numeric}_{2-LETTER-CODE}-{params}-{qsm_id}.mat
      Tree ID extracted: numeric only (NOT including _CODE)
      Example: wytham_winter_1242_AP-0.2-0.22-3-0.04-0.044-2-5-1-6.mat → tree_id: 1242
      Example: wytham_winter_225_QR-0.2-0.22-4-0.055-0.0605-3-5-1-9.mat → tree_id: 225
    
    Pattern B - 2016 data (NO year prefix, numeric only or with letter suffix):
      wytham_winter_{numeric|numeric+letter}-{params}-{qsm_id}.mat
      Example: wytham_winter_8433-0.2-0.22-3-0.035-0.0385-2-5-1-3.mat
      Example: wytham_winter_8113a-0.2-0.22-4-0.045-0.0495-3-5-1-3.mat
    
    Pattern C - 2022 data (YEAR prefix, numeric only or with letter suffix):
      {year}_wytham_winter_{numeric|numeric+letter}-{params}-{qsm_id}.mat
      Example: 2022_wytham_winter_8312-0.2-0.22-3-0.035-0.0385-2-5-1-4.mat
      Example: 2022_wytham_winter_1268a-0.2-0.22-4-0.06-0.066-3-5-1-9.mat
    
    Pattern D - Alternative (YEAR in middle):
      wytham_winter_{year}_{tree_id}-rerun_from_QSMparams.mat
      Example: wytham_winter_2022_5a-rerun_from_QSMparams.mat
    
    Pattern E - Pipeline processing suffixes (any of above + suffix):
      ...{qsm_id}_codominant_adjusted.mat
      ...{qsm_id}_trunk_matched.mat
      ...{qsm_id}_trunk_matched_marked.mat
      ...{qsm_id}_marked.mat
      Example: 2022_wytham_winter_450-0.2-0.22-4-0.05-0.055-3-5-1-0_codominant_adjusted.mat
      Example: wytham_winter_491-0.2-0.22-3-0.04-0.044-2-5-1-6_trunk_matched.mat
      Example: wytham_winter_491-0.2-0.22-3-0.04-0.044-2-5-1-6_trunk_matched_marked.mat
    
    ========================================================================

    Args:
        filename: Filename (with or without path).

    Returns:
        Dict with keys: 'year', 'qsm_id', 'tree_id', 'full_name'.
        - year: str or None
        - tree_id: str extracted from wytham_winter_{tree_id}
               - Pure numeric: 491, 1242
               - Numeric + lowercase letter: 8113a, 1009a
               - NEVER includes uppercase codes: 1242_AP extracts to tree_id: 1242
        - qsm_id: str last numeric token before _codominant_adjusted (or None)
        - full_name: str basename without extension
    """
    from pathlib import Path as _Path
    import re

    basename = _Path(filename).stem  # Remove .mat extension

    # Extract year if present at the start (YYYY_wytham_winter_...)
    year = None
    if len(basename) > 5 and basename[0:4].isdigit() and basename[4] == '_':
        year = basename[0:4]
        remainder = basename[5:]  # Skip "YYYY_"
    else:
        remainder = basename

    # Find "wytham_winter_" marker
    marker = "wytham_winter_"
    if marker not in remainder:
        # Fallback: return None values
        return {
            'year': year,
            'qsm_id': None,
            'tree_id': None,
            'full_name': basename,
        }

    # Everything after "wytham_winter_"
    after_marker = remainder.split(marker, 1)[1]

    # Check if year is in the middle (Pattern D: wytham_winter_YYYY_tree_id-...)
    # CRITICAL: Only treat YYYY_ as year marker if what follows is NOT a 2-letter UPPERCASE code
    # This prevents confusing tree IDs like 2115_AP with year patterns
    # Pattern D files will have format like: wytham_winter_2022_5a-rerun... (lowercase letter after year_)
    year_middle = None
    if not year and len(after_marker) > 5 and after_marker[0:4].isdigit() and after_marker[4] == '_':
        # Look at what comes after the underscore
        after_underscore = after_marker[5:]
        # Check if it's a 2-letter uppercase code (means it's NOT a year, it's a tree ID with code)
        if len(after_underscore) >= 2 and after_underscore[0:2].isupper():
            # This is tree_id_UPPERCASE pattern (e.g., 2115_AP), NOT year_tree_id
            pass  # Don't treat as year
        else:
            # This is year_tree_id pattern (e.g., 2022_5a)
            potential_year = int(after_marker[0:4])
            # Only accept as year if in realistic range (1900-2999)
            if 1900 <= potential_year <= 2999:
                year = str(potential_year)
                year_middle = str(potential_year)
                after_marker = after_marker[5:]  # Skip "YYYY_"

    # Remove processing suffixes if present (Pattern E and pipeline outputs)
    # Order matters: remove the most specific suffixes first
    for suffix in ['_trunk_matched_artificially_pruned', '_trunk_matched', '_artificially_pruned', '_codominant_adjusted', '_marked']:
        if suffix in after_marker:
            after_marker = after_marker.replace(suffix, '')

    # Extract TREE ID - can be:
    # 1. Pure numeric: 491, 1242
    # 2. Numeric + single lowercase letter: 8113a, 1009a
    # 
    # The two-letter UPPERCASE CODE (if present) is METADATA ONLY and is NEVER part of tree_id
    # Example: wytham_winter_1242_AP-... extracts tree_id=1242, NOT 1242_AP
    #
    # Regex explanation:
    # - ([0-9]+)           : One or more digits (the tree ID core)
    # - (?:[a-z])?         : Optional single lowercase letter (part of tree ID)
    # - (?:_[A-Z]{2})?     : Optional underscore + 2 uppercase letters (SKIP, not part of tree ID)
    # - (?=[_-]|$)         : Lookahead for underscore, dash, or end (don't consume)
    
    match = re.match(r'^([0-9]+[a-z]?)(?:_[A-Z]{2})?(?=[_-]|$)', after_marker)
    if match:
        tree_id = match.group(1)
    else:
        tree_id = None

    # QSM ID is the last hyphen-separated numeric token
    # Extract all hyphen-separated tokens and find the last numeric one
    tokens = after_marker.split('-')
    qsm_id = None
    for token in reversed(tokens):
        if token.isdigit():
            qsm_id = token
            break

    return {
        'year': year,
        'qsm_id': qsm_id,
        'tree_id': tree_id,
        'full_name': basename,
    }
