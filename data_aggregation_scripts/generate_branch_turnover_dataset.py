#!/usr/bin/env python3
"""
Generate a complete dataset for branch turnover analysis.

Reads an existing census spreadsheet, then populates every column by pulling
data from:
    - .txt point-cloud files  → tree height
    - .mat QSM files          → tree volume, branch counts and volumes by order
                                 (from BOrd/BVol, i.e. after trunk matching)
    - branch_matches.csv      → lost / gained branches

Output:
    1. A CSV with all columns populated for trees where use_in_branch_turnover = Yes
    2. A separate CSV listing tree_ids excluded (use_in_branch_turnover = No)

Usage:
    python3 generate_branch_turnover_dataset.py \
        --census census.xlsx --census-2021 census_2021.xlsx \
        --pointcloud-2021-dir /path/to/2022_pointclouds \
        [--pointcloud-t1-dir /path/to/2016_pointclouds] \
        --mat-dir /path/to/trunk_matching_output \
        --branch-match-dir /path/to/branch_match_results \
        [--year-t1 YEAR] [--year-t2 2022] \
        [--output dataset.csv] [--excluded excluded.csv]

--year-t1 / --year-t2 must be the years in the QSM filenames, as given to
trunk matching: they name the branch-matching folders
(wytham_<id>_<year_t1>_<year_t2>, with 'None' when T1 has no year).

All volumes are in litres (TreeQSM BVol units).
"""

import os
import sys
import csv
import json
import re
import argparse
import numpy as np
import scipy.io
from pathlib import Path
from typing import Optional, Dict, Tuple

# ============================================================================
# CONFIGURATION — all input/output paths are supplied on the command line
# (see main() / --help)
# ============================================================================


# ============================================================================
# SPECIES-BASED CONSTANTS
# ============================================================================

# Carbon density values (gC/g) for each species, used to convert branch biomass to carbon mass.
CARBON_DENSITY = {
    'CRATMO': 0.478,
    'CORYAV': 0.478,
    'ACERPS': 0.469,
    'FRAXEX': 0.491,
    'QUERRO': 0.474,
}
# Wood density values (g/litre) for each species, used to convert branch volumes to biomass.
WOOD_DENSITY = {
    'CRATMO': 520,
    'CORYAV': 517,
    'ACERPS': 510,
    'FRAXEX': 560,
    'QUERRO': 560,
}


# ============================================================================
# OUTPUT COLUMN ORDER
# ============================================================================

OUTPUT_COLUMNS = [
    'tree_id', 'censusID', 'Dead', 'species',
    'carbon_density', 'wood_density',
    'DBHcensus', 'dbh', 'DBHcensus21', 'dbh21', 'dbh_change', 'location', 'use_in_branch_turnover',
    'height', 'height_2021', 'height_change',
    'tree_vol_t1', 'tree_vol_t2',
    't1_branches', 't1_fo_branches', 't1_so_branches', 't1_to_branches',
    't2_branches', 't2_fo_branches', 't2_so_branches', 't2_to_branches',
    't1_branch_vol', 't1_fo_branch_vol', 't1_so_branch_vol', 't1_to_branch_vol',
    't2_branch_vol', 't2_fo_branch_vol', 't2_so_branch_vol', 't2_to_branch_vol',
    'branches_lost', 'fo_branches_lost', 'so_branches_lost', 'to_branches_lost',
    'branch_vol_lost', 'fo_branch_vol_lost', 'so_branch_vol_lost', 'to_branch_vol_lost',
    'branches_gained', 'fo_branches_gained', 'so_branches_gained', 'to_branches_gained',
    'branch_vol_gained', 'fo_branch_vol_gained', 'so_branch_vol_gained', 'to_branch_vol_gained',
]


# ============================================================================
# DATA LOADING FUNCTIONS
# ============================================================================

def load_census(xlsx_path: str) -> list[dict]:
    """
    Load the census Excel file and return a list of row dicts.

    Evaluates the formula-based columns (dbh, use_in_branch_turnover)
    directly in Python so we don't depend on Excel's cached values.
    """
    import openpyxl

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=False)
    ws = wb.active

    # Read header row
    header = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]

    rows = []
    for excel_row in ws.iter_rows(min_row=2, values_only=True):
        row = dict(zip(header, excel_row))

        # Ensure tree_id is a string
        tid = row.get('tree_id')
        if tid is None:
            continue
        row['tree_id'] = str(tid).strip()

        # Compute dbh from DBHcensus (mm → cm)
        dbh_census = row.get('DBHcensus')
        if dbh_census is not None and dbh_census != 'NA':
            try:
                row['dbh'] = float(dbh_census) / 10.0
            except (ValueError, TypeError):
                row['dbh'] = None
        else:
            row['dbh'] = None

        # Determine use_in_branch_turnover:
        # "Yes" if none of the key identifier columns are "NA" or missing
        key_fields = [row.get(c) for c in ['tree_id', 'censusID', 'Dead', 'species',
                                            'DBHcensus', 'location']]
        has_na = any(v is None or str(v).strip().upper() == 'NA' for v in key_fields)
        row['use_in_branch_turnover'] = 'No' if has_na else 'Yes'

        rows.append(row)

    wb.close()
    return rows


def load_census_2021(xlsx_path: str) -> dict:
    """
    Load the 2021 census Excel file and return a lookup dict keyed by tag.
    
    The tag column in the 2021 census corresponds to the censusID column in the 2016 census.
    This function creates a lookup: tag → {'DBHcensus21': value_mm, 'dbh21': value_cm}

    Returns: dict with tag (as string) as key, containing DBHcensus21 (in mm, raw) and dbh21 (in cm).
    """
    import openpyxl

    wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=False)
    ws = wb.active

    # Read header row
    header = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))]

    census_2021 = {}
    for excel_row in ws.iter_rows(min_row=2, values_only=True):
        row = dict(zip(header, excel_row))

        # Get tag (matches censusID from main census) - convert to string
        tag = row.get('tag')
        if tag is None:
            continue
        tag = str(int(tag))  # Convert to int first to handle any float formatting, then to string

        # Get DBH21 value (in mm)
        dbh21_raw = row.get('Dbh21 (in mm)')
        if dbh21_raw is not None and dbh21_raw != 'NA':
            try:
                dbh21_value = float(dbh21_raw)
                dbh21_cm = dbh21_value / 10.0
                census_2021[tag] = {
                    'DBHcensus21': dbh21_value,
                    'dbh21': dbh21_cm
                }
            except (ValueError, TypeError):
                pass

    wb.close()
    return census_2021


def calculate_height(txt_files: list[str]) -> Optional[float]:
    """
    Compute tree height from .txt point cloud files.

    Each line is: x y z (space-separated).
    Height = max(z) - min(z).
    Skips header rows that contain non-numeric values.
    """
    z_min = float('inf')
    z_max = float('-inf')
    found_any = False

    for fpath in txt_files:
        try:
            with open(fpath, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    # Skip header rows with quotes or text
                    line = line.strip()
                    if not line or '"' in line or 'x' in line.lower():
                        continue
                    
                    try:
                        parts = line.split()
                        z = float(parts[2])
                        z_min = min(z_min, z)
                        z_max = max(z_max, z)
                        found_any = True
                    except (ValueError, IndexError):
                        # Skip lines that can't be parsed as numbers
                        continue
        except Exception as e:
            print(f"    Warning: could not read {os.path.basename(fpath)}: {e}")

    if not found_any:
        return None

    return round(z_max - z_min, 4)


def tree_id_from_pointcloud_name(filename: str) -> str:
    """
    Tree ID from a point-cloud filename: the last '_'-separated token, with
    leading zeros removed from numeric IDs. Works for both
    wytham_winter_<id>.txt (2016) and wytham_winter_2022_<id>.txt (2022).
    """
    tree_id_raw = os.path.splitext(filename)[0].split('_')[-1]
    match = re.match(r'^0*(\d+)([a-z]?)$', tree_id_raw)
    if match:
        return match.group(1) + match.group(2)
    return tree_id_raw


def index_pointclouds(pointcloud_dir: str) -> dict:
    """
    Map tree_id -> list of .txt point-cloud paths, searching pointcloud_dir
    and its subfolders. Files are only listed here, not read.
    """
    index = {}
    if not pointcloud_dir:
        return index
    if not os.path.isdir(pointcloud_dir):
        print(f"    Warning: pointcloud directory not found: {pointcloud_dir}")
        return index
    for path in sorted(Path(pointcloud_dir).rglob('*.txt')):
        if path.name.startswith('._'):      # macOS resource-fork files
            continue
        index.setdefault(tree_id_from_pointcloud_name(path.name), []).append(str(path))
    return index


def load_branch_summary(mat_path: str) -> Optional[dict]:
    """
    Tree volume, branch counts and branch volumes by order for one QSM.

    Computed from the branch arrays BOrd (order, 0 = trunk) and BVol (volume,
    LITRES) of the .mat file, NOT from TreeQSM's TreeData summary. TreeData is
    written by TreeQSM before trunk matching / co-dominant adjustment and is
    never updated, so its per-order counts and volumes describe the original
    branch orders. BOrd/BVol hold the modified orders, which are the ones
    the lost/gained branches in branch_matches.csv refer to. (On an
    unmodified file the two agree, up to TreeData's rounding.)

    Returns None if the file cannot be read.
    """
    try:
        mat = scipy.io.loadmat(mat_path, squeeze_me=True, variable_names=['BOrd', 'BVol'])
        border = np.asarray(mat['BOrd'], dtype=float).ravel()
        bvol = np.asarray(mat['BVol'], dtype=float).ravel()
    except Exception as e:
        print(f"    Warning: could not read BOrd/BVol from {os.path.basename(mat_path)}: {e}")
        return None

    def count(mask):
        return int(np.sum(mask))

    def volume(mask):
        return round(float(np.nansum(bvol[mask])), 4)

    is_branch = border >= 1          # everything except the trunk (order 0)
    return {
        'tree_vol':      round(float(np.nansum(bvol)), 4),   # trunk + all branches
        'branches':      count(is_branch),
        'fo_branches':   count(border == 1),
        'so_branches':   count(border == 2),
        'to_branches':   count(border == 3),
        'branch_vol':    volume(is_branch),
        'fo_branch_vol': volume(border == 1),
        'so_branch_vol': volume(border == 2),
        'to_branch_vol': volume(border == 3),
    }


def find_mat_files(tree_id: str, mat_dir: str,
                   year_t2: str = '2022') -> Tuple[Optional[str], Optional[str]]:
    """
    Find the T1 and T2 trunk-matched .mat files for a given tree_id.

    mat_dir is the trunk-matching output folder. tree_<id>/metadata.txt names
    the two selected files ("Output filename:" lines, T1 first, then T2), which
    are stored in mat_dir/best_matches_master/.

    Older runs (e.g. whole_dataset_run_3) also kept a copy of both files in
    tree_<id>/; those are used if present. There, T2 is the file with
    year_t2 (default '2022') in its name and T1 the other one.
    """
    tree_folder = os.path.join(mat_dir, f'tree_{tree_id}')
    if not os.path.isdir(tree_folder):
        return None, None

    # Older layout: .mat copies inside the tree folder
    t1_path = None
    t2_path = None
    for fname in os.listdir(tree_folder):
        if not fname.endswith('.mat'):
            continue
        if year_t2 in fname:
            t2_path = os.path.join(tree_folder, fname)
        else:
            t1_path = os.path.join(tree_folder, fname)
    if t1_path or t2_path:
        return t1_path, t2_path

    # Current layout: names from metadata.txt, files in best_matches_master/
    meta_path = os.path.join(tree_folder, 'metadata.txt')
    if not os.path.isfile(meta_path):
        return None, None
    with open(meta_path) as fh:
        names = re.findall(r'Output filename:\s*(\S+)', fh.read())
    master = os.path.join(mat_dir, 'best_matches_master')
    paths = [os.path.join(master, n) for n in names[:2]]
    paths = [p if os.path.isfile(p) else None for p in paths] + [None, None]
    return paths[0], paths[1]


def find_branch_match_folder(tree_id: str, branch_match_dir: str,
                             year_t1: Optional[str] = None,
                             year_t2: str = '2022') -> Optional[str]:
    """
    Find the branch match output subfolder for a tree_id.

    Subfolder naming: wytham_{tree_id}_{year_t1}_{year_t2}, as written by
    run_matching_pipeline.py (year_t1 None -> 'None'; by default
    wytham_{tree_id}_None_2022).
    """
    folder_name = f'wytham_{tree_id}_{year_t1}_{year_t2}'
    folder_path = os.path.join(branch_match_dir, folder_name)
    if os.path.isdir(folder_path):
        return folder_path
    return None


def parse_branch_matches(folder_path: str) -> dict:
    """
    Parse branch_matches.csv from a tree's branch matching output folder.

    Returns a dict with counts and volumes for lost and gained branches,
    broken down by order:
        branches_lost, fo_branches_lost, so_branches_lost, to_branches_lost,
        branch_vol_lost, fo_branch_vol_lost, so_branch_vol_lost, to_branch_vol_lost,
        branches_gained, fo_branches_gained, so_branches_gained, to_branches_gained,
        branch_vol_gained, fo_branch_vol_gained, so_branch_vol_gained, to_branch_vol_gained
    """
    result = {
        'branches_lost': 0, 'fo_branches_lost': 0,
        'so_branches_lost': 0, 'to_branches_lost': 0,
        'branch_vol_lost': 0.0, 'fo_branch_vol_lost': 0.0,
        'so_branch_vol_lost': 0.0, 'to_branch_vol_lost': 0.0,
        'branches_gained': 0, 'fo_branches_gained': 0,
        'so_branches_gained': 0, 'to_branches_gained': 0,
        'branch_vol_gained': 0.0, 'fo_branch_vol_gained': 0.0,
        'so_branch_vol_gained': 0.0, 'to_branch_vol_gained': 0.0,
    }

    # Find the branch_matches CSV in the folder
    csv_path = None
    for f in os.listdir(folder_path):
        if f.endswith('_branch_matches.csv'):
            csv_path = os.path.join(folder_path, f)
            break

    if csv_path is None:
        print(f"    Warning: no branch_matches.csv found in {folder_path}")
        return result

    # Order mapping: branch order number → prefix
    # 1 = first-order, 2 = second-order, 3 = third-order
    order_prefix = {'1': 'fo', '2': 'so', '3': 'to'}

    try:
        with open(csv_path) as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                status = row.get('Status', '').upper()

                if status == 'LOST':
                    # Lost branches use T1 columns
                    order = row.get('T1_Branch_Order', '')
                    vol_str = row.get('T1_Volume_m3', 'N/A')
                    vol = float(vol_str) if vol_str not in ('N/A', '', None) else 0.0

                    result['branches_lost'] += 1
                    result['branch_vol_lost'] += vol

                    prefix = order_prefix.get(order)
                    if prefix:
                        result[f'{prefix}_branches_lost'] += 1
                        result[f'{prefix}_branch_vol_lost'] += vol

                elif status == 'GAINED':
                    # Gained branches use T2 columns
                    order = row.get('T2_Branch_Order', '')
                    vol_str = row.get('T2_Volume_m3', 'N/A')
                    vol = float(vol_str) if vol_str not in ('N/A', '', None) else 0.0

                    result['branches_gained'] += 1
                    result['branch_vol_gained'] += vol

                    prefix = order_prefix.get(order)
                    if prefix:
                        result[f'{prefix}_branches_gained'] += 1
                        result[f'{prefix}_branch_vol_gained'] += vol

    except Exception as e:
        print(f"    Warning: error parsing {csv_path}: {e}")

    return result


def find_txt_files(tree_id: str, branch_match_dir: str,
                   year_t1: Optional[str] = None, year_t2: str = '2022') -> list[str]:
    """
    Find .txt point cloud files for a tree in its branch match output folder.
    """
    folder = find_branch_match_folder(tree_id, branch_match_dir, year_t1, year_t2)
    if folder is None:
        return []

    return [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.endswith('.txt')
    ]


# ============================================================================
# MAIN PROCESSING
# ============================================================================

def process_tree(tree_id: str, census_row: dict,
                 mat_dir: str, branch_match_dir: str, census_2021_lookup: dict = None,
                 pointcloud_2021_index: dict = None,
                 pointcloud_t1_index: dict = None,
                 year_t1: Optional[str] = None, year_t2: str = '2022') -> dict:
    """
    Build a complete output row for one tree by pulling from all data sources.
    """
    out = {}
    warnings = []

    # --- Identifiers and basic fields (from census) ---
    out['tree_id'] = tree_id
    out['censusID'] = census_row.get('censusID', '')
    out['Dead'] = census_row.get('Dead', '')
    species = census_row.get('species', '')
    out['species'] = species

    # --- Species-based constants ---
    out['carbon_density'] = CARBON_DENSITY.get(species, '')
    out['wood_density'] = WOOD_DENSITY.get(species, '')

    # --- DBH ---
    out['DBHcensus'] = census_row.get('DBHcensus', '')
    out['dbh'] = census_row.get('dbh', '')
    
    # --- 2021 Census DBH ---
    # Use censusID from the 2016 census to look up in the 2021 census (which uses censusID as tag)
    census_id = str(census_row.get('censusID', ''))
    if census_2021_lookup and census_id in census_2021_lookup:
        census_2021_data = census_2021_lookup[census_id]
        out['DBHcensus21'] = census_2021_data.get('DBHcensus21', '')
        out['dbh21'] = census_2021_data.get('dbh21', '')
        
        # Calculate DBH change (dbh21 - dbh)
        dbh_val = census_row.get('dbh')
        if dbh_val is not None and out['dbh21'] != '':
            try:
                dbh_change = float(out['dbh21']) - float(dbh_val)
                out['dbh_change'] = round(dbh_change, 4)
            except (ValueError, TypeError):
                out['dbh_change'] = ''
        else:
            out['dbh_change'] = ''
    else:
        out['DBHcensus21'] = ''
        out['dbh21'] = ''
        out['dbh_change'] = ''
    
    out['location'] = census_row.get('location', '')
    out['use_in_branch_turnover'] = census_row.get('use_in_branch_turnover', '')

    # --- Height from .txt point clouds (T1) ---
    # From --pointcloud-t1-dir if given, otherwise .txt files placed in the
    # tree's branch-matching output folder.
    if pointcloud_t1_index:
        txt_files = pointcloud_t1_index.get(tree_id, [])
    else:
        txt_files = find_txt_files(tree_id, branch_match_dir, year_t1, year_t2)
    if txt_files:
        height = calculate_height(txt_files)
        out['height'] = height if height is not None else ''
        if height is None:
            warnings.append('height: could not calculate from .txt files')
    else:
        out['height'] = ''
        warnings.append('height: no .txt files found')

    # --- 2021 Height from pointcloud (only this tree's files are read) ---
    height_2021 = None
    if pointcloud_2021_index and tree_id in pointcloud_2021_index:
        height_2021 = calculate_height(pointcloud_2021_index[tree_id])
    if height_2021 is not None:
        out['height_2021'] = height_2021
        
        # Calculate height change (height_2021 - height)
        if out['height'] != '' and height_2021 != '':
            try:
                height_val = float(out['height'])
                height_2021_val = float(height_2021)
                height_change = height_2021_val - height_val
                out['height_change'] = round(height_change, 4)
            except (ValueError, TypeError):
                out['height_change'] = ''
        else:
            out['height_change'] = ''
    else:
        out['height_2021'] = ''
        out['height_change'] = ''

    # --- Volumes and branch counts from the trunk-matched .mat files ---
    t1_mat, t2_mat = find_mat_files(tree_id, mat_dir, year_t2)

    # T1
    if t1_mat:
        fields1 = load_branch_summary(t1_mat)
        if fields1 is not None:
            out['tree_vol_t1'] = fields1['tree_vol']
            out['t1_branches'] = fields1['branches']
            out['t1_fo_branches'] = fields1['fo_branches']
            out['t1_so_branches'] = fields1['so_branches']
            out['t1_to_branches'] = fields1['to_branches']
            out['t1_branch_vol'] = fields1['branch_vol']
            out['t1_fo_branch_vol'] = fields1['fo_branch_vol']
            out['t1_so_branch_vol'] = fields1['so_branch_vol']
            out['t1_to_branch_vol'] = fields1['to_branch_vol']
        else:
            warnings.append('T1 .mat file: could not read BOrd/BVol')
    else:
        warnings.append('T1 .mat file: not found')

    # T2
    if t2_mat:
        fields2 = load_branch_summary(t2_mat)
        if fields2 is not None:
            out['tree_vol_t2'] = fields2['tree_vol']
            out['t2_branches'] = fields2['branches']
            out['t2_fo_branches'] = fields2['fo_branches']
            out['t2_so_branches'] = fields2['so_branches']
            out['t2_to_branches'] = fields2['to_branches']
            out['t2_branch_vol'] = fields2['branch_vol']
            out['t2_fo_branch_vol'] = fields2['fo_branch_vol']
            out['t2_so_branch_vol'] = fields2['so_branch_vol']
            out['t2_to_branch_vol'] = fields2['to_branch_vol']
        else:
            warnings.append('T2 .mat file: could not read BOrd/BVol')
    else:
        warnings.append('T2 .mat file: not found')

    # --- Branch matching (lost / gained) ---
    bm_folder = find_branch_match_folder(tree_id, branch_match_dir, year_t1, year_t2)
    if bm_folder:
        bm = parse_branch_matches(bm_folder)
        out.update(bm)
    else:
        warnings.append('branch matching folder: not found')

    # Fill any missing columns with empty string
    for col in OUTPUT_COLUMNS:
        if col not in out:
            out[col] = ''

    return out, warnings


def main():
    parser = argparse.ArgumentParser(
        description='Generate complete branch turnover dataset from census + QSM data.',
    )
    parser.add_argument('--census', required=True,
                        help='Census Excel file listing trees (input template)')
    parser.add_argument('--census-2021', required=True,
                        help='2021 Wytham Woods census Excel file')
    parser.add_argument('--pointcloud-2021-dir', required=True,
                        help='Directory (searched recursively) of 2021/2022 point-cloud .txt files '
                             '(wytham_winter_2022_<id>.txt) used for tree height')
    parser.add_argument('--pointcloud-t1-dir', default=None,
                        help='Directory (searched recursively) of T1/2016 point-cloud .txt files '
                             '(wytham_winter_<id>.txt) used for tree height. If omitted, .txt '
                             'files are looked for in each tree\'s branch-matching output folder.')
    parser.add_argument('--mat-dir', required=True,
                        help='Trunk-matching output folder: tree_<id>/metadata.txt names the '
                             'selected files, which are read from best_matches_master/')
    parser.add_argument('--branch-match-dir', required=True,
                        help='Directory with branch match output subfolders')
    parser.add_argument('--year-t1', default=None,
                        help='Year in the T1 QSM filenames, as given to trunk matching '
                             '(default: none, i.e. no year in the name)')
    parser.add_argument('--year-t2', default='2022',
                        help='Year in the T2 QSM filenames, as given to trunk matching '
                             '(default: %(default)s). Used to find the '
                             'wytham_<id>_<year_t1>_<year_t2> branch-matching folders')
    parser.add_argument('--trees', nargs='+', default=None,
                        help='Only include these tree IDs (default: every tree in the census)')
    parser.add_argument('--output', default='branch_turnover_dataset.csv',
                        help='Output CSV path (default: %(default)s)')
    parser.add_argument('--excluded', default='branch_turnover_excluded_trees.csv',
                        help='Excluded trees CSV path (default: %(default)s)')
    args = parser.parse_args()

    print('=' * 70)
    print('BRANCH TURNOVER DATASET GENERATOR')
    print('=' * 70)
    print(f'Census file:       {args.census}')
    print(f'Mat directory:     {args.mat_dir}')
    print(f'Branch match dir:  {args.branch_match_dir}')
    print(f'Years (T1, T2):    {args.year_t1}, {args.year_t2}')
    print(f'Output:            {args.output}')
    print(f'Excluded list:     {args.excluded}')
    print('=' * 70)

    # ---- Load census ----
    print('\nLoading census data...')
    census_rows = load_census(args.census)
    print(f'  Loaded {len(census_rows)} rows from census')
    if args.trees:
        wanted = set(args.trees)
        census_rows = [r for r in census_rows if r['tree_id'] in wanted]
        missing = wanted - {r['tree_id'] for r in census_rows}
        print(f'  Restricted to {len(census_rows)} requested tree(s)')
        if missing:
            print(f'  Warning: not in census: {sorted(missing)}')

    # ---- Load 2021 census data ----
    print('\nLoading 2021 census data...')
    census_2021_lookup = load_census_2021(args.census_2021)
    print(f'  Loaded {len(census_2021_lookup)} trees from 2021 census')

    # ---- Load 2021 pointcloud heights ----
    print('\nIndexing 2021 pointclouds...')
    pointcloud_2021_index = index_pointclouds(args.pointcloud_2021_dir)
    print(f'  Found point clouds for {len(pointcloud_2021_index)} trees')

    pointcloud_t1_index = None
    if args.pointcloud_t1_dir:
        print('\nIndexing T1 pointclouds...')
        pointcloud_t1_index = index_pointclouds(args.pointcloud_t1_dir)
        print(f'  Found point clouds for {len(pointcloud_t1_index)} trees')

    # ---- Process each tree ----
    included_rows = []
    excluded_ids = []
    warning_log = []

    for i, census_row in enumerate(census_rows):
        tree_id = census_row['tree_id']

        # Check use_in_branch_turnover
        if census_row.get('use_in_branch_turnover', 'No') != 'Yes':
            excluded_ids.append(tree_id)
            continue

        if (i + 1) % 50 == 0 or i == 0:
            print(f'\n  Processing tree {i+1}/{len(census_rows)}: {tree_id}')

        out_row, warnings = process_tree(
            tree_id, census_row,
            mat_dir=args.mat_dir,
            branch_match_dir=args.branch_match_dir,
            census_2021_lookup=census_2021_lookup,
            pointcloud_2021_index=pointcloud_2021_index,
            pointcloud_t1_index=pointcloud_t1_index,
            year_t1=args.year_t1,
            year_t2=args.year_t2,
        )
        included_rows.append(out_row)

        if warnings:
            warning_log.append((tree_id, warnings))

    # ---- Write output CSV ----
    print(f'\n\nWriting output CSV ({len(included_rows)} trees)...')
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)

    with open(args.output, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        for row in included_rows:
            # Only write the columns we want, in order
            writer.writerow({col: row.get(col, '') for col in OUTPUT_COLUMNS})

    print(f'  Saved: {args.output}')

    # ---- Write excluded trees list ----
    print(f'\nWriting excluded trees ({len(excluded_ids)} trees)...')
    os.makedirs(os.path.dirname(args.excluded) or '.', exist_ok=True)

    with open(args.excluded, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['tree_id'])
        for tid in excluded_ids:
            writer.writerow([tid])

    print(f'  Saved: {args.excluded}')

    # ---- Summary ----
    print('\n' + '=' * 70)
    print('SUMMARY')
    print('=' * 70)
    print(f'  Total trees in census:      {len(census_rows)}')
    print(f'  Included (Yes):             {len(included_rows)}')
    print(f'  Excluded (No):              {len(excluded_ids)}')

    if warning_log:
        print(f'\n  Trees with missing data ({len(warning_log)}):')
        for tid, warns in warning_log[:20]:
            for w in warns:
                print(f'    {tid}: {w}')
        if len(warning_log) > 20:
            print(f'    ... and {len(warning_log) - 20} more')

    print('=' * 70)
    print('Done.')


if __name__ == '__main__':
    main()
