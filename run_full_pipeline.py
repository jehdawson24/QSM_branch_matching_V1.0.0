#!/usr/bin/env python3
"""
Run the whole branch-turnover workflow from one configuration file.

    1. Trunk matching   pick the best-agreeing pair of QSMs per tree (T1, T2)
                        and split each trunk where the two stop agreeing
                        (qsm_trunk_matching_scripts/run_batch_matching.py)
    2. Branch matching  match branches between T1 and T2, mark lost/gained
                        branches, write PLY files
                        (branch_matching_scripts/run_matching_pipeline.py)
    3. Dataset          one row per tree: census data, height, volumes,
                        branch counts and lost/gained branches
                        (data_aggregation_scripts/generate_branch_turnover_dataset.py)

Each step runs the existing script for that stage, so running the steps
by hand gives the same results.

Usage:
    1. Copy pipeline_config_template.ini (next to this script), e.g. to
       my_config.ini, and fill in the input and output paths.
    2. python3 run_full_pipeline.py my_config.ini

    Options:
        --steps trunk branch dataset   run only some steps (default: all)
        --dry-run                      check the configuration and print the
                                       commands without running them

Output (under output_dir in the configuration):
    1_trunk_matching/       tree_<id>/ folders and best_matches_master/
    2_branch_matching/      wytham_<id>_<year_t1>_<year_t2>/ folders (by default
                            wytham_<id>_None_2022/): match JSON/CSV, marked
                            .mat and .ply files
    3_dataset/              branch_turnover_dataset.csv and
                            branch_turnover_excluded_trees.csv
    logs/                   full console output of each run, and a copy of
                            the configuration used

The 'trees' setting limits the trunk and dataset steps. The branch step always
processes every pair in 1_trunk_matching/best_matches_master/, and
'skip_done' applies to the trunk step only.

Co-dominant stem adjustment (co_dominant_stem_scripts/) is interactive, so it
is not run here. To include it, run it first and point qsm_dir_t1 / qsm_dir_t2
at folders holding, for each QSM, the *_codominant_adjusted.mat file where one
was made and the original file otherwise (see README.md).
"""

import argparse
import configparser
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
CORE = REPO / 'core_branch_matching_workflow'
TRUNK_SCRIPT = CORE / 'qsm_trunk_matching_scripts' / 'run_batch_matching.py'
BRANCH_SCRIPT = CORE / 'branch_matching_scripts' / 'run_matching_pipeline.py'
DATASET_SCRIPT = REPO / 'data_aggregation_scripts' / 'generate_branch_turnover_dataset.py'

STEPS = ['trunk', 'branch', 'dataset']


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

class ConfigError(Exception):
    pass


def read_config(path):
    """Read the .ini file and return a flat dict of settings (strings; '' = not set)."""
    cp = configparser.ConfigParser(inline_comment_prefixes=('#', ';'))
    if not cp.read(path):
        raise ConfigError(f"Cannot read configuration file: {path}")

    def get(section, key, default=''):
        return cp.get(section, key, fallback=default).strip()

    return {
        'qsm_dir_t1':        get('inputs', 'qsm_dir_t1'),
        'qsm_dir_t2':        get('inputs', 'qsm_dir_t2'),
        'year_t1':           get('inputs', 'year_t1'),
        'year_t2':           get('inputs', 'year_t2') or '2022',
        'census_t1_xlsx':    get('inputs', 'census_t1_xlsx'),
        'census_t2_xlsx':    get('inputs', 'census_t2_xlsx'),
        'pointcloud_dir_t1': get('inputs', 'pointcloud_dir_t1'),
        'pointcloud_dir_t2': get('inputs', 'pointcloud_dir_t2'),
        'output_dir':        get('outputs', 'output_dir'),
        'trees':             get('options', 'trees'),
        'skip_done':         get('options', 'skip_done', 'yes'),
        'confidence':        get('options', 'confidence_threshold'),
        'cost':              get('options', 'cost_threshold'),
        'height_window':     get('options', 'height_window'),
        'verbose':           get('options', 'verbose', 'no'),
    }


def as_bool(value):
    v = value.strip().lower()
    if v in ('yes', 'true', '1', 'on'):
        return True
    if v in ('no', 'false', '0', 'off', ''):
        return False
    raise ConfigError(f"Expected yes/no, got {value!r}")


def as_number(name, value):
    if value == '':
        return None
    try:
        return float(value)
    except ValueError:
        raise ConfigError(f"{name} must be a number (or left empty), got {value!r}")


def check_inputs(cfg, steps):
    """Return a list of problems with the configuration for the chosen steps."""
    problems = []

    def need_dir(key, required=True):
        value = cfg[key]
        if not value:
            if required:
                problems.append(f"{key} is not set")
        elif not Path(value).expanduser().is_dir():
            problems.append(f"{key}: folder not found: {value}")

    def need_file(key):
        value = cfg[key]
        if not value:
            problems.append(f"{key} is not set")
        elif not Path(value).expanduser().is_file():
            problems.append(f"{key}: file not found: {value}")

    if not cfg['output_dir']:
        problems.append("output_dir is not set")
    if 'trunk' in steps:
        need_dir('qsm_dir_t1')
        need_dir('qsm_dir_t2', required=False)
    if 'dataset' in steps:
        need_file('census_t1_xlsx')
        need_file('census_t2_xlsx')
        need_dir('pointcloud_dir_t2')
        need_dir('pointcloud_dir_t1', required=False)
    for key in ('confidence', 'cost', 'height_window'):
        try:
            as_number(key, cfg[key])
        except ConfigError as e:
            problems.append(str(e))
    for key in ('skip_done', 'verbose'):
        try:
            as_bool(cfg[key])
        except ConfigError as e:
            problems.append(f"{key}: {e}")
    return problems


# ----------------------------------------------------------------------------
# Commands for each step
# ----------------------------------------------------------------------------

def output_dirs(cfg):
    out = Path(cfg['output_dir']).expanduser()
    return {
        'root': out,
        'trunk': out / '1_trunk_matching',
        'branch': out / '2_branch_matching',
        'dataset': out / '3_dataset',
        'logs': out / 'logs',
    }


def build_commands(cfg, steps):
    """Return [(step, description, command list)] for the chosen steps."""
    d = output_dirs(cfg)
    py = sys.executable
    commands = []

    if 'trunk' in steps:
        cmd = [py, str(TRUNK_SCRIPT), str(Path(cfg['qsm_dir_t1']).expanduser())]
        if cfg['qsm_dir_t2']:
            cmd.append(str(Path(cfg['qsm_dir_t2']).expanduser()))
        cmd += ['-o', str(d['trunk']), '--year-t2', cfg['year_t2']]
        if cfg['year_t1']:
            cmd += ['--year-t1', cfg['year_t1']]
        if cfg['trees']:
            cmd += ['--trees'] + cfg['trees'].replace(',', ' ').split()
        if as_bool(cfg['skip_done']):
            cmd.append('--skip-done')
        commands.append(('trunk', 'Step 1: trunk matching', cmd))

    if 'branch' in steps:
        cmd = [py, str(BRANCH_SCRIPT), '--batch', str(d['trunk'] / 'best_matches_master'),
               '-o', str(d['branch'])]
        for key, flag in (('confidence', '--confidence'), ('cost', '--cost-threshold'),
                          ('height_window', '--height-window')):
            if cfg[key]:
                cmd += [flag, cfg[key]]
        if not as_bool(cfg['verbose']):
            cmd.append('-q')
        commands.append(('branch', 'Step 2: branch matching, marking and PLY files', cmd))

    if 'dataset' in steps:
        cmd = [py, str(DATASET_SCRIPT),
               '--census', str(Path(cfg['census_t1_xlsx']).expanduser()),
               '--census-2021', str(Path(cfg['census_t2_xlsx']).expanduser()),
               '--pointcloud-2021-dir', str(Path(cfg['pointcloud_dir_t2']).expanduser()),
               '--mat-dir', str(d['trunk']),
               '--branch-match-dir', str(d['branch']),
               '--output', str(d['dataset'] / 'branch_turnover_dataset.csv'),
               '--excluded', str(d['dataset'] / 'branch_turnover_excluded_trees.csv'),
               '--year-t2', cfg['year_t2']]
        if cfg['year_t1']:
            cmd += ['--year-t1', cfg['year_t1']]
        if cfg['pointcloud_dir_t1']:
            cmd += ['--pointcloud-t1-dir', str(Path(cfg['pointcloud_dir_t1']).expanduser())]
        if cfg['trees']:
            cmd += ['--trees'] + cfg['trees'].replace(',', ' ').split()
        commands.append(('dataset', 'Step 3: branch turnover dataset', cmd))

    return commands


# ----------------------------------------------------------------------------
# Running
# ----------------------------------------------------------------------------

def run_logged(cmd, log):
    """Run cmd, copying its output to the console and the log; return its exit code."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, cwd=str(REPO),
                            env={**os.environ, 'PYTHONUNBUFFERED': '1',
                                 'PYTHONDONTWRITEBYTECODE': '1'})
    for line in proc.stdout:
        sys.stdout.write(line)
        log.write(line)
    proc.wait()
    log.flush()
    return proc.returncode


def main():
    parser = argparse.ArgumentParser(
        description='Run trunk matching, branch matching and dataset generation '
                    'from one configuration file.',
        epilog='See pipeline_config_template.ini for the configuration format.')
    parser.add_argument('config', help='Configuration .ini file (copy of pipeline_config_template.ini)')
    parser.add_argument('--steps', nargs='+', choices=STEPS, default=STEPS,
                        help='Steps to run (default: all, in order)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Check the configuration and print the commands without running them')
    args = parser.parse_args()
    steps = [s for s in STEPS if s in args.steps]

    try:
        cfg = read_config(args.config)
        problems = check_inputs(cfg, steps)
    except ConfigError as e:
        sys.exit(f"Configuration error: {e}")
    if problems:
        print("Configuration problems:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)

    d = output_dirs(cfg)
    if 'branch' in steps and 'trunk' not in steps and not (d['trunk'] / 'best_matches_master').is_dir():
        sys.exit(f"Step 2 needs the output of step 1, but {d['trunk'] / 'best_matches_master'} "
                 f"does not exist. Run the trunk step first.")
    if 'dataset' in steps and 'branch' not in steps and not d['branch'].is_dir():
        sys.exit(f"Step 3 needs the output of step 2, but {d['branch']} does not exist.")

    commands = build_commands(cfg, steps)

    print("=" * 70)
    print("BRANCH TURNOVER PIPELINE")
    print("=" * 70)
    print(f"Configuration: {Path(args.config).resolve()}")
    print(f"Output folder: {d['root']}")
    print(f"Steps:         {', '.join(steps)}")
    if args.dry_run:
        print("\nDry run: commands that would be run:\n")
        for _, title, cmd in commands:
            print(f"# {title}")
            print(' '.join(f'"{c}"' if ' ' in c else c for c in cmd) + '\n')
        return

    for key in ('root', 'logs'):
        d[key].mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    shutil.copy(args.config, d['logs'] / f'config_{stamp}.ini')
    log_path = d['logs'] / f'pipeline_log_{stamp}.txt'

    with open(log_path, 'w') as log:
        for step, title, cmd in commands:
            banner = f"\n{'=' * 70}\n{title}\n{'=' * 70}\n$ {' '.join(cmd)}\n"
            print(banner)
            log.write(banner)
            t0 = time.time()
            code = run_logged(cmd, log)
            minutes = (time.time() - t0) / 60
            if code != 0:
                msg = f"\n{title} FAILED (exit code {code}) after {minutes:.1f} min. See {log_path}\n"
                print(msg)
                log.write(msg)
                sys.exit(code)
            if step == 'trunk' and not (d['trunk'] / 'best_matches_master').is_dir():
                msg = f"\n{title} produced no best_matches_master folder; stopping. See {log_path}\n"
                print(msg)
                log.write(msg)
                sys.exit(1)
            msg = f"\n{title} finished in {minutes:.1f} min\n"
            print(msg)
            log.write(msg)

    print("=" * 70)
    print("PIPELINE COMPLETE")
    print(f"  Results: {d['root']}")
    print(f"  Log:     {log_path}")
    print("=" * 70)


if __name__ == '__main__':
    main()
