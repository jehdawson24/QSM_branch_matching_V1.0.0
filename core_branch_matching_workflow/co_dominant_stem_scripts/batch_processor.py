#!/usr/bin/env python3
"""
Batch processor for co-dominant stem adjustments.

Provides both a CLI (argparse) and an interactive menu for selecting a
processing mode.  All tree-ID discovery uses the shared parse_filename()
from qsm_loader.

Usage (CLI):
    python3 batch_processor.py interactive --folder /path/to/mats
    python3 batch_processor.py auto        --folder /path/to/mats --training codominant_training_data.json
    python3 batch_processor.py single      --file  /path/to/file.mat
    python3 batch_processor.py train       --training codominant_training_data.json
    python3 batch_processor.py dual        --folder-t1 /path/t1 --folder-t2 /path/t2

    (Running without arguments launches the interactive menu.)

    'train' asks for the folder of .mat files interactively (it has no
    --folder option). 'interactive' and 'dual' let you choose one tree or
    'all' from a numbered list.

Output: <original name>_codominant_adjusted.mat, saved next to each original,
written only when an adjustment is made. Trees/iterations with no candidates,
a declined choice, or no fuzzy match get no adjusted file, so a folder for the
rest of the pipeline needs the adjusted file where one exists and the original
otherwise.
"""

import os
import sys
import argparse
from pathlib import Path

# Ensure parent directory is on the path for qsm_loader
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from qsm_loader import parse_filename

from co_dominant_stem_adjustment_notebook import (
    run_interactive,
    run_batch_interactive,
    run_batch_auto,
    run_batch_dual_timepoint_interactive,
    train_classifier,
    create_classifier_from_training,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _discover_tree_ids(folder_path):
    """Return a sorted list of unique tree IDs found in *folder_path*
    using parse_filename()."""
    tree_ids = set()
    for fname in os.listdir(folder_path):
        if fname.endswith('.mat') and '_codominant_adjusted' not in fname:
            info = parse_filename(fname)
            tid = info.get('tree_id')
            if tid:
                tree_ids.add(tid)
    return sorted(tree_ids)


def _choose_trees(sorted_trees):
    """Let the user pick tree(s) from a numbered list.

    Returns a list of selected tree_id strings.
    """
    print(f"\nFound {len(sorted_trees)} tree(s):")
    for i, tid in enumerate(sorted_trees, 1):
        print(f"  {i:2d}. {tid}")

    user_input = input("\nEnter tree ID, number, or 'all': ").strip()

    if user_input.lower() == 'all':
        return sorted_trees

    try:
        num = int(user_input)
        if 1 <= num <= len(sorted_trees):
            return [sorted_trees[num - 1]]
        print(f"Number must be 1–{len(sorted_trees)}")
        return []
    except ValueError:
        if user_input in sorted_trees:
            return [user_input]
        print(f"Tree ID '{user_input}' not found.")
        return []


# ---------------------------------------------------------------------------
# Workflow functions
# ---------------------------------------------------------------------------

def run_interactive_batch_workflow(folder_path):
    """Interactive batch: one decision per tree, all iterations processed."""
    folder_path = folder_path.strip("'\"")
    tree_ids = _discover_tree_ids(folder_path)
    if not tree_ids:
        print("No trees found in folder")
        return

    selected = _choose_trees(tree_ids)
    if not selected:
        return

    print(f"\nProcessing {len(selected)} tree(s)...\n")
    for tree_id in selected:
        try:
            run_batch_interactive(tree_id, folder_path)
        except KeyboardInterrupt:
            print("\nInterrupted by user")
            break
        except Exception as e:
            print(f"Error processing tree {tree_id}: {e}")
    print("\nBatch processing complete!")


def run_training_workflow(training_file):
    """Collect labelled examples to build a classifier."""
    training_file = training_file.strip("'\"")
    print("\nCollecting training examples…\n")
    try:
        train_classifier(training_file)
    except KeyboardInterrupt:
        print("\nTraining interrupted")
        return

    try:
        create_classifier_from_training(training_file)
        print(f"\n✓ Classifier created from {training_file}")
    except Exception as e:
        print(f"Note: {e}")


def run_automated_batch_workflow(folder_path, training_file):
    """Use trained classifier on all trees."""
    folder_path = folder_path.strip("'\"")
    training_file = training_file.strip("'\"")
    if not os.path.exists(training_file):
        print(f"Training file not found: {training_file}")
        return

    try:
        classifier = create_classifier_from_training(training_file)
    except Exception as e:
        print(f"Error loading classifier: {e}")
        return

    tree_ids = _discover_tree_ids(folder_path)
    if not tree_ids:
        print("No trees found in folder")
        return

    print(f"\nFound {len(tree_ids)} tree(s). Running auto-classifier…\n")
    success = 0
    for tree_id in tree_ids:
        try:
            run_batch_auto(tree_id, folder_path, classifier)
            success += 1
        except KeyboardInterrupt:
            print("\nInterrupted")
            break
        except Exception as e:
            print(f"Error on tree {tree_id}: {e}")

    print(f"\nAutomated processing complete: {success}/{len(tree_ids)} trees")


def run_single_tree_workflow(mat_path):
    """Process a single .mat file interactively."""
    mat_path = mat_path.strip("'\"")
    if not os.path.exists(mat_path):
        print(f"File not found: {mat_path}")
        return
    try:
        run_interactive(mat_path)
    except KeyboardInterrupt:
        print("\nInterrupted")
    except Exception as e:
        print(f"Error: {e}")


def run_dual_timepoint_workflow(folder_t1, folder_t2):
    """Dual-timepoint: apply same adjustment across two timepoints."""
    folder_t1 = folder_t1.strip("'\"")
    folder_t2 = folder_t2.strip("'\"")
    if not os.path.isdir(folder_t1):
        print(f"Invalid T1 path: {folder_t1}")
        return
    if not os.path.isdir(folder_t2):
        print(f"Invalid T2 path: {folder_t2}")
        return

    # Discover trees in T2 (the reference for selection)
    tree_ids = _discover_tree_ids(folder_t2)
    if not tree_ids:
        print("No trees found in T2 folder")
        return

    selected = _choose_trees(tree_ids)
    if not selected:
        return

    for tree_id in selected:
        try:
            run_batch_dual_timepoint_interactive(tree_id, folder_t1, folder_t2)
        except KeyboardInterrupt:
            print("\nInterrupted")
            break
        except Exception as e:
            print(f"Error on tree {tree_id}: {e}")
            import traceback; traceback.print_exc()


# ---------------------------------------------------------------------------
# Interactive menu (fallback when no CLI args)
# ---------------------------------------------------------------------------

def interactive_menu():
    """Present an interactive numbered menu."""
    print("\n" + "="*70)
    print("CO-DOMINANT STEM BATCH PROCESSING SYSTEM")
    print("="*70)
    print("\nChoose a processing mode:")
    print("  1. Interactive Batch (decide once per tree, apply to all iterations)")
    print("  2. Training Mode (collect labelled examples to build classifier)")
    print("  3. Automated Batch (use trained classifier on all trees)")
    print("  4. Process Single Tree (original interactive mode)")
    print("  5. Dual-Timepoint Processing (apply same adjustment across two timepoints)")

    choice = input("\nEnter choice (1-5): ").strip()

    if choice == '1':
        folder = input("Enter folder path: ").strip().strip("'\"")
        run_interactive_batch_workflow(folder)
    elif choice == '2':
        tf = input("Training file [codominant_training_data.json]: ").strip().strip("'\"") or 'codominant_training_data.json'
        run_training_workflow(tf)
    elif choice == '3':
        folder = input("Enter folder path: ").strip().strip("'\"")
        tf = input("Training file [codominant_training_data.json]: ").strip().strip("'\"") or 'codominant_training_data.json'
        run_automated_batch_workflow(folder, tf)
    elif choice == '4':
        mat_path = input("Enter .mat file path: ").strip().strip("'\"")
        run_single_tree_workflow(mat_path)
    elif choice == '5':
        t1 = input("Enter T1 folder path: ").strip().strip("'\"")
        t2 = input("Enter T2 folder path: ").strip().strip("'\"")
        run_dual_timepoint_workflow(t1, t2)
    else:
        print("Invalid choice")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        description="Batch processor for co-dominant stem adjustments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest='mode')

    # interactive
    p_int = sub.add_parser('interactive', help='Interactive batch (one decision per tree)')
    p_int.add_argument('--folder', required=True, help='Folder containing QSM .mat files')

    # train
    p_trn = sub.add_parser('train', help='Training mode')
    p_trn.add_argument('--training', default='codominant_training_data.json', help='Training data JSON file')

    # auto
    p_auto = sub.add_parser('auto', help='Automated batch using trained classifier')
    p_auto.add_argument('--folder', required=True, help='Folder containing QSM .mat files')
    p_auto.add_argument('--training', default='codominant_training_data.json', help='Training data JSON file')

    # single
    p_single = sub.add_parser('single', help='Process single .mat file')
    p_single.add_argument('--file', required=True, help='Path to .mat file')

    # dual
    p_dual = sub.add_parser('dual', help='Dual-timepoint processing')
    p_dual.add_argument('--folder-t1', required=True, help='T1 folder path')
    p_dual.add_argument('--folder-t2', required=True, help='T2 folder path')

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.mode is None:
        # No subcommand → fall back to interactive menu
        interactive_menu()
        return

    if args.mode == 'interactive':
        run_interactive_batch_workflow(args.folder)
    elif args.mode == 'train':
        run_training_workflow(args.training)
    elif args.mode == 'auto':
        run_automated_batch_workflow(args.folder, args.training)
    elif args.mode == 'single':
        run_single_tree_workflow(args.file)
    elif args.mode == 'dual':
        run_dual_timepoint_workflow(args.folder_t1, args.folder_t2)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nExiting...")
        sys.exit(0)
