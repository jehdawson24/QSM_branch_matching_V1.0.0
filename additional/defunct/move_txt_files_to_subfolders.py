#!/usr/bin/env python3
"""
Script to move .txt files from a source directory (and all subfolders) to appropriate subdirectories
based on matching tree IDs.

The script recursively searches for .txt files in the source directory and all subdirectories,
extracts the tree ID from each .txt filename, and moves it to the corresponding subfolder
in the destination directory.

Naming convention:
- Source files: wytham_winter_<TREE_ID>.txt (searched recursively in all subfolders)
- Destination folders: wytham_<TREE_ID>_None_2022

Usage:
    python3 move_txt_files_to_subfolders.py <source_dir> <dest_dir>
"""

import os
import shutil
import re
from pathlib import Path
from typing import Optional


def extract_tree_id(filename: str) -> Optional[str]:
    """
    Extract the tree ID from a txt filename.
    
    Expected format: wytham_winter_<TREE_ID>.txt
    
    Args:
        filename: The filename to parse
        
    Returns:
        The tree ID if found, None otherwise
    """
    # Match pattern: wytham_winter_<tree_id>.txt
    match = re.match(r'wytham_winter_(.+?)\.txt$', filename, re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def find_destination_folder(tree_id: str, dest_dir: str) -> Optional[str]:
    """
    Find the destination subfolder that matches the tree ID.
    
    Expected folder format: wytham_<TREE_ID>_None_2022
    
    Args:
        tree_id: The tree ID to match
        dest_dir: The destination directory to search in
        
    Returns:
        The full path to the matching folder if found, None otherwise
    """
    pattern = f'wytham_{tree_id}_None_2022'
    
    try:
        for item in os.listdir(dest_dir):
            if item == pattern:
                full_path = os.path.join(dest_dir, item)
                if os.path.isdir(full_path):
                    return full_path
    except OSError as e:
        print(f"Error reading destination directory: {e}")
    
    return None


def move_files(source_dir: str, dest_dir: str, dry_run: bool = False) -> dict:
    """
    Move .txt files from source directory and all subfolders to their corresponding subfolders.
    
    Args:
        source_dir: Directory containing the .txt files (searched recursively)
        dest_dir: Directory containing the subfolders
        dry_run: If True, only show what would be done without actually moving files
        
    Returns:
        Dictionary with statistics about the operation
    """
    stats = {
        'total_files': 0,
        'moved': 0,
        'failed': 0,
        'not_found': 0,
        'errors': []
    }
    
    # Recursively find all .txt files in source_dir and subdirectories
    txt_files = []
    try:
        for root, dirs, files in os.walk(source_dir):
            for f in files:
                if f.endswith('.txt'):
                    # Store full path relative to source_dir for proper moving
                    full_path = os.path.join(root, f)
                    txt_files.append(full_path)
    except OSError as e:
        print(f"Error reading source directory: {e}")
        return stats
    
    stats['total_files'] = len(txt_files)
    
    print(f"Found {len(txt_files)} .txt files to process")
    print(f"Dry run: {dry_run}\n")
    
    for full_path in sorted(txt_files):
        filename = os.path.basename(full_path)
        tree_id = extract_tree_id(filename)
        
        if not tree_id:
            print(f"⚠️  Could not extract tree ID from: {filename}")
            stats['failed'] += 1
            continue
        
        dest_folder = find_destination_folder(tree_id, dest_dir)
        
        if not dest_folder:
            print(f"❌ No matching folder found for: {filename} (tree ID: {tree_id})")
            stats['not_found'] += 1
            continue
        
        dest_path = os.path.join(dest_folder, filename)
        
        try:
            if dry_run:
                print(f"[DRY RUN] Would move: {full_path} → {os.path.basename(dest_folder)}/")
            else:
                shutil.move(full_path, dest_path)
                print(f"✓ Moved: {filename} → {os.path.basename(dest_folder)}/")
            stats['moved'] += 1
        except Exception as e:
            print(f"✗ Error moving {filename}: {e}")
            stats['failed'] += 1
            stats['errors'].append((filename, str(e)))
    
    return stats


def main():
    """Main entry point for the script."""
    import argparse
    parser = argparse.ArgumentParser(
        description='Move point-cloud .txt files into per-tree branch matching result folders.')
    parser.add_argument('source_dir', help='Directory searched recursively for .txt files')
    parser.add_argument('dest_dir', help='Directory containing wytham_<TREE_ID>_None_2022 subfolders')
    args = parser.parse_args()
    source_dir = args.source_dir
    dest_dir = args.dest_dir
    
    # Verify directories exist
    if not os.path.isdir(source_dir):
        print(f"Error: Source directory not found: {source_dir}")
        return
    
    if not os.path.isdir(dest_dir):
        print(f"Error: Destination directory not found: {dest_dir}")
        return
    
    print("=" * 80)
    print("TXT File Organization Script")
    print("=" * 80)
    print(f"Source: {source_dir}")
    print(f"Destination: {dest_dir}\n")
    
    # First run in dry-run mode
    print("Running in DRY RUN mode first...\n")
    stats_dry = move_files(source_dir, dest_dir, dry_run=True)
    
    print("\n" + "=" * 80)
    print("DRY RUN SUMMARY")
    print("=" * 80)
    print(f"Total files found: {stats_dry['total_files']}")
    print(f"Files that would be moved: {stats_dry['moved']}")
    print(f"Files with no matching folder: {stats_dry['not_found']}")
    print(f"Files with parsing errors: {stats_dry['failed']}")
    
    if stats_dry['errors']:
        print(f"\nErrors encountered:")
        for filename, error in stats_dry['errors']:
            print(f"  - {filename}: {error}")
    
    # Ask for confirmation
    response = input("\nProceed with actual file moves? (yes/no): ").strip().lower()
    
    if response == 'yes':
        print("\n" + "=" * 80)
        print("EXECUTING FILE MOVES")
        print("=" * 80 + "\n")
        stats = move_files(source_dir, dest_dir, dry_run=False)
        
        print("\n" + "=" * 80)
        print("FINAL SUMMARY")
        print("=" * 80)
        print(f"Total files processed: {stats['total_files']}")
        print(f"Successfully moved: {stats['moved']}")
        print(f"No matching folder found: {stats['not_found']}")
        print(f"Errors: {stats['failed']}")
        
        if stats['moved'] == stats['total_files']:
            print("\n✓ All files successfully organized!")
        else:
            print(f"\n⚠️  {stats['not_found'] + stats['failed']} files were not moved.")
    else:
        print("Operation cancelled.")


if __name__ == '__main__':
    main()
