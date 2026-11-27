#!/usr/bin/env python3
"""
Analyze all filenames in the raw data directory to identify all unique patterns.

Usage:
    python3 analyze_filenames.py /path/to/raw_qsm_directory
"""

import argparse
from pathlib import Path
from collections import defaultdict
import re

# Directory to analyze (searched recursively for .mat files)
_parser = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument('root_dir', help='Directory containing raw TreeQSM .mat files')
root_dir = Path(_parser.parse_args().root_dir)

# Collect all .mat files
all_files = list(root_dir.rglob('*.mat'))
print(f"Total .mat files found: {len(all_files)}\n")

# Group by patterns
patterns = defaultdict(list)
tree_ids_seen = set()

for file_path in all_files:
    filename = file_path.name
    basename = file_path.stem  # Remove .mat
    
    # Try to identify the pattern
    
    # Check if year is at the start (YYYY_wytham_winter_...)
    has_year_prefix = False
    year_prefix = None
    remainder = basename
    
    if len(basename) > 5 and basename[0:4].isdigit() and basename[4] == '_':
        has_year_prefix = True
        year_prefix = basename[0:4]
        remainder = basename[5:]
    
    # Check for wytham_winter_ marker
    if 'wytham_winter_' not in remainder:
        patterns['NO_WYTHAM_MARKER'].append(filename)
        continue
    
    after_marker = remainder.split('wytham_winter_', 1)[1]
    
    # Check if year is in the middle
    has_year_middle = False
    year_middle = None
    if not has_year_prefix and len(after_marker) > 5 and after_marker[0:4].isdigit() and after_marker[4] == '_':
        has_year_middle = True
        year_middle = after_marker[0:4]
        after_marker_temp = after_marker[5:]
    else:
        after_marker_temp = after_marker
    
    # Check for _codominant_adjusted suffix
    has_codominant = '_codominant_adjusted' in after_marker_temp
    
    # Get the part before _codominant_adjusted
    clean_after = after_marker_temp.replace('_codominant_adjusted', '')
    
    # Now analyze the tree ID and what comes after
    # Try to find pattern: what comes immediately after tree ID?
    
    # Check what the first separator is
    if '-' in clean_after:
        before_dash = clean_after.split('-')[0]
        first_sep = '-'
    elif '_' in clean_after:
        before_dash = clean_after.split('_')[0]
        first_sep = '_'
    else:
        before_dash = clean_after
        first_sep = 'END'
    
    # Analyze what's before the first separator
    # Can be: numeric, numeric+letter, numeric+_XX
    
    if '_' in before_dash:
        # Has underscore, likely numeric_XX pattern
        parts = before_dash.split('_')
        tree_part = parts[0]
        code_part = parts[1] if len(parts) > 1 else ''
        
        pattern_key = f"numeric_CAPS:{len(code_part)}letters"
        if code_part.isupper() and code_part.isalpha():
            pattern_key = f"numeric_{code_part}"
        
        patterns[pattern_key].append(filename)
        tree_ids_seen.add((tree_part, before_dash, filename))
    else:
        # No underscore in tree ID part
        # Check if it ends with letter(s)
        match_numeric = re.match(r'^(\d+)([a-z]*)$', before_dash)
        if match_numeric:
            numeric_part = match_numeric.group(1)
            letter_part = match_numeric.group(2)
            
            if letter_part:
                pattern_key = f"numeric+{len(letter_part)}lowercase"
            else:
                pattern_key = "pure_numeric"
            
            patterns[pattern_key].append(filename)
            tree_ids_seen.add((numeric_part, before_dash, filename))
        else:
            patterns['UNKNOWN_FORMAT'].append(filename)

# Print summary
print("=" * 90)
print("PATTERN SUMMARY")
print("=" * 90)

for pattern_key in sorted(patterns.keys()):
    files = patterns[pattern_key]
    print(f"\n{pattern_key}: {len(files)} files")
    # Show first 5 examples
    for f in files[:5]:
        print(f"  - {f}")
    if len(files) > 5:
        print(f"  ... and {len(files)-5} more")

print("\n" + "=" * 90)
print("DETAILED PATTERN ANALYSIS")
print("=" * 90)

# Re-analyze with more detail
detailed_patterns = defaultdict(lambda: defaultdict(int))

for file_path in all_files:
    filename = file_path.name
    basename = file_path.stem
    
    # Extract year prefix
    year_prefix = None
    remainder = basename
    if len(basename) > 5 and basename[0:4].isdigit() and basename[4] == '_':
        year_prefix = basename[0:4]
        remainder = basename[5:]
    
    if 'wytham_winter_' not in remainder:
        continue
    
    after_marker = remainder.split('wytham_winter_', 1)[1]
    
    # Extract year middle
    year_middle = None
    if not year_prefix and len(after_marker) > 5 and after_marker[0:4].isdigit() and after_marker[4] == '_':
        year_middle = after_marker[0:4]
        after_marker = after_marker[5:]
    
    # Remove codominant
    has_codominant = '_codominant_adjusted' in after_marker
    after_marker = after_marker.replace('_codominant_adjusted', '')
    
    # Build pattern description
    year_str = f"year_prefix={year_prefix}" if year_prefix else ("year_middle" if year_middle else "no_year")
    codominant_str = "codominant" if has_codominant else "normal"
    
    # Get tree ID part (before first - or _)
    if '-' in after_marker:
        tree_and_sep = after_marker.split('-')[0]
        separator = '-'
    elif '_' in after_marker:
        tree_and_sep = after_marker.split('_')[0]
        separator = '_'
    else:
        tree_and_sep = after_marker
        separator = 'END'
    
    # Analyze tree_and_sep
    tree_id_part = tree_and_sep
    underscore_code = None
    if '_' in tree_and_sep:
        parts = tree_and_sep.split('_')
        tree_id_part = parts[0]
        underscore_code = parts[1]
    
    tree_format = "unknown"
    if underscore_code:
        if underscore_code.isupper() and underscore_code.isalpha():
            tree_format = f"numeric_{underscore_code}"
        else:
            tree_format = "numeric_unknown_code"
    elif re.match(r'^\d+[a-z]+$', tree_id_part):
        tree_format = f"numeric+letters({tree_id_part})"
    elif re.match(r'^\d+$', tree_id_part):
        tree_format = f"pure_numeric({tree_id_part})"
    
    full_pattern = f"{year_str} | {tree_format} | sep={separator} | {codominant_str}"
    detailed_patterns[full_pattern][tree_id_part] += 1

for pattern_key in sorted(detailed_patterns.keys()):
    tree_ids = detailed_patterns[pattern_key]
    total_files = sum(tree_ids.values())
    print(f"\n{pattern_key}")
    print(f"  Total files: {total_files}")
    print(f"  Unique tree IDs: {len(tree_ids)}")
    print(f"  Examples: {list(sorted(tree_ids.keys()))[:10]}")

print("\n" + "=" * 90)
print("POTENTIAL TREE ID FORMATS")
print("=" * 90)
print("""
Based on analysis, tree IDs can be:

1. Pure numeric (no suffix):
   - Examples: 491, 10, 973, 1242, 8433, 8367

2. Numeric with single lowercase letter:
   - Examples: 1009a, 122b, 927a, 1861a, 8113a, 8115b, 1268a

3. Tree IDs that appear with uppercase code (metadata, NOT part of ID):
   - Format: {numeric}_XX where XX is 2-letter code
   - Tree ID is just the numeric part
   - Examples: 1242_AP, 8371_CA, 8211_FE, 225_QR
   - This means tree_id=1242, tree_id=8371, etc.

KEY INSIGHT: The 2-letter uppercase code appears ONLY when there's an underscore.
If underscore + 2 uppercase letters appears, the tree ID is everything BEFORE the underscore.
""")
