#!/usr/bin/env python3
"""
Data Aggregation Script
Combines data from multiple locations (.mat, .csv, .xlsx, .txt files) into a unified CSV file.

Usage:
    python3 data_aggregation_script.py

The script will prompt you for data locations and compile everything into a single CSV with these columns:
    - TLSTreeID
    - CensusTreeID
    - Species
    - DBH
    - HeightPC
    - Location
    - Overall branch turnover rate
    - Branch turnover rate O1/O2/O3
    - Total Tree volume T1/T2
    - Total number of branches T1/T2
    - Number of First/Second/Third order branches T1/T2
    - Biomass First/Second/Third order branches T1/T2
"""

import os
import sys
import csv
import json
import glob
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np

# Import qsm_loader for .mat file handling
try:
    import qsm_loader
    HAS_QSM_LOADER = True
except ImportError:
    HAS_QSM_LOADER = False
    print("WARNING: qsm_loader not found in path. .mat file support disabled.")

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    print("WARNING: pandas not found. .xlsx file support disabled.")


# Define output columns
OUTPUT_COLUMNS = [
    'TLSTreeID',
    'CensusTreeID',
    'Species',
    'DBH',
    'HeightPC',
    'Location',
    'Overall branch turnover rate',
    'Branch turnover rate O1',
    'Branch turnover rate O2',
    'Branch turnover rate O3',
    'Total Tree volume T1',
    'Total tree volume T2',
    'Total number of branches T1',
    'Total number of branches T2',
    'Number of First order branches T1',
    'Number of First order branches T2',
    'Number of Second order branches T1',
    'Number of Second order branches T2',
    'Number of Third order branches T1',
    'Number of third order branches T2',
    'Biomass First order branches T1',
    'Biomass First order branches T2',
    'Biomass Second order branches T1',
    'Biomass Second order branches T2',
    'Biomass Third order branches T1',
    'Biomass third order branches T2',
]


class DataAggregator:
    """Aggregates data from multiple sources into a unified format."""
    
    def __init__(self):
        self.records = []
    
    def load_mat_file(self, filepath: str, location: str = "") -> List[Dict[str, Any]]:
        """
        Load data from .mat file using qsm_loader.
        Extracts TreeQSM properties and branch statistics.
        """
        if not HAS_QSM_LOADER:
            print(f"  ERROR: Cannot load .mat file without qsm_loader. Skipping {filepath}")
            return []
        
        try:
            # Use qsm_loader to load the .mat file
            qsm = qsm_loader.load(filepath)
            records = []
            
            # Extract metadata and statistics from loaded QSM
            record = {col: "" for col in OUTPUT_COLUMNS}
            record['Location'] = location
            
            # Try to extract tree ID from filename if available
            filename = os.path.basename(filepath)
            parse_result = qsm_loader.parse_filename(filename)
            if parse_result['tree_id']:
                record['TLSTreeID'] = parse_result['tree_id']
            
            # Extract branch statistics
            if 'BOrd' in qsm:
                # Count branches by order
                bord = qsm['BOrd']
                for order in [1, 2, 3]:
                    count = np.sum(bord == order)
                    col_key = f'Number of First order branches T1' if order == 1 else \
                              f'Number of Second order branches T1' if order == 2 else \
                              f'Number of Third order branches T1'
                    record[col_key] = count
            
            # Extract volume data
            if 'BVol' in qsm:
                total_vol = np.nansum(qsm['BVol'])
                if not np.isnan(total_vol):
                    record['Total Tree volume T1'] = round(total_vol, 4)
            
            # Extract biomass by order (if BVol represents volume)
            if 'BVol' in qsm and 'BOrd' in qsm:
                bord = qsm['BOrd']
                bvol = qsm['BVol']
                for order in [1, 2, 3]:
                    mask = bord == order
                    order_biomass = np.nansum(bvol[mask])
                    if not np.isnan(order_biomass):
                        col_key = f'Biomass First order branches T1' if order == 1 else \
                                  f'Biomass Second order branches T1' if order == 2 else \
                                  f'Biomass Third order branches T1'
                        record[col_key] = round(order_biomass, 4)
            
            records.append(record)
            return records
        except Exception as e:
            print(f"  ERROR loading .mat file {filepath}: {e}")
            return []
    
    def load_csv_file(self, filepath: str, location: str = "") -> List[Dict[str, Any]]:
        """
        Load data from .csv file.
        Expects first row to be tree_id or TLSTreeID, with relevant columns.
        """
        try:
            records = []
            with open(filepath, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    record = self._standardize_row(row, location, filepath)
                    if record:
                        records.append(record)
            return records
        except Exception as e:
            print(f"  ERROR loading .csv file {filepath}: {e}")
            return []
    
    def load_xlsx_file(self, filepath: str, location: str = "") -> List[Dict[str, Any]]:
        """
        Load data from .xlsx file.
        """
        if not HAS_PANDAS:
            print(f"  ERROR: Cannot load .xlsx file without pandas. Skipping {filepath}")
            return []
        
        try:
            df = pd.read_excel(filepath)
            records = []
            for _, row in df.iterrows():
                record = self._standardize_row(dict(row), location, filepath)
                if record:
                    records.append(record)
            return records
        except Exception as e:
            print(f"  ERROR loading .xlsx file {filepath}: {e}")
            return []
    
    def load_txt_file(self, filepath: str, location: str = "") -> List[Dict[str, Any]]:
        """
        Load data from .txt file.
        Supports tab or space-delimited format.
        """
        try:
            records = []
            
            # Try tab-delimited first
            with open(filepath, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            if not lines:
                return records
            
            # Detect delimiter
            header_line = lines[0].strip()
            delimiter = '\t' if '\t' in header_line else ' '
            
            # Parse header
            header = [h.strip() for h in header_line.split(delimiter)]
            
            # Parse data rows
            for line in lines[1:]:
                if not line.strip():
                    continue
                values = [v.strip() for v in line.split(delimiter)]
                if len(values) == len(header):
                    row_dict = dict(zip(header, values))
                    record = self._standardize_row(row_dict, location, filepath)
                    if record:
                        records.append(record)
            
            return records
        except Exception as e:
            print(f"  ERROR loading .txt file {filepath}: {e}")
            return []
    
    def _standardize_row(self, row: Dict[str, Any], location: str, source: str) -> Dict[str, Any]:
        """
        Standardize a row from any source format to output columns.
        Maps common column names to standardized output columns.
        """
        record = {col: "" for col in OUTPUT_COLUMNS}
        record['Location'] = location
        
        # Mapping of common column names to output columns
        column_mappings = {
            'tlstreeid': 'TLSTreeID',
            'tree_id': 'TLSTreeID',
            'treeqsmid': 'TLSTreeID',
            'tls_tree_id': 'TLSTreeID',
            'censustreeud': 'CensusTreeID',
            'census_id': 'CensusTreeID',
            'census_tree_id': 'CensusTreeID',
            'species': 'Species',
            'sp': 'Species',
            'dbh': 'DBH',
            'diameter': 'DBH',
            'height': 'HeightPC',
            'heightpc': 'HeightPC',
            'height_pc': 'HeightPC',
            'turnover_rate': 'Overall branch turnover rate',
            'overall_branch_turnover_rate': 'Overall branch turnover rate',
            'branch_turnover_rate_o1': 'Branch turnover rate O1',
            'turnover_o1': 'Branch turnover rate O1',
            'branch_turnover_rate_o2': 'Branch turnover rate O2',
            'turnover_o2': 'Branch turnover rate O2',
            'branch_turnover_rate_o3': 'Branch turnover rate O3',
            'turnover_o3': 'Branch turnover rate O3',
            'total_volume_t1': 'Total Tree volume T1',
            'volume_t1': 'Total Tree volume T1',
            'total_volume_t2': 'Total tree volume T2',
            'volume_t2': 'Total tree volume T2',
            'total_branches_t1': 'Total number of branches T1',
            'num_branches_t1': 'Total number of branches T1',
            'total_branches_t2': 'Total number of branches T2',
            'num_branches_t2': 'Total number of branches T2',
            'first_order_branches_t1': 'Number of First order branches T1',
            'o1_branches_t1': 'Number of First order branches T1',
            'first_order_branches_t2': 'Number of First order branches T2',
            'o1_branches_t2': 'Number of First order branches T2',
            'second_order_branches_t1': 'Number of Second order branches T1',
            'o2_branches_t1': 'Number of Second order branches T1',
            'second_order_branches_t2': 'Number of Second order branches T2',
            'o2_branches_t2': 'Number of Second order branches T2',
            'third_order_branches_t1': 'Number of Third order branches T1',
            'o3_branches_t1': 'Number of Third order branches T1',
            'third_order_branches_t2': 'Number of third order branches T2',
            'o3_branches_t2': 'Number of third order branches T2',
            'biomass_o1_t1': 'Biomass First order branches T1',
            'first_order_biomass_t1': 'Biomass First order branches T1',
            'biomass_o1_t2': 'Biomass First order branches T2',
            'first_order_biomass_t2': 'Biomass First order branches T2',
            'biomass_o2_t1': 'Biomass Second order branches T1',
            'second_order_biomass_t1': 'Biomass Second order branches T1',
            'biomass_o2_t2': 'Biomass Second order branches T2',
            'second_order_biomass_t2': 'Biomass Second order branches T2',
            'biomass_o3_t1': 'Biomass Third order branches T1',
            'third_order_biomass_t1': 'Biomass Third order branches T1',
            'biomass_o3_t2': 'Biomass third order branches T2',
            'third_order_biomass_t2': 'Biomass third order branches T2',
        }
        
        # Map fields from input row to standardized columns
        for input_col, value in row.items():
            if isinstance(input_col, str):
                normalized_col = input_col.lower().strip()
                if normalized_col in column_mappings:
                    output_col = column_mappings[normalized_col]
                    record[output_col] = self._convert_value(value)
        
        # Only include record if it has at least a tree ID
        if record['TLSTreeID']:
            return record
        return None
    
    def _to_float(self, value: Any) -> float:
        """Convert value to float, handling numpy arrays and strings."""
        if isinstance(value, np.ndarray):
            if value.size > 0:
                return float(value.flatten()[0])
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None
    
    def _convert_value(self, value: Any) -> str:
        """Convert value to string, handling various types."""
        if value is None or value == "" or (isinstance(value, float) and np.isnan(value)):
            return ""
        if isinstance(value, (int, float)):
            return str(value)
        if isinstance(value, np.ndarray):
            if value.size > 0:
                return str(value.flatten()[0])
            return ""
        return str(value).strip()
    
    def load_directory(self, directory: str, location_name: str = ""):
        """
        Load all supported files from a directory.
        """
        print(f"\nLoading data from: {directory}")
        if not location_name:
            location_name = os.path.basename(directory)
        
        file_count = 0
        
        # .mat files
        for filepath in glob.glob(os.path.join(directory, "*.mat")):
            print(f"  Loading {os.path.basename(filepath)}...")
            records = self.load_mat_file(filepath, location_name)
            self.records.extend(records)
            file_count += 1
        
        # .csv files
        for filepath in glob.glob(os.path.join(directory, "*.csv")):
            print(f"  Loading {os.path.basename(filepath)}...")
            records = self.load_csv_file(filepath, location_name)
            self.records.extend(records)
            file_count += 1
        
        # .xlsx files
        for filepath in glob.glob(os.path.join(directory, "*.xlsx")):
            print(f"  Loading {os.path.basename(filepath)}...")
            records = self.load_xlsx_file(filepath, location_name)
            self.records.extend(records)
            file_count += 1
        
        # .txt files
        for filepath in glob.glob(os.path.join(directory, "*.txt")):
            print(f"  Loading {os.path.basename(filepath)}...")
            records = self.load_txt_file(filepath, location_name)
            self.records.extend(records)
            file_count += 1
        
        print(f"  Loaded {len(self.records)} records from {file_count} files")
    
    def load_file(self, filepath: str, location_name: str = ""):
        """
        Load a single file by extension.
        """
        filepath = os.path.expanduser(filepath)
        
        if not os.path.exists(filepath):
            print(f"ERROR: File not found: {filepath}")
            return
        
        if not location_name:
            location_name = os.path.basename(os.path.dirname(filepath))
        
        ext = os.path.splitext(filepath)[1].lower()
        print(f"Loading {os.path.basename(filepath)}...")
        
        if ext == ".mat":
            records = self.load_mat_file(filepath, location_name)
        elif ext == ".csv":
            records = self.load_csv_file(filepath, location_name)
        elif ext == ".xlsx":
            records = self.load_xlsx_file(filepath, location_name)
        elif ext == ".txt":
            records = self.load_txt_file(filepath, location_name)
        else:
            print(f"ERROR: Unsupported file type: {ext}")
            return
        
        self.records.extend(records)
        print(f"  Loaded {len(records)} records")
    
    def save_to_csv(self, output_path: str):
        """
        Save aggregated records to CSV file.
        """
        output_path = os.path.expanduser(output_path)
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        
        try:
            with open(output_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
                writer.writeheader()
                writer.writerows(self.records)
            
            print(f"\nSuccessfully saved {len(self.records)} records to:")
            print(f"  {output_path}")
        except Exception as e:
            print(f"ERROR saving to CSV: {e}")
    
    def print_summary(self):
        """Print summary of loaded data."""
        print("\n" + "="*60)
        print("DATA AGGREGATION SUMMARY")
        print("="*60)
        print(f"Total records loaded: {len(self.records)}")
        
        if self.records:
            locations = set()
            for record in self.records:
                locations.add(record.get('Location', 'Unknown'))
            
            print(f"Unique locations: {len(locations)}")
            for loc in sorted(locations):
                count = sum(1 for r in self.records if r.get('Location') == loc)
                print(f"  - {loc}: {count} records")
            
            # Check data completeness
            completeness = {}
            for col in OUTPUT_COLUMNS:
                filled = sum(1 for r in self.records if r.get(col) and str(r.get(col)).strip())
                completeness[col] = (filled / len(self.records) * 100) if self.records else 0
            
            print("\nData completeness by column:")
            for col in OUTPUT_COLUMNS:
                pct = completeness[col]
                bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
                print(f"  {col:40s} {bar} {pct:5.1f}%")
        
        print("="*60)


def prompt_for_input() -> Tuple[List[Tuple[str, str]], str]:
    """
    Prompt user for data locations and output path.
    Returns: (list of (path, location_name) tuples, output_path)
    """
    print("\n" + "="*60)
    print("DATA AGGREGATION TOOL")
    print("="*60)
    print("\nThis tool will combine data from multiple locations")
    print("into a single CSV file.\n")
    
    locations = []
    
    while True:
        print(f"\nLocation {len(locations) + 1}:")
        path = input("Enter path (file or directory), or 'done' to proceed: ").strip()
        
        if path.lower() == 'done':
            if not locations:
                print("ERROR: Please add at least one location.")
                continue
            break
        
        if not path:
            print("ERROR: Path cannot be empty.")
            continue
        
        path = os.path.expanduser(path)
        
        if not os.path.exists(path):
            print(f"ERROR: Path does not exist: {path}")
            continue
        
        location_name = input("Enter location name (or press Enter for auto): ").strip()
        if not location_name:
            location_name = os.path.basename(path)
        
        locations.append((path, location_name))
        print(f"✓ Added: {path} (as '{location_name}')")
    
    # Get output path
    print("\n" + "-"*60)
    output_path = input("Enter output CSV path: ").strip()
    if not output_path:
        output_path = "aggregated_data.csv"
    
    print(f"✓ Output will be saved to: {output_path}")
    
    return locations, output_path


def main():
    """Main entry point."""
    locations, output_path = prompt_for_input()
    
    aggregator = DataAggregator()
    
    # Load all locations
    for path, location_name in locations:
        if os.path.isdir(path):
            aggregator.load_directory(path, location_name)
        else:
            aggregator.load_file(path, location_name)
    
    # Print summary
    aggregator.print_summary()
    
    # Save output
    if aggregator.records:
        aggregator.save_to_csv(output_path)
    else:
        print("ERROR: No records loaded. Output file not created.")


if __name__ == "__main__":
    main()
