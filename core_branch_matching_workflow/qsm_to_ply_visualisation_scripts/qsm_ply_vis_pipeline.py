#!/usr/bin/env python3
"""
QSM .mat → .ply pipeline

Converts TreeQSM v2.0 MATLAB output files (.mat) to PLY cylinder meshes for
CloudCompare. The command-line pipeline (run_pipeline) works in memory: it
builds a 9-column cylinder table per .mat file (mat_to_cyl_data) and writes
the .ply directly; no .cyl files are written. (mat_to_cyl and
convert_all_mat_files can still write cyl_*.txt files, but the pipeline does
not call them.)

Each PLY vertex has a 'color_value' scalar field, by default BoC column 2
(MATLAB numbering; the branch order of the cylinder):
  - unmarked TreeQSM .mat files: 0 = trunk, 1 = first-order, 2 = second-order, ...
  - *_marked.mat files from mark_gained_lost_branches.py / run_matching_pipeline.py:
    0 = lost or gained branch, 1 = trunk, 2 = first-order, 3 = second-order, ...

Author: Refactored from combined notebook
"""

import os
import glob
import math
import scipy.io
import numpy as np
import argparse


# ============================================================================
# Configuration
# ============================================================================

# Column index for coloring. mat_to_cyl_data produces 9 columns, so valid
# values are 0-8: 0=radius, 1=length, 2-4=start x/y/z, 5-7=axis x/y/z,
# 8=branch order (BoC column 2). Any larger index gives color_value 0.
COLOR_VARIABLE_INDEX = 8


# ============================================================================
# PLY Header and Face Template
# ============================================================================

def create_ply_header(n_vertices, n_faces):
    """Generate PLY header with correct vertex and face counts."""
    return [
        "ply",
        "format ascii 1.0",
        "comment Author: Cornelis",
        "obj_info Generated using Python",
        f"element vertex {n_vertices}",
        "property float x",
        "property float y",
        "property float z",
        "property float color_value",
        f"element face {n_faces}",
        "property list uchar int vertex_indices",
        "end_header"
    ]


# Standard cylinder face topology. Each cylinder has 50 vertices, in the order
# create_cylinder_vertices produces them:
#   0 = bottom centre, 1 = top centre,
#   2-25 = bottom circle, 26-49 = top circle (same 24 angles, 15 degrees apart).
# Faces 1-24 fan the bottom cap around vertex 0, faces 25-48 fan the top cap
# around vertex 1, and faces 49-96 join bottom point k to top point k + 24.
CYLINDER_FACES = [
    [3, 0, 3, 2], [3, 0, 4, 3], [3, 0, 5, 4], [3, 0, 6, 5], [3, 0, 7, 6], [3, 0, 8, 7],
    [3, 0, 9, 8], [3, 0, 10, 9], [3, 0, 11, 10], [3, 0, 12, 11], [3, 0, 13, 12], [3, 0, 14, 13],
    [3, 0, 15, 14], [3, 0, 16, 15], [3, 0, 17, 16], [3, 0, 18, 17], [3, 0, 19, 18], [3, 0, 20, 19],
    [3, 0, 21, 20], [3, 0, 22, 21], [3, 0, 23, 22], [3, 0, 24, 23], [3, 0, 25, 24], [3, 0, 2, 25],
    [3, 1, 26, 27], [3, 1, 27, 28], [3, 1, 28, 29], [3, 1, 29, 30], [3, 1, 30, 31], [3, 1, 31, 32],
    [3, 1, 32, 33], [3, 1, 33, 34], [3, 1, 34, 35], [3, 1, 35, 36], [3, 1, 36, 37], [3, 1, 37, 38],
    [3, 1, 38, 39], [3, 1, 39, 40], [3, 1, 40, 41], [3, 1, 41, 42], [3, 1, 42, 43], [3, 1, 43, 44],
    [3, 1, 44, 45], [3, 1, 45, 46], [3, 1, 46, 47], [3, 1, 47, 48], [3, 1, 48, 49], [3, 1, 49, 26],
    [3, 2, 3, 26], [3, 26, 3, 27], [3, 3, 4, 27], [3, 27, 4, 28], [3, 4, 5, 28], [3, 28, 5, 29],
    [3, 5, 6, 29], [3, 29, 6, 30], [3, 6, 7, 30], [3, 30, 7, 31], [3, 7, 8, 31], [3, 31, 8, 32],
    [3, 8, 9, 32], [3, 32, 9, 33], [3, 9, 10, 33], [3, 33, 10, 34], [3, 10, 11, 34], [3, 34, 11, 35],
    [3, 11, 12, 35], [3, 35, 12, 36], [3, 12, 13, 36], [3, 36, 13, 37], [3, 13, 14, 37], [3, 37, 14, 38],
    [3, 14, 15, 38], [3, 38, 15, 39], [3, 15, 16, 39], [3, 39, 16, 40], [3, 16, 17, 40], [3, 40, 17, 41],
    [3, 17, 18, 41], [3, 41, 18, 42], [3, 18, 19, 42], [3, 42, 19, 43], [3, 19, 20, 43], [3, 43, 20, 44],
    [3, 20, 21, 44], [3, 44, 21, 45], [3, 21, 22, 45], [3, 45, 22, 46], [3, 22, 23, 46], [3, 46, 23, 47],
    [3, 23, 24, 47], [3, 47, 24, 48], [3, 24, 25, 48], [3, 48, 25, 49], [3, 25, 2, 49], [3, 49, 2, 26]
]


# ============================================================================
# Stage 1: MAT to CYL Conversion
# ============================================================================

def mat_to_cyl_data(mat_file_path):
    """
    Convert TreeQSM v2.0 MATLAB file to cylinder data (in memory, no file save).
    
    Args:
        mat_file_path: Path to .mat file
    
    Returns:
        Numpy array of cylinder data, or None if failed
    """
    try:
        model = scipy.io.loadmat(mat_file_path)
    except Exception as e:
        print(f"Error loading {mat_file_path}: {e}")
        return None
    
    try:
        rad = model['Rad']
        length = model['Len']
        start = model['Sta']
        axis = model['Axe']
        b_order = model['BoC']
        
        all_cyl_metrics = []
        for j in range(len(rad)):
            all_cyl_metrics.append([
                float(rad[j][0]),
                float(length[j][0]),
                float(start[j, 0]), float(start[j, 1]), float(start[j, 2]),
                float(axis[j, 0]),  float(axis[j, 1]),  float(axis[j, 2]),
                int(b_order[j, 1]),
            ])
        
        return np.array(all_cyl_metrics, dtype=object)
        
    except Exception as e:
        print(f"Error processing {mat_file_path}: {e}")
        return None


def mat_to_cyl(mat_file_path, output_cyl_path):
    """
    Convert TreeQSM v2.0 MATLAB file to cylinder format (deprecated).
    Use mat_to_cyl_data() instead for in-memory conversion.
    
    Args:
        mat_file_path: Path to .mat file
        output_cyl_path: Path to write .cyl file
    """
    cyl_data = mat_to_cyl_data(mat_file_path)
    if cyl_data is None:
        return False
    
    try:
        fmt = ["%.10f", "%.10f", "%.10f", "%.10f", "%.10f", "%.10f", "%.10f", "%.10f", "%d"]
        np.savetxt(output_cyl_path, cyl_data, fmt=fmt, delimiter="\t")
        return True
    except Exception as e:
        print(f"Error saving {output_cyl_path}: {e}")
        return False


def convert_all_mat_files(input_dir, output_dir=None):
    """
    Find and convert all .mat files (except ModelData) to .cyl format.
    Recursively searches all subdirectories.
    
    Args:
        input_dir: Root directory to search
        output_dir: Output directory (if None, uses same folder as input file)
    """
    # Find all .mat files recursively
    mat_files = sorted(glob.glob(os.path.join(input_dir, "**", "*.mat"), recursive=True))
    successful = 0
    total = 0
    
    for mat_file in mat_files:
        if "ModelData" in mat_file:
            continue
        
        total += 1
        file_name = os.path.basename(mat_file).split('.mat')[0]
        
        # Determine output folder: either same as input file or specified output_dir
        if output_dir is None:
            # Output to same folder as the .mat file
            mat_folder = os.path.dirname(mat_file)
            output_file = os.path.join(mat_folder, f"cyl_{file_name}.txt")
        else:
            # Use specified output directory
            output_file = os.path.join(output_dir, f"cyl_{file_name}.txt")
            # Create output directory if it doesn't exist
            os.makedirs(output_dir, exist_ok=True)
        
        print(f"Converting: {file_name} (from {os.path.dirname(mat_file)})")
        if mat_to_cyl(mat_file, output_file):
            successful += 1
    
    print(f"\nConverted {successful}/{total} .mat files to .cyl format")
    return successful


# ============================================================================
# Stage 2: CYL to PLY Conversion
# ============================================================================

def dot_product(v1, v2):
    """Calculate dot product of two vectors."""
    return sum(p * q for p, q in zip(v1, v2))


def rotation_matrix(axis, angle):
    """
    Compute rotation matrix using Rodrigues' formula.
    
    Args:
        axis: Unit vector specifying rotation axis
        angle: Rotation angle in radians
    
    Returns:
        3x3 rotation matrix
    """
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    cos_comp = 1 - cos_a
    
    R = [
        [axis[0]**2 * cos_comp + cos_a,
         axis[0] * axis[1] * cos_comp - axis[2] * sin_a,
         axis[0] * axis[2] * cos_comp + axis[1] * sin_a],
        [axis[0] * axis[1] * cos_comp + axis[2] * sin_a,
         axis[1]**2 * cos_comp + cos_a,
         axis[1] * axis[2] * cos_comp - axis[0] * sin_a],
        [axis[0] * axis[2] * cos_comp - axis[1] * sin_a,
         axis[1] * axis[2] * cos_comp + axis[0] * sin_a,
         axis[2]**2 * cos_comp + cos_a]
    ]
    return R


def rotate_point(point, rotation_matrix, start_point):
    """Apply rotation and translation to a point."""
    x = point[0] * rotation_matrix[0][0] + point[1] * rotation_matrix[0][1] + point[2] * rotation_matrix[0][2]
    y = point[0] * rotation_matrix[1][0] + point[1] * rotation_matrix[1][1] + point[2] * rotation_matrix[1][2]
    z = point[0] * rotation_matrix[2][0] + point[1] * rotation_matrix[2][1] + point[2] * rotation_matrix[2][2]
    
    return [x + start_point[0], y + start_point[1], z + start_point[2]]


def create_cylinder_vertices(radius, length, start_point, axis):
    """
    Create 50 vertices for a single cylinder: 2 center points + 48 circle points.
    
    Args:
        radius: Cylinder radius
        length: Cylinder length (along z before rotation)
        start_point: (x, y, z) starting position
        axis: (x, y, z) unit vector defining cylinder direction
    
    Returns:
        List of 50 [x, y, z] vertex positions
    """
    n_circle_points = 24
    
    # Create base cylinder (before rotation)
    p_bottom = [0.0, 0.0, 0.0]
    p_top = [0.0, 0.0, length]
    
    # Circle points: the whole bottom circle (vertices 2-25), then the whole
    # top circle (vertices 26-49), the order CYLINDER_FACES expects.
    circle_angles = [2 * math.pi * i / n_circle_points for i in range(n_circle_points)]
    circle_points = (
        [[radius * math.cos(angle), radius * math.sin(angle), 0.0] for angle in circle_angles]
        + [[radius * math.cos(angle), radius * math.sin(angle), length] for angle in circle_angles]
    )
    
    # Compute rotation to align cylinder with axis
    z_axis = [0, 0, 1]
    rotation_axis = [
        z_axis[1] * axis[2] - axis[1] * z_axis[2],
        z_axis[2] * axis[0] - axis[2] * z_axis[0],
        z_axis[0] * axis[1] - axis[0] * z_axis[1]
    ]
    
    rotation_axis_norm = math.sqrt(sum(x**2 for x in rotation_axis))
    if rotation_axis_norm > 1e-10:
        rotation_axis = [x / rotation_axis_norm for x in rotation_axis]
        # Angle between +z and the cylinder axis (clamped against rounding)
        axis_norm = math.sqrt(sum(x**2 for x in axis))
        cos_angle = max(-1.0, min(1.0, dot_product(z_axis, axis) / axis_norm))
        R = rotation_matrix(rotation_axis, math.acos(cos_angle))
    elif axis[2] >= 0:
        # Axis already points straight up: no rotation needed
        R = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    else:
        # Axis points straight down: turn the cylinder upside down
        R = rotation_matrix([1.0, 0.0, 0.0], math.pi)

    # Apply rotation and translation (to start_point) to every vertex
    return [rotate_point(p, R, start_point) for p in [p_bottom, p_top] + circle_points]


def cyl_to_ply(cyl_data, output_ply_path, color_var_index=COLOR_VARIABLE_INDEX):
    """
    Convert cylinder data to PLY format with color mapping.
    
    Args:
        cyl_data: Numpy array of cylinder data (from mat_to_cyl_data) or file path
        output_ply_path: Path to write .ply file
        color_var_index: Column index to use for coloring (default: branch order)
    """
    try:
        # Handle both in-memory array and file path inputs
        if isinstance(cyl_data, str):
            # If string path is passed, load from file
            cyl_data = np.loadtxt(cyl_data)
        
        if cyl_data.ndim == 1:
            cyl_data = cyl_data.reshape(1, -1)
        
        n_cylinders = len(cyl_data)
        all_vertices = []
        all_faces = []
        vertex_offset = 0
        
        # Process each cylinder
        for cyl in cyl_data:
            radius = float(cyl[0])
            length = float(cyl[1])
            start_point = [float(cyl[2]), float(cyl[3]), float(cyl[4])]
            axis = [float(cyl[5]), float(cyl[6]), float(cyl[7])]
            color_value = float(cyl[color_var_index]) if color_var_index < len(cyl) else 0
            
            # Generate vertices with color
            vertices = create_cylinder_vertices(radius, length, start_point, axis)
            vertices = [v + [color_value] for v in vertices]
            all_vertices.extend(vertices)
            
            # Add faces with offset
            for face in CYLINDER_FACES:
                new_face = [face[0]] + [face[i] + vertex_offset for i in range(1, 4)]
                all_faces.append(new_face)
            
            vertex_offset += 50
        
        # Write PLY file
        n_vertices = len(all_vertices)
        n_faces = len(all_faces)
        header = create_ply_header(n_vertices, n_faces)
        
        with open(output_ply_path, 'w') as f:
            for line in header:
                f.write(line + '\n')
            for vertex in all_vertices:
                f.write(f"{vertex[0]} {vertex[1]} {vertex[2]} {vertex[3]}\n")
            for face in all_faces:
                f.write(f"{face[0]} {face[1]} {face[2]} {face[3]}\n")
        
        return True
        
    except Exception as e:
        print(f"Error converting to PLY: {e}")
        return False


def convert_all_mat_to_ply(input_dir, output_dir=None, color_var_index=COLOR_VARIABLE_INDEX):
    """
    Find all .mat files and convert directly to .ply format (in-memory, no .cyl save).
    Recursively searches all subdirectories.
    
    Args:
        input_dir: Root directory to search
        output_dir: Output directory (if None, uses same folder as input file)
        color_var_index: Column index to use for coloring
    """
    # Find all .mat files recursively
    mat_files = sorted(glob.glob(os.path.join(input_dir, "**", "*.mat"), recursive=True))
    successful = 0
    total = 0
    
    for mat_file in mat_files:
        if "ModelData" in mat_file:
            continue
        
        total += 1
        file_name = os.path.basename(mat_file).split('.mat')[0]
        
        # Determine output folder: either same as input file or specified output_dir
        if output_dir is None:
            # Output to same folder as the .mat file
            mat_folder = os.path.dirname(mat_file)
            output_file = os.path.join(mat_folder, f"{file_name}.ply")
        else:
            # Use specified output directory
            output_file = os.path.join(output_dir, f"{file_name}.ply")
            # Create output directory if it doesn't exist
            os.makedirs(output_dir, exist_ok=True)
        
        print(f"Converting: {file_name} (mat → ply in-memory) (from {os.path.dirname(mat_file)})")
        
        # Convert MAT to cylinder data in-memory
        cyl_data = mat_to_cyl_data(mat_file)
        if cyl_data is None:
            print(f"  ✗ Failed to load cylinder data")
            continue
        
        # Convert cylinder data directly to PLY
        if cyl_to_ply(cyl_data, output_file, color_var_index):
            successful += 1
            print(f"  ✓ {output_file}")
        else:
            print(f"  ✗ Failed to write PLY")
    
    print(f"\nConverted {successful}/{total} .mat files directly to .ply format (no .cyl files saved)")
    return successful


def convert_all_cyl_files(input_dir, output_dir=None, color_var_index=COLOR_VARIABLE_INDEX):
    """
    Find and convert all .cyl files to .ply format.
    Recursively searches all subdirectories.
    
    Args:
        input_dir: Root directory to search
        output_dir: Output directory (if None, uses same folder as input file)
        color_var_index: Column index to use for coloring
    """
    # Find all .cyl files recursively
    cyl_files = sorted(glob.glob(os.path.join(input_dir, "**", "cyl_*.txt"), recursive=True))
    successful = 0
    total = len(cyl_files)
    
    for cyl_file in cyl_files:
        file_name = os.path.basename(cyl_file).replace("cyl_", "").replace(".txt", "")
        
        # Determine output folder: either same as input file or specified output_dir
        if output_dir is None:
            # Output to same folder as the .cyl file
            cyl_folder = os.path.dirname(cyl_file)
            output_file = os.path.join(cyl_folder, f"{file_name}.ply")
        else:
            # Use specified output directory
            output_file = os.path.join(output_dir, f"{file_name}.ply")
            # Create output directory if it doesn't exist
            os.makedirs(output_dir, exist_ok=True)
        
        print(f"Converting: {file_name} (cyl → ply) (from {os.path.dirname(cyl_file)})")
        if cyl_to_ply(cyl_file, output_file, color_var_index):
            successful += 1
            print(f"  → {output_file}")
    
    print(f"\nConverted {successful}/{total} .cyl files to .ply format")
    return successful


# ============================================================================
# Main Pipeline
# ============================================================================

def run_pipeline(mat_folder, output_folder):
    """
    Run the complete MAT → PLY pipeline (in-memory, no .cyl files saved).
    
    Args:
        mat_folder (str): Path to folder containing .mat files (searched recursively)
        output_folder (str): Path to output folder for .ply files
                             If same as mat_folder, outputs to same folder as each .mat file
    
    Recursively searches mat_folder for all .mat files in subfolders.
    Outputs .ply files to the same folders as the source .mat files
    (unless output_folder is explicitly specified and different).
    """
    print("=" * 70)
    print("QSM Pipeline: .mat → .ply (Recursive, In-Memory)")
    print("=" * 70)
    
    # If output_folder is the same as input, use None to output to same folder as each file
    use_output_folder = None if output_folder == mat_folder else output_folder
    
    print("\n[Stage 1] Converting .mat files directly to .ply (in-memory)...")
    print(f"Searching: {mat_folder} (and all subfolders)")
    print("-" * 70)
    ply_converted = convert_all_mat_to_ply(mat_folder, use_output_folder)
    
    print("\n" + "=" * 70)
    print(f"Pipeline complete: {ply_converted} .mat → .ply (no intermediate .cyl files)")
    print("=" * 70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Convert TreeQSM .mat files to PLY visualizations'
    )
    parser.add_argument(
        'mat_folder',
        type=str,
        help='Path to folder containing .mat files (will be searched recursively)'
    )
    parser.add_argument(
        'output_folder',
        type=str,
        help='Path to output folder for .ply files'
    )
    
    args = parser.parse_args()
    run_pipeline(args.mat_folder, args.output_folder)
