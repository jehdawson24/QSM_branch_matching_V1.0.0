#!/usr/bin/env python3
"""
Generate PLY files with BranchStatus as a scalar field for CloudCompare visualization.

Uses the exact cylinder mesh generation logic from the notebook:
- Creates 3D cylinder meshes with 48 vertices per cylinder
- Applies rotation matrices to orient cylinders along their axes
- Includes BranchStatus as a scalar field for color mapping

Usage:
    python3 generate_ply_with_branch_status.py <marked_mat_file> [--output <output_ply>]
"""

import os
import sys
import math
import argparse
from pathlib import Path
import numpy as np
import scipy.io as sio

# Make shared utilities importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# Face topology for cylinder meshes (48 vertices per cylinder)
FACES = [
    [3, 0, 3, 2],
    [3, 0, 4, 3],
    [3, 0, 5, 4],
    [3, 0, 6, 5],
    [3, 0, 7, 6],
    [3, 0, 8, 7],
    [3, 0, 9, 8],
    [3, 0, 10, 9],
    [3, 0, 11, 10], 
    [3, 0, 12, 11],
    [3, 0, 13, 12],
    [3, 0, 14, 13],
    [3, 0, 15, 14],
    [3, 0, 16, 15],
    [3, 0, 17, 16],
    [3, 0, 18, 17],
    [3, 0, 19, 18],
    [3, 0, 20, 19],
    [3, 0, 21, 20],
    [3, 0, 22, 21],
    [3, 0, 23, 22],
    [3, 0, 24, 23],
    [3, 0, 25, 24],
    [3, 0, 2, 25],
    [3, 1, 26, 27],
    [3, 1, 27, 28],
    [3, 1, 28, 29],
    [3, 1, 29, 30],
    [3, 1, 30, 31],
    [3, 1, 31, 32],
    [3, 1, 32, 33],
    [3, 1, 33, 34],
    [3, 1, 34, 35],
    [3, 1, 35, 36],
    [3, 1, 36, 37],
    [3, 1, 37, 38],
    [3, 1, 38, 39],
    [3, 1, 39, 40],
    [3, 1, 40, 41],
    [3, 1, 41, 42],
    [3, 1, 42, 43],
    [3, 1, 43, 44],
    [3, 1, 44, 45],
    [3, 1, 45, 46],
    [3, 1, 46, 47],
    [3, 1, 47, 48],
    [3, 1, 48, 49],
    [3, 1, 49, 26],
    [3, 2, 3, 26],
    [3, 26, 3, 27],
    [3, 3, 4, 27],
    [3, 27, 4, 28],
    [3, 4, 5, 28],
    [3, 28, 5, 29],
    [3, 5, 6, 29],
    [3, 29, 6, 30],
    [3, 6, 7, 30],
    [3, 30, 7, 31],
    [3, 7, 8, 31],
    [3, 31, 8, 32],
    [3, 8, 9, 32],
    [3, 32, 9, 33],
    [3, 9, 10, 33],
    [3, 33, 10, 34],
    [3, 10, 11, 34],
    [3, 34, 11, 35],
    [3, 11, 12, 35],
    [3, 35, 12, 36],
    [3, 12, 13, 36],
    [3, 36, 13, 37],
    [3, 13, 14, 37],
    [3, 37, 14, 38],
    [3, 14, 15, 38],
    [3, 38, 15, 39],
    [3, 15, 16, 39],
    [3, 39, 16, 40],
    [3, 16, 17, 40],
    [3, 40, 17, 41],
    [3, 17, 18, 41],
    [3, 41, 18, 42],
    [3, 18, 19, 42],
    [3, 42, 19, 43],
    [3, 19, 20, 43],
    [3, 43, 20, 44],
    [3, 20, 21, 44],
    [3, 44, 21, 45],
    [3, 21, 22, 45],
    [3, 45, 22, 46],
    [3, 22, 23, 46],
    [3, 46, 23, 47],
    [3, 23, 24, 47],
    [3, 47, 24, 48],
    [3, 24, 25, 48],
    [3, 48, 25, 49],
    [3, 25, 2, 49],
    [3, 49, 2, 26]
]


def dot(v1, v2):
    """Returns dot product of two vectors."""
    return sum(p * q for p, q in zip(v1, v2))


def rotation_matrix(A, angle):
    """Returns the rotation matrix for rotating around axis A by angle."""
    c = math.cos(angle)
    s = math.sin(angle)
    R = [
        [A[0]**2 + (1 - A[0]**2) * c, A[0] * A[1] * (1 - c) - A[2] * s, A[0] * A[2] * (1 - c) + A[1] * s],
        [A[0] * A[1] * (1 - c) + A[2] * s, A[1]**2 + (1 - A[1]**2) * c, A[1] * A[2] * (1 - c) - A[0] * s],
        [A[0] * A[2] * (1 - c) - A[1] * s, A[1] * A[2] * (1 - c) + A[0] * s, A[2]**2 + (1 - A[2]**2) * c]
    ]
    return R


def read_cylinder_data(mat_path):
    """
    Read cylinder data from .mat file.
    
    Args:
        mat_path: Path to .mat file (should be the _marked.mat version with BranchStatus)
    
    Returns:
        Array of cylinder data with BranchStatus
    """
    mat = sio.loadmat(mat_path, squeeze_me=False, struct_as_record=False)
    
    # Extract cylinder data
    Sta = np.asarray(mat['Sta'], dtype=float)  # Starting points (n_cyl, 3)
    Rad = np.asarray(mat['Rad'], dtype=float)  # Radii (n_cyl, 1)
    Len = np.asarray(mat['Len'], dtype=float)  # Lengths (n_cyl, 1)
    Axe = np.asarray(mat['Axe'], dtype=float)  # Axes (n_cyl, 3)
    BoC = np.asarray(mat['BoC'], dtype=int)    # Branch of cylinder (n_cyl, 3)
    BranchStatus = np.asarray(mat['BranchStatus'], dtype=int)  # Branch status (n_branches, 1)
    
    # Flatten
    Sta = Sta.reshape(-1, 3)
    Rad = Rad.ravel()
    Len = Len.ravel()
    Axe = Axe.reshape(-1, 3)
    BoC = BoC.reshape(-1, 3)
    BranchStatus = BranchStatus.ravel()
    
    # BoC structure: first column is branch ID (1-indexed)
    branch_ids = BoC[:, 0]  # cylinder -> branch mapping
    
    # Map cylinder to branch status
    cylinder_status = np.zeros(len(branch_ids), dtype=int)
    for i, branch_id in enumerate(branch_ids):
        if branch_id > 0 and branch_id <= len(BranchStatus):
            cylinder_status[i] = BranchStatus[branch_id - 1]  # branch_id is 1-indexed
    
    # Create cylinder data array [radius, length, start_x, start_y, start_z, axis_x, axis_y, axis_z]
    cyl_array = np.column_stack([
        Rad,
        Len,
        Sta,
        Axe
    ])
    
    return cyl_array, cylinder_status


def create_cylinder_mesh(cyl_data):
    """
    Create 3D mesh for a single cylinder.
    
    Args:
        cyl_data: [radius, length, start_x, start_y, start_z, axis_x, axis_y, axis_z]
    
    Returns:
        List of vertices (50 per cylinder: 2 centers + 48 on surface)
    """
    rad = cyl_data[0]
    l = cyl_data[1]
    startp = cyl_data[2:5]
    axis = cyl_data[5:8]
    
    # Create cylinder without rotation (along z-axis)
    p1 = [0.0, 0.0, 0.0]
    p2 = [0.0, 0.0, l]
    
    nvertex = 48
    degs = []
    degstep = 360.0 / (nvertex / 2)
    deg = 0.0
    for i in range(int(nvertex / 2)):
        degs.append(math.radians(deg))
        deg += degstep
    
    ps = [p1, p2]
    
    # Add vertices on bottom and top circles
    for p0 in [p1, p2]:
        for deg in degs:
            x0 = rad * math.cos(deg) + p0[0]
            y0 = rad * math.sin(deg) + p0[1]
            z0 = p0[2]
            ps.append([x0, y0, z0])
    
    # Calculate rotation from z-axis to cylinder axis
    u = [0, 0, 1]
    raxis = [
        u[1] * axis[2] - axis[1] * u[2],
        u[2] * axis[0] - axis[2] * u[0],
        u[0] * axis[1] - axis[0] * u[1]
    ]
    
    eucl = (axis[0]**2 + axis[1]**2 + axis[2]**2) ** 0.5
    euclr = (raxis[0]**2 + raxis[1]**2 + raxis[2]**2) ** 0.5
    
    if euclr > 1e-10:
        for i in range(3):
            raxis[i] /= euclr
        angle = math.acos(dot(u, axis) / eucl)
        M = rotation_matrix(raxis, angle)
    else:
        # No rotation needed (axis already aligned with z)
        M = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    
    # Apply rotation and translation
    for i in range(len(ps)):
        p = ps[i]
        x = p[0] * M[0][0] + p[1] * M[0][1] + p[2] * M[0][2]
        y = p[0] * M[1][0] + p[1] * M[1][1] + p[2] * M[1][2]
        z = p[0] * M[2][0] + p[1] * M[2][1] + p[2] * M[2][2]
        
        # Add start position
        x += startp[0]
        y += startp[1]
        z += startp[2]
        ps[i] = [x, y, z]
    
    return ps


def create_cyls(cyl_array, branch_status_array, outfile):
    """
    Create PLY file from cylinder data with BranchStatus scalar field.
    
    Args:
        cyl_array: Array of cylinder data (n_cyl, 8)
        branch_status_array: Array of branch status per cylinder (n_cyl,)
        outfile: Output PLY file path
    """
    n = len(cyl_array)
    n_vertices = 50 * n
    n_faces = 96 * n
    
    tempvertices = []
    tempfaces = []
    
    add = 0
    for i, cyl in enumerate(cyl_array):
        ps = create_cylinder_mesh(cyl)
        
        # Add branch status to each vertex
        branch_stat = int(branch_status_array[i])
        ps = [vertex + [branch_stat] for vertex in ps]
        
        tempvertices.extend(ps)
        
        # Add faces for this cylinder
        for row in FACES:
            tempfaces.append([row[0]] + [row[j] + add for j in [1, 2, 3]])
        
        add += 50
    
    # Write header
    header = [
        "ply",
        "format ascii 1.0",
        "comment Generated with BranchStatus from QSM .mat file",
        "obj_info Author: Cornelis",
        f"element vertex {n_vertices}",
        "property float x",
        "property float y",
        "property float z",
        "property int BranchStatus",
        f"element face {n_faces}",
        "property list uchar int vertex_indices",
        "end_header"
    ]
    
    with open(outfile, 'w') as f:
        for line in header:
            f.write(line + '\n')
        
        # Write vertices
        for p in tempvertices:
            f.write(f"{p[0]} {p[1]} {p[2]} {int(p[3])}\n")
        
        # Write faces
        for face in tempfaces:
            f.write(f"{face[0]} {face[1]} {face[2]} {face[3]}\n")
    
    print(f"PLY file written: {outfile}")
    print(f"  Vertices: {n_vertices}, Faces: {n_faces}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate PLY file with BranchStatus scalar field from marked .mat file"
    )
    parser.add_argument("mat_file", help="Path to marked .mat file (with BranchStatus)")
    parser.add_argument("--output", "-o", help="Output PLY file path (default: same name with _branch_status.ply)")
    
    args = parser.parse_args()
    
    mat_path = Path(args.mat_file)
    if not mat_path.exists():
        print(f"Error: File not found: {mat_path}")
        sys.exit(1)
    
    # Determine output path
    if args.output:
        ply_path = Path(args.output)
    else:
        ply_path = mat_path.parent / f"{mat_path.stem}_branch_status.ply"
    
    print(f"Reading data from: {mat_path}")
    cyl_array, branch_status = read_cylinder_data(str(mat_path))
    
    print(f"Creating PLY with {len(cyl_array)} cylinders...")
    create_cyls(cyl_array, branch_status, str(ply_path))
    
    print(f"\nVisualization ready for CloudCompare:")
    print(f"  Open: {ply_path}")
    print(f"  Display > Scalar fields > BranchStatus")
    print(f"  Values: 0=matched, 1=lost (T1 only), 2=gained (T2 only)")


if __name__ == '__main__':
    main()
