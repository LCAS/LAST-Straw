"""Load, save, and display a LAST-Straw XYZ scan."""

import argparse
from pathlib import Path

import numpy as np


def load_as_array(path):
    """Return the point array and whether it has class and instance columns."""
    data = np.loadtxt(path, comments="//", ndmin=2)
    if data.size == 0 or data.shape[1] not in (6, 8):
        raise ValueError(f"{path}: expected a non-empty XYZ file with 6 or 8 columns")
    return data, data.shape[1] == 8


def load_as_o3d_cloud(path):
    """Return an Open3D cloud, a label-column flag, and the labels or None."""
    import open3d as o3d

    data, labels_available = load_as_array(path)
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(data[:, :3])
    cloud.colors = o3d.utility.Vector3dVector(data[:, 3:6] / 255)
    labels = data[:, 6:].astype(int) if labels_available else None
    return cloud, labels_available, labels


def save_data_as_xyz(data, path):
    """Save XYZ, RGB in the range 0–255, and any class and instance columns."""
    points = np.asarray(data)
    if points.ndim != 2 or not len(points) or points.shape[1] not in (6, 8):
        raise ValueError("expected a non-empty array with 6 or 8 columns")
    columns = ["X", "Y", "Z", "R", "G", "B"]
    if points.shape[1] == 8:
        columns.extend(("class", "instance"))
    np.savetxt(
        path,
        points,
        fmt=["%.6f"] * 3 + ["%d"] * (points.shape[1] - 3),
        header=" ".join(columns),
        comments="//",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path, help="Path to one .xyz scan")
    parser.add_argument("--visualize", action="store_true", help="Display the scan with Open3D")
    args = parser.parse_args()

    try:
        if args.visualize:
            import open3d as o3d

            cloud, labels_available, labels = load_as_o3d_cloud(args.scan)
            point_count = len(cloud.points)
            unannotated = np.count_nonzero(labels[:, 0] == -1) if labels_available else None
        else:
            data, labels_available = load_as_array(args.scan)
            point_count = len(data)
            unannotated = np.count_nonzero(data[:, 6] == -1) if labels_available else None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    except ModuleNotFoundError as exc:
        if exc.name != "open3d":
            raise
        parser.error("install Open3D to use --visualize")

    print(f"{args.scan.name}: {point_count:,} points")
    if labels_available:
        print(f"Class and instance columns present, with {unannotated:,} unannotated points")
    else:
        print("XYZ and RGB columns only")
    if args.visualize:
        o3d.visualization.draw_geometries([cloud])
