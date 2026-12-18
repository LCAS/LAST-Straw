"""Filter a LAST-Straw XYZ scan and export point clouds as PLY."""

import argparse
from pathlib import Path

import numpy as np


CLASS_IDS = {
    "leaf": 1,
    "stem": 2,
    "petiole": 2,
    "berry": 3,
    "flower": 4,
    "crown": 5,
    "background": 6,
    "other": 7,
    "scanning table": 8,
    "emergent leaf": 9,
}


def load_annotated_xyz(path):
    """Return the eight columns of an annotated XYZ scan."""
    data = np.loadtxt(path, comments="//", ndmin=2)
    if data.size == 0 or data.shape[1] != 8:
        raise ValueError(f"{path}: expected a non-empty, eight-column annotated scan")
    return data


def point_cloud(data):
    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(data[:, :3])
    cloud.colors = o3d.utility.Vector3dVector(data[:, 3:6] / 255)
    return cloud


def filter_xyz(path, filename, selected_cats, filter_instances=False, return_ids=False):
    """Filter named classes and optionally return a cloud for each instance.

    For one selected class the returned IDs are instance IDs. For several
    selected classes they are (class, instance) pairs.
    """
    class_ids = sorted({CLASS_IDS[name] for name in selected_cats})
    filename = Path(filename)
    if filename.suffix.lower() != ".xyz":
        filename = filename.with_suffix(".xyz")
    data = load_annotated_xyz(Path(path) / filename)
    selected = data[np.isin(data[:, 6], class_ids)]
    if not filter_instances:
        return point_cloud(selected)

    labels = selected[:, 6:8].astype(int)
    pairs = np.unique(labels, axis=0)
    clouds = [point_cloud(selected[np.all(labels == pair, axis=1)]) for pair in pairs]
    if return_ids:
        return clouds, pairs[:, 1] if len(class_ids) == 1 else pairs
    return clouds


def write_cloud(o3d, path, cloud):
    if not o3d.io.write_point_cloud(str(path), cloud, write_ascii=True):
        raise OSError(f"Unable to write {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path, help="Path to an annotated .xyz scan")
    parser.add_argument("output_dir", type=Path, help="Directory for exported PLY files")
    parser.add_argument(
        "--mode",
        choices=("stem-instances", "stem-and-crown", "plant"),
        default="stem-instances",
        help="Export separate stem-class instances, stem and crown, or all plant classes",
    )
    args = parser.parse_args()

    import open3d as o3d

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "stem-instances":
        clouds, ids = filter_xyz(args.scan.parent, args.scan.name, ["stem"], True, True)
        for cloud, instance_id in zip(clouds, ids):
            write_cloud(o3d, args.output_dir / f"{args.scan.stem}_stem_{instance_id}.ply", cloud)
        print(f"Exported {len(clouds)} stem instances")
    else:
        cats = ["stem", "crown"]
        if args.mode == "plant":
            cats.extend(("leaf", "berry", "flower", "other", "emergent leaf"))
        cloud = filter_xyz(args.scan.parent, args.scan.name, cats)
        if not len(cloud.points):
            parser.error("the scan contains no points in the requested classes")
        write_cloud(o3d, args.output_dir / f"{args.scan.stem}_{args.mode}.ply", cloud)


if __name__ == "__main__":
    main()
