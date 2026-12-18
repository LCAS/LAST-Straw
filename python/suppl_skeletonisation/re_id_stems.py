"""Associate mapped stem skeletons with existing temporal leaf IDs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

if __package__:
    from .data_loader import load_annotated_xyz
else:
    from data_loader import load_annotated_xyz


TRACKED_SCANS = {
    "A2_20220512", "A2_20220519", "A2_20220525", "A2_20220531", "A2_20220608",
    "B1_20220513", "B1_20220520",
}
HERE = Path(__file__).resolve().parent


def consolidated_inputs(dataset):
    with (dataset / "scans.csv").open(encoding="utf-8-sig", newline="") as file:
        scans = {
            row["scan_id"]: dataset / row["xyz_file"]
            for row in csv.DictReader(file)
            if row["scan_id"] in TRACKED_SCANS
        }
    groups = {}
    with (dataset / "skeletons.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            scan = row["scan_id"]
            if scan not in scans or row["mapping_status"] != "instance present with class 2":
                continue
            groups.setdefault(scan, []).append(
                (dataset / row["skeleton_file"], int(row["published_stem_instance_id"]))
            )
    for scan, skeletons in sorted(groups.items()):
        yield scan, scans[scan], skeletons, None


def legacy_inputs(dataset, skeleton_dir):
    leaf_ids = json.loads((HERE / "leaf_associations.json").read_text(encoding="utf-8"))
    ply_to_local = json.loads((HERE / "ply_to_local.json").read_text(encoding="utf-8"))
    for scan, mapping in sorted(leaf_ids.items()):
        xyz = dataset / f"{scan}.xyz"
        if not xyz.is_file():
            continue
        skeletons = [
            (skeleton_dir / f"{name}.ply", int(local_id))
            for name, local_id in sorted(ply_to_local.items())
            if name.rsplit("_", 1)[0] == scan
        ]
        if skeletons:
            yield scan, xyz, skeletons, mapping


def distal_endpoint(path, crown_center):
    import open3d as o3d

    if not path.is_file():
        raise FileNotFoundError(path)
    line_set = o3d.io.read_line_set(str(path))
    vertices = np.asarray(line_set.points)
    edges = np.asarray(line_set.lines)
    if len(vertices) < 2 or not len(edges):
        raise ValueError(f"{path}: empty or invalid stem skeleton")
    degrees = np.bincount(edges.ravel(), minlength=len(vertices))
    ends = vertices[np.flatnonzero(degrees == 1)]
    if not len(ends):
        raise ValueError(f"{path}: stem skeleton has no endpoints")
    return ends[np.argmax(np.linalg.norm(ends - crown_center, axis=1))]


def associate(xyz, skeletons, legacy_leaf_ids=None):
    data = load_annotated_xyz(xyz)
    crown = data[data[:, 6] == 5, :3]
    leaves = data[data[:, 6] == 1]
    stems = data[data[:, 6] == 2]
    if not len(crown) or not len(leaves):
        raise ValueError(f"{xyz}: crown and leaf points are required")

    leaf_ids = np.unique(leaves[:, 7].astype(int))
    centers = np.array([leaves[leaves[:, 7] == leaf_id, :3].mean(axis=0) for leaf_id in leaf_ids])
    if legacy_leaf_ids is not None:
        missing = set(map(str, leaf_ids)) - legacy_leaf_ids.keys()
        if missing:
            raise ValueError(f"{xyz}: local leaf IDs missing from the legacy map: {sorted(missing)}")
        tracked_leaf_ids = [legacy_leaf_ids[str(leaf_id)] for leaf_id in leaf_ids]
    else:
        tracked_leaf_ids = leaf_ids

    local_stems = [local_id for _, local_id in skeletons]
    if len(set(local_stems)) != len(local_stems) or not set(local_stems) <= set(stems[:, 7].astype(int)):
        raise ValueError(f"{xyz}: skeleton mapping does not uniquely identify class-2 instances")
    crown_center = crown.mean(axis=0)
    endpoints = np.array([distal_endpoint(file, crown_center) for file, _ in skeletons])
    distances = np.linalg.norm(endpoints[:, None, :] - centers[None, :, :], axis=2)
    stem_indices, leaf_indices = linear_sum_assignment(distances)
    associations = {str(local_id): "-1" for local_id in local_stems}
    for stem_index, leaf_index in zip(stem_indices, leaf_indices):
        associations[str(local_stems[stem_index])] = str(tracked_leaf_ids[leaf_index])
    return associations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Release root, or directory of legacy XYZ files")
    parser.add_argument("output_dir", type=Path, help="Directory for generated JSON files")
    parser.add_argument(
        "--legacy-skeleton-dir", type=Path,
        help="Use the bundled legacy annotation and skeleton maps with this PLY directory",
    )
    args = parser.parse_args()
    outputs = [args.output_dir / name for name in ("stem_associations.json", "ply_to_local.json")]
    if any(file.exists() for file in outputs):
        parser.error("choose an output directory without existing association files")
    if args.legacy_skeleton_dir:
        inputs = legacy_inputs(args.dataset, args.legacy_skeleton_dir)
    else:
        inputs = consolidated_inputs(args.dataset)

    associations = {}
    ply_to_local = {}
    try:
        for scan, xyz, skeletons, leaf_map in inputs:
            associations[scan] = associate(xyz, skeletons, leaf_map)
            ply_to_local.update({file.stem: str(local_id) for file, local_id in skeletons})
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if not associations:
        parser.error("found no tracked scans with mapped skeletons")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for file, data in zip(outputs, (associations, ply_to_local)):
        with file.open("x", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
    print(f"Matched skeletons to leaves in {len(associations)} scans")


if __name__ == "__main__":
    main()
