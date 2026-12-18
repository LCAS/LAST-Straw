import argparse
import csv
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import json
import os
import open3d as o3d
from scipy.spatial.transform import Rotation as R


def read_tracked_lengths(dataset, associations_path, lengths_path):
    associations = json.loads(associations_path.read_text(encoding="utf-8"))
    with (dataset / "skeletons.csv").open(encoding="utf-8-sig", newline="") as file:
        skeletons = {
            Path(row["skeleton_file"]).stem: (row["scan_id"], row["published_stem_instance_id"])
            for row in csv.DictReader(file)
            if row["mapping_status"] == "instance present with class 2"
        }

    rows = []
    with lengths_path.open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 2:
                raise ValueError(f"{lengths_path}:{line_number}: expected a PLY filename and a length")
            filename, length = fields
            name = Path(filename).stem
            if name not in skeletons:
                continue
            scan, stem_id = skeletons[name]
            track_id = str(associations.get(scan, {}).get(str(stem_id), "-1"))
            if track_id == "-1":
                continue
            plant, date = scan.rsplit("_", 1)
            rows.append({
                "name": name, "scan": scan, "plant_name": plant,
                "date": date, "instance": track_id, "length": float(length),
            })
    return rows


def load_df(dataset, associations_path, lengths_path):
    rows = read_tracked_lengths(dataset, associations_path, lengths_path)
    if not rows:
        raise ValueError("No measured stems match the tracked instances in the dataset manifests")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df


def plot_length_over_time(instance_df):
    import datetime

    # plt.gcf().set_size_inches(10, 6)
    fig = plt.figure()
    for name, instance in instance_df:
        if not all(instance["plant_name"].values == "A2"):
            continue

        if len(instance) < 2:
            continue

        instance.sort_values(by=["date"], inplace=True)
        plt.plot(
            instance["date"],
            instance["length"],
            label=name,
            marker="o",
            linewidth=2,
            markersize=8,
        )

    # Adding labels and legend
    plt.title(f"Stem length for plant A2 over time")
    plt.xlabel("Scan date")
    plt.ylabel("Length [mm]")

    all_scan_dates_A2 = ["0512", "0519", "0525", "0531", "0608"]
    datetime_str = [
        "05-12-2022",
        "05-19-2022",
        "05-25-2022",
        "05-31-2022",
        "06-08-2022",
    ]
    datet = [
        datetime.datetime.strptime(date_string, "%m-%d-%Y")
        for date_string in datetime_str
    ]

    labels = ["12.05", "19.05", "25.05", "31.05", "08.06"]

    plt.xticks(datet, labels=labels, rotation=45, ha="right")

    # plt.tight_layout()
    plt.legend(title="Instance", loc="lower right", ncol=1)
    plt.savefig(f"Results/images/Time-series/tracked_stem.png", dpi=300)
    plt.show()


def calculate_principal_axes(point_cloud):
    covariance_matrix = np.cov(point_cloud, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    idx = np.argsort(eigenvalues)[::-1]
    return eigenvectors[:, idx]


def plot_points(ax, points, i, color="grey", label=None):
    principal_axes1 = calculate_principal_axes(points)

    ax[i].scatter(
        np.dot(points, principal_axes1)[:, 0],
        np.dot(points, principal_axes1)[:, 1],
        np.dot(points, principal_axes1)[:, 2],
        c=color,
        marker=".",
    )

    ax[i].grid(False)
    ax[i].axis("off")
    ax[i].set_title(label, fontsize=10)


# Helper function to set the same scale for all axes
def set_axes_aspect_equal(ax):
    """Set equal aspect ratio for all axes."""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = x_limits[1] - x_limits[0]
    x_middle = np.mean(x_limits)
    y_range = y_limits[1] - y_limits[0]
    y_middle = np.mean(y_limits)
    z_range = z_limits[1] - z_limits[0]
    z_middle = np.mean(z_limits)

    plot_radius = 0.5 * max([x_range, y_range, z_range])
    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])


def plot_instance_over_time(instance_df, data_dir):

    for name, instance in instance_df:
        instance.sort_values(by=["date"], inplace=True)

        # look up what the filename is of the saved stem
        ply_names = instance["name"].values
        dates = instance["date"]

        dates = dates.dt.strftime("%Y-%m-%d")
        dates = dates.values
        inst = instance["instance"].values[0]
        lengths = instance["length"].values

        if len(ply_names) == 1:
            continue

        fig, axs = plt.subplots(1, len(ply_names), subplot_kw=dict(projection="3d"))

        # load that file
        for i, ply_name in enumerate(ply_names):
            print(ply_name)
            stem_pcd = o3d.io.read_point_cloud(f"{data_dir}/{ply_name}.ply")
            points = np.asarray(stem_pcd.points)

            # Translate the point cloud to the origin
            centroid = np.mean(points, axis=0)

            points = points - centroid

            # o3d.visualization.draw_geometries([stem_pcd])
            name = "{}\nLength: {:.2f}".format(dates[i], lengths[i])

            plot_points(axs, points, i, label=name)

        def zoom(ax, factor):
            x_limits = ax.get_xlim3d()
            y_limits = ax.get_ylim3d()
            z_limits = ax.get_zlim3d()
            x_center = np.mean(x_limits)
            y_center = np.mean(y_limits)
            z_center = np.mean(z_limits)
            x_range = x_limits[1] - x_limits[0]
            y_range = y_limits[1] - y_limits[0]
            z_range = z_limits[1] - z_limits[0]
            ax.set_xlim3d([x_center - x_range * factor, x_center + x_range * factor])
            ax.set_ylim3d([y_center - y_range * factor, y_center + y_range * factor])
            ax.set_zlim3d([z_center - z_range * factor, z_center + z_range * factor])

        for ax in axs:
            zoom(ax, 0.2)
            set_axes_aspect_equal(ax)
            # Set azimuth angle to 0 for each subplot
            ax.view_init(azim=0)

        plt.tight_layout()

        # Save the figure
        plt.savefig(f"Results/images/Time-series/{inst}.png", dpi=300)
        # plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot the A2 stem-length tracks")
    parser.add_argument("dataset", type=Path, help="LAST-Straw dataset directory")
    parser.add_argument("stem_clouds", type=Path, help="PLY point clouds named after their skeletons")
    parser.add_argument("--associations", type=Path, default=Path(__file__).with_name("stem_associations.json"))
    parser.add_argument("--lengths", type=Path, default=Path("Results/xu_length.txt"))
    args = parser.parse_args()

    df = load_df(args.dataset, args.associations, args.lengths)
    instance_df = df[df["plant_name"] == "A2"].groupby("instance")
    Path("Results/images/Time-series").mkdir(parents=True, exist_ok=True)
    plot_length_over_time(instance_df)
    plot_instance_over_time(instance_df, args.stem_clouds)


if __name__ == "__main__":
    main()
