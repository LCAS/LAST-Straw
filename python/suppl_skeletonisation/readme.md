# Skeletonisation and tracking examples

These scripts support the experiments in the [LAST-Straw paper](https://arxiv.org/abs/2403.00566). The consolidated archive includes the point clouds, ground-truth skeletons, and manifests. The external skeletonisation tools and their intermediate results are separate inputs.

## Start with the consolidated archive

Run the commands from the repository root with Python 3.10 or newer and an activated virtual environment. Use the path to your extracted archive in place of `LAST-Straw`.

```sh
python -m pip install numpy open3d scipy
python python/suppl_skeletonisation/data_loader.py LAST-Straw/variety_A/A2_20220512_a.xyz results/stem-instances
python python/suppl_skeletonisation/re_id_stems.py LAST-Straw results/associations
```

- `data_loader.py` exports one PLY point cloud per class-2 instance. Class 2 includes stems, petioles, peduncles, pedicels, and stolons. Use `--mode stem-and-crown` for one cloud containing classes 2 and 5, or `--mode plant` for all plant classes.
- `re_id_stems.py` reads `scans.csv` and `skeletons.csv`. It associates distal skeleton endpoints with leaf centroids by minimum-cost one-to-one matching within each scan. For a branched skeleton it uses the endpoint furthest from the crown. Tracked leaf IDs come from class 1 in the XYZ files.
- Matching uses scans with both tracked leaves and a stem-instance mapping. In the consolidated archive this covers the first five A2 scans. The two tracked B1 scans have no published stem-instance mapping. Skeletons without a mapped instance ID are omitted.
- The output includes `stem_associations.json`, keyed by scan and local stem ID, and `ply_to_local.json`, keyed by PLY stem. The value `"-1"` marks an unmatched stem. Choose an output directory without existing association files.

## Reproduce the original figures

The original scripts and JSON files use names such as `katrina2_20220512.xyz` and `zara1_20220513.xyz`. The corresponding consolidated files are `variety_A/A2_20220512_a.xyz` and `variety_B/B1_20220513_a.xyz`. The bundled `leaf_associations.json` maps legacy local IDs to tracked leaf IDs. It applies to the legacy point labels.

To associate stems using legacy point clouds and the included legacy mappings, run:

```sh
python python/suppl_skeletonisation/re_id_stems.py legacy-scans results/legacy-associations --legacy-skeleton-dir legacy-skeletons
```

The other reproduction scripts take intermediate results and may require path edits. They use the legacy file layout unless documented otherwise.

| Step | Inputs and dependencies |
| --- | --- |
| Xu et al. and manual ground truth | Export skeleton nodes from [PlantScan3D](https://plantscan3d.readthedocs.io/en/latest/index.html). Set the input and output directories in `parse_plantscan3d.py` to convert its tab-separated exports to PLY. |
| SOM skeletonisation | Use the strawberry skeletonisation example in the [4d_plant_registration fork](https://github.com/KatherineJames/4d_plant_registration) to generate PLY estimates. |
| L1 skeletonisation | Use the [L1-Skeleton fork](https://github.com/KatherineJames/L1-Skeleton). Set the input path and environment in `generate_l1_results.sh` before running it in Bash. The `parse_l1.py` converter requires `cloud-volume`. |
| Length measurement | `measure.py` takes a directory of PLY line sets. Set `sample` and `base_path_in` in the script and create `Results/`. The output is `Results/<sample>_length.txt`. |
| Skeleton assessment | `assess.py` takes ground-truth and estimated PLY directories whose files share the same names. Missing estimates receive a single metrics row. |
| Stem-length figures | `track.py` reproduces the A2 plot with legacy association JSON, `Results/xu_length.txt`, and per-stem PLY point clouds. Run from the directory holding these inputs, set `data_dir`, and create `Results/images/Time-series/` before running. |

Install `networkx` and `matplotlib` for measurement and assessment, and make [GraphMatching3D](https://github.com/LCAS/GraphMatching3D) importable on `PYTHONPATH`. The tracking plots also use `pandas`. The `view_results.py` and `view_plant_skel.py` scripts are standalone visualisation examples with paths set near the top of each file.

```sh
python python/suppl_skeletonisation/assess.py ground-truth-ply estimated-ply results/assessment.txt
```

Each output row gives the filename, precision, recall, F1, matched length fraction, absolute percentage length error, number of endpoints, and number of segments.
