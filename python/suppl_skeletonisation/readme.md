# Reproduce the skeletonisation and tracking results

Download and extract the [LAST-Straw dataset](https://lcas.github.io/LAST-Straw/). The examples below use `LAST-Straw` for the dataset folder. Run commands from the repository root unless a step specifies another directory.

## Prepare the point clouds

```sh
python -m pip install numpy open3d scipy
python python/suppl_skeletonisation/data_loader.py LAST-Straw/variety_A/A2_20220512_a.xyz results/stem-instances
```

This exports one PLY point cloud per class-2 instance, named `<XYZ stem>_stem_<instance ID>.ply`. To compare with ground truth, use `skeletons.csv` to join the scan ID and local stem instance ID to the reference PLY filename. Give each estimated skeleton the same basename as its reference. For example, `A2_20220512_a_stem_3.ply` corresponds to the reference skeleton `A2_20220512_0.ply`.

## Generate skeletons

1. **Xu shortest-path skeletons and manual ground truth.** Use [PlantScan3D](https://plantscan3d.readthedocs.io/en/latest/index.html) to generate the shortest-path skeletons. The hand-adjusted ground-truth PLY files are supplied in `LAST-Straw/gt_skeletons`. For PlantScan3D text exports, set `base_path_in` and `base_path_out` in [`parse_plantscan3d.py`](parse_plantscan3d.py) and run it to write PLY line sets. Rename the estimates to match their reference basenames.
2. **Self-organising map (SOM).** Use the strawberry skeletonisation example (`strawberry_skel`) in the [4d_plant_registration fork](https://github.com/KatherineJames/4d_plant_registration). Set the input to the exported stem clouds and save the resulting skeletons under their reference basenames, for example in `Results/som/`.
3. **L1-medial skeletons.** Set up the [L1-Skeleton fork](https://github.com/KatherineJames/L1-Skeleton) beside [`generate_l1_results.sh`](generate_l1_results.sh). Create `Results/`, set the script’s input path to the stem clouds, and check its virtual environment and `my_config.json` paths. Set `filenames` in [`parse_l1.py`](parse_l1.py) to the `.skel` files to convert. The converter requires `cloud-volume`. Run `bash generate_l1_results.sh` from `python/suppl_skeletonisation/`. It writes intermediate `.skel` files to `Results/l1_medial/raw/` and converted PLY files to `Results/l1_medial/`. Match the PLY basenames to the ground-truth files before assessment.

## Measure and assess

Install `networkx` and `matplotlib` and make [GraphMatching3D](https://github.com/LCAS/GraphMatching3D) importable on `PYTHONPATH`.

- **Petiole length.** Set `sample` and `base_path_in` in [`measure.py`](measure.py), create `Results/` in the working directory, and run it. It measures the longest path between endpoints and writes `Results/<sample>_length.txt`.
- **Skeleton assessment.** Run [`assess.py`](assess.py) with the reference directory, estimate directory, and output file. Each output row gives the filename, precision, recall, F1, matched length fraction, absolute percentage length error, number of endpoints, and number of segments.

```sh
python python/suppl_skeletonisation/assess.py LAST-Straw/gt_skeletons results/xu results/xu_assessment.txt
```

## Associate and track petioles

```sh
python python/suppl_skeletonisation/re_id_stems.py LAST-Straw results/associations
```

[`re_id_stems.py`](re_id_stems.py) uses `scans.csv` and `skeletons.csv` to match mapped stem skeletons to tracked leaves. It writes `stem_associations.json` and `ply_to_local.json` in the output directory. The first five A2 scans have the required stem mappings. An association of `-1` marks an unmatched stem.

To reproduce the A2 stem-length plots with [`track.py`](track.py):

1. Install `pandas` and measure the Xu estimates for the first five A2 scans with `sample = "xu"` in `measure.py`. Use reference PLY basenames for the measurements and per-stem point clouds.
2. Run the plotting command from the directory containing `Results/xu_length.txt`. It uses `skeletons.csv` to connect PLY filenames to dataset scan IDs and stem instances.

```sh
python python/suppl_skeletonisation/track.py LAST-Straw results/stem-clouds
```

The script uses the included `stem_associations.json` by default. To plot newly generated associations, pass `--associations results/associations/stem_associations.json`.

## Visualise results

- [`view_results.py`](view_results.py) plots one reference skeleton alongside an estimate. Set `method`, `filename`, and the input directories, and create `Results/images/` for the output.
- [`view_plant_skel.py`](view_plant_skel.py) overlays skeletons on a plant scan. Select skeletons by their PLY scan prefix and set the point-cloud input to the corresponding XYZ scan from `scans.csv`.
