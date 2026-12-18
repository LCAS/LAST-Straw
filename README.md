# LAST-Straw

[Dataset website and download](https://lcas.github.io/LAST-Straw/)[^1]

The dataset contains 84 scans of six strawberry plants. Of these, 83 have semantic and instance annotations. The final B3 scan, `B3_20220729.xyz`, contains XYZ and RGB values only.

See the website for the [annotation format](https://lcas.github.io/LAST-Straw/#annotations), [temporal leaf tracking coverage](https://lcas.github.io/LAST-Straw/#leaf-tracking), and [stem skeletons](https://lcas.github.io/LAST-Straw/#skeletons).

## Python quick start

From the repository root, point the example at one XYZ file in your extracted dataset.

```sh
python -m pip install numpy
python python/data_io.py LAST-Straw/variety_A/A2_20220512_a.xyz
```

For interactive visualisation, install Open3D with `python -m pip install open3d` and add `--visualize` to the command.
The [supplementary guide](python/suppl_skeletonisation/readme.md) covers skeleton extraction, assessment, and petiole association.

[^1]: Built using the [template](github.com/eliahuhorwitz/Academic-project-page-template) by [eliahuhorwitz](github.com/eliahuhorwitz).

