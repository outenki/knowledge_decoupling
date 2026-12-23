"""Plot PCA and UMAP 2D/3D coordinates from a CSV."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import Normalize


RATIO_COLUMN = "answer_replace_ratio_rounded"
PLOT_COLUMNS = {
    "pca_2d": ["pca_2d_x", "pca_2d_y"],
    "pca_3d": ["pca_3d_x", "pca_3d_y", "pca_3d_z"],
    "umap_2d": ["umap_2d_x", "umap_2d_y"],
    "umap_3d": ["umap_3d_x", "umap_3d_y", "umap_3d_z"],
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", "--input", dest="csv_path", required=True, help="Input CSV file.")
    parser.add_argument(
        "--output-dir", default=None,
        help="Directory for PNG plots (default: <csv_stem>_scatter_plots beside the CSV).",
    )
    parser.add_argument("--point-size", type=float, default=12.0)
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


def plot_2d(frame, columns, ratio, output_path, point_size, dpi):
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    scatter = ax.scatter(
        frame[columns[0]],
        frame[columns[1]],
        c=ratio,
        cmap="viridis",
        norm=Normalize(vmin=0, vmax=1),
        s=point_size,
        alpha=0.8,
        linewidths=0,
    )
    ax.set_xlabel(columns[0])
    ax.set_ylabel(columns[1])
    ax.set_title(output_path.stem.replace("_", " ").upper())
    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label(RATIO_COLUMN)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def plot_3d(frame, columns, ratio, output_path, point_size, dpi):
    fig = plt.figure(figsize=(9, 7), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    scatter = ax.scatter(
        frame[columns[0]],
        frame[columns[1]],
        frame[columns[2]],
        c=ratio,
        cmap="viridis",
        norm=Normalize(vmin=0, vmax=1),
        s=point_size,
        alpha=0.8,
        depthshade=False,
        linewidths=0,
    )
    ax.set_xlabel(columns[0])
    ax.set_ylabel(columns[1])
    ax.set_zlabel(columns[2])
    ax.set_title(output_path.stem.replace("_", " ").upper())
    colorbar = fig.colorbar(scatter, ax=ax, pad=0.12, shrink=0.75)
    colorbar.set_label(RATIO_COLUMN)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)


def main():
    args = parse_args()
    if args.point_size <= 0:
        raise ValueError("--point-size must be positive.")
    if args.dpi <= 0:
        raise ValueError("--dpi must be positive.")

    csv_path = Path(args.csv_path)
    frame = pd.read_csv(csv_path)
    required_columns = [RATIO_COLUMN, *[column for columns in PLOT_COLUMNS.values() for column in columns]]
    missing_columns = [column for column in required_columns if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_columns)}")

    frame = frame[required_columns].apply(pd.to_numeric, errors="coerce")
    valid_rows = frame.notna().all(axis=1)
    frame = frame.loc[valid_rows]
    if frame.empty:
        raise ValueError("CSV contains no rows with valid numeric coordinates and replacement ratios.")
    ratio = frame[RATIO_COLUMN]
    if ((ratio < 0) | (ratio > 1)).any():
        raise ValueError(f"Values in {RATIO_COLUMN} must be between 0 and 1.")

    output_dir = Path(args.output_dir) if args.output_dir else csv_path.with_name(
        f"{csv_path.stem}_scatter_plots"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, columns in PLOT_COLUMNS.items():
        output_path = output_dir / f"{name}.png"
        if len(columns) == 2:
            plot_2d(frame, columns, ratio, output_path, args.point_size, args.dpi)
        else:
            plot_3d(frame, columns, ratio, output_path, args.point_size, args.dpi)
        print(f"Saved {output_path}")

    dropped_rows = int(valid_rows.size - valid_rows.sum())
    if dropped_rows:
        print(f"Skipped {dropped_rows} rows with missing or non-numeric plot values.")
    print(f"Plotted {len(frame)} rows.")


if __name__ == "__main__":
    main()
