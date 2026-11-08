"""Native GPU scatter plots for the country ETF VWAP deviations.

Run from a terminal:
    .venv/bin/python plot_fastplotlib.py
    .venv/bin/python plot_fastplotlib.py --symbols EWA EWC EWH

Use existing notebook data (start an interactive GUI loop with %gui asyncio):
    from plot_fastplotlib import plot_frame
    fig = plot_frame(vwaps_dev)

Dependencies: fastplotlib>=0.7, glfw, numpy, pandas, pyarrow.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
COLORS = (
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5",
    "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5",
)


def load_deviations(data_dir: Path, symbols: list[str]) -> pd.DataFrame:
    """Match another_analysis.ipynb's timestamp alignment and group mean."""
    if not symbols or len(symbols) != len(set(symbols)):
        raise ValueError("Provide at least one symbol, without duplicates.")
    series = {}
    for symbol in symbols:
        frame = pd.read_parquet(
            data_dir / f"{symbol}_data.parquet", columns=["timestamp", "vwap"]
        )
        series[symbol] = frame.set_index("timestamp")["vwap"]
    vwaps = pd.DataFrame(series).dropna()
    if vwaps.empty:
        raise ValueError("No complete rows remain after aligning ETF timestamps.")
    # Preserve the notebook's float64 arithmetic; cast only the render buffers.
    deviations = vwaps.sub(vwaps.mean(axis=1), axis=0)
    # The existing Plotly plot uses row number, rather than timestamp, for x.
    return deviations.reset_index(drop=True)


def point_buffers(frame: pd.DataFrame):
    """Yield one contiguous float32 xyz buffer per series, without sampling.

    Row numbers avoid loss of precision from casting epoch timestamps to float32.
    Original frame values remain available for analysis outside the renderer.
    """
    if frame.empty or frame.shape[1] == 0:
        raise ValueError("The plotting frame must contain rows and numeric columns.")
    x = np.arange(len(frame), dtype=np.float32)
    for column in frame:
        y = frame[column].to_numpy(dtype=np.float32)
        finite = np.isfinite(y)
        positions = np.zeros((int(finite.sum()), 3), dtype=np.float32)
        positions[:, 0] = x[finite]
        positions[:, 1] = y[finite]
        yield str(column), positions


def plot_frame(frame: pd.DataFrame, *, point_size: float = 1.0, canvas=None):
    """Show numeric columns against row number; return the interactive Figure.

    Pass canvas='glfw' for a native window. With canvas=None Fastplotlib chooses
    the backend, allowing use in an appropriately configured notebook as well.
    """
    if not np.isfinite(point_size) or point_size <= 0:
        raise ValueError("point_size must be positive and finite.")
    import fastplotlib as fpl

    started = perf_counter()
    fig = fpl.Figure(size=(1400, 850), cameras="2d", canvas=canvas)
    total = 0
    for i, (name, positions) in enumerate(point_buffers(frame)):
        if not len(positions):
            continue
        color = COLORS[i % len(COLORS)]
        fig[0, 0].add_scatter(
            positions,
            name=name,
            mode="simple",
            colors=color,
            sizes=point_size,
            alpha=1.0,
        )
        total += len(positions)
        print(f"  {name}: {len(positions):,} points, {color}", flush=True)
    if total == 0:
        fig.canvas.close()
        raise ValueError("There are no finite points to plot.")
    fig.show(maintain_aspect=False)
    print(
        f"Prepared {total:,} points in {perf_counter() - started:.2f}s "
        "(excludes first GPU draw).\n"
        "Drag to pan; scroll to zoom. X is row number; Y is VWAP deviation.",
        flush=True,
    )
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--symbols", nargs="+", help="Default: classes/country_etf.txt")
    parser.add_argument("--point-size", type=float, default=1.0)
    parser.add_argument(
        "--check-data", action="store_true",
        help="Load and validate all render buffers without opening a window.",
    )
    args = parser.parse_args()
    symbols = args.symbols
    if symbols is None:
        symbols = (ROOT / "classes/country_etf.txt").read_text().split()
    started = perf_counter()
    frame = load_deviations(args.data_dir, symbols)
    print(
        f"Loaded {len(frame):,} aligned rows across {len(symbols)} ETFs "
        f"in {perf_counter() - started:.2f}s.", flush=True,
    )
    if args.check_data:
        total = 0
        nbytes = 0
        for name, positions in point_buffers(frame):
            total += len(positions)
            nbytes += positions.nbytes
            print(f"  {name}: {len(positions):,} finite points", flush=True)
        print(f"Total: {total:,} points; xyz buffers: {nbytes / 1e6:.1f} MB")
        return
    # Import here so --help and --check-data do not initialize GUI/GPU libraries.
    import fastplotlib as fpl

    fig = plot_frame(frame, point_size=args.point_size, canvas="glfw")
    # Keep the Figure alive throughout the native event loop.
    fpl.loop.run()
    del fig


if __name__ == "__main__":
    main()
