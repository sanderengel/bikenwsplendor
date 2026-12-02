import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from rasterio import windows
from rasterio.transform import array_bounds
from shapely import Geometry
from shapely.geometry import box
from affine import Affine
from typing import Sequence

from splendor.landuse.types import ALL_TYPES, N_TYPES, SHORT_NAMES
from splendor.landuse.raster import get_bounds_window
from splendor.landuse.shares import get_share_column_name
from splendor.landuse.corridors import get_link_corridor


def _landuse_colormap() -> tuple[list[tuple[float, ...]], ListedColormap, BoundaryNorm]:
    """
    Colors, colormap and norm for land use type ids.
    Index k = type id k (no data is transparent).
    """
    colors = [(1, 1, 1, 0)] + [tuple(c / 255 for c in rgb) for _, _, _, rgb in ALL_TYPES]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-.5, N_TYPES + 1), cmap.N)
    return colors, cmap, norm


def _panel_title(
    unit: str,
    unit_id: int,
    length_km: float,
    n_pixels: int,
    detail: str | None = None,
    symbol: str | None = None,
    show_pixels: bool = True,
) -> str:
    """
    Panel title: "Unit id" with length and pixels on a second line, or "Unit id (length)" on one line
    without pixels, followed by an optional detail line.
    With a symbol (e.g. "e" or "L"), length and pixels are written in notation: \ell(symbol) and |K(symbol)|.
    """
    length = f"{length_km * 1000:.0f} m" if length_km < 1 else f"{length_km:.1f} km"
    if symbol:
        sizes = [rf"$\ell({symbol})$ = {length}", rf"$|\mathcal{{K}}({symbol})|$ = {n_pixels:,}"]
    else:
        sizes = [f"{length}", f"{n_pixels:,} pixels"]
    if not show_pixels:
        sizes = sizes[:1]
        first = f"{unit} {unit_id} ({', '.join(sizes)})"
    else:
        first = f"{unit} {unit_id}\n{', '.join(sizes)}"
    return f"{first}\n{detail}" if detail else first


def _fit_extent(
    extent: tuple[float, float, float, float],
    bounds: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Shift an extent so it lies within the bounds where possible, keeping its size."""
    left, bottom, right, top = extent
    b_left, b_bottom, b_right, b_top = bounds
    dx = max(b_left - left, 0) - max(right - b_right, 0)
    dy = max(b_bottom - bottom, 0) - max(top - b_top, 0)
    return left + dx, bottom + dy, right + dx, top + dy


def get_map_extent(geom: Geometry, margin: float) -> tuple[float, float, float, float]:
    """Square extent around a geometry padded by 'margin' of its larger side."""
    minx, miny, maxx, maxy = geom.bounds
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    half = max(maxx - minx, maxy - miny) * (.5 + margin)
    return cx - half, cy - half, cx + half, cy + half


def plot_landuse_map(
    ax: Axes,
    raster: np.ndarray,
    transform: Affine,
    line: Geometry,
    corridor: Geometry,
    margin: float = .15,
    min_corridor_fraction: float = .02,
) -> None:
    """
    Plot land use around one link or loop on the given ax. The corridor is shown (dimmed outside, dashed outline)
    only if its width is at least 'min_corridor_fraction' of the map's side; otherwise only the line is drawn.
    """
    _, cmap, norm = _landuse_colormap()

    # Square raster window around the corridor, shifted inward at the raster edge
    raster_bounds = array_bounds(*raster.shape, transform) # (west, south, east, north)
    map_extent = _fit_extent(get_map_extent(corridor, margin), raster_bounds)
    map_left, map_bottom, map_right, map_top = map_extent

    window = get_bounds_window(map_extent, transform, raster.shape, clip=True)
    left, bottom, right, top = windows.bounds(window, transform)
    
    ax.imshow(
        raster[window.toslices()], cmap=cmap, norm=norm, 
        extent=(left, right, bottom, top), interpolation="nearest"
    )

    outside = box(*map_extent)

    # Show corridor only if the corridor is wide enough to read
    corridor_width = corridor.area / line.length # About 2r
    if corridor_width / (map_right - map_left) >= min_corridor_fraction:
        gpd.GeoSeries([corridor]).boundary.plot(ax=ax, color="black", linewidth=.6, linestyle="--")
        # Dim everything outside the corridor
        outside = outside.difference(corridor)

    gpd.GeoSeries([outside]).plot(ax=ax, color="white", alpha=.65, linewidth=0)
    gpd.GeoSeries([line]).plot(ax=ax, color="black", linewidth=1.5)

    ax.set_xlim(map_left, map_right)
    ax.set_ylim(map_bottom, map_top)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")


def _present_shares(row: pd.Series) -> pd.Series:
    """Shares above zero by type id, in fixed type order, skipping excluded types."""
    s = pd.Series({
        k: row[get_share_column_name(k)]
        for k in range(1, N_TYPES + 1)
        if get_share_column_name(k) in row.index
    })
    return s[s > 0]


def plot_share_bar(ax: Axes, row: pd.Series) -> None:
    """One horizontal 100% bar of the unit's land use shares, in fixed type order."""
    colors, _, _ = _landuse_colormap()
    left = 0.0
    for k, share in _present_shares(row).items():
        ax.barh(0, share, left=left, color=colors[k], height=1)
        left += share
    ax.set_xlim(0, 1)
    ax.set_ylim(-.5, .5)
    ax.set_axis_off()


def _add_landuse_legend(fig, type_ids, ncol: int, fontsize: float = 9, y: float = .5) -> None:
    """One row of color patches for the given land use types."""
    colors, _, _ = _landuse_colormap()
    handles = [Patch(color=colors[k], label=SHORT_NAMES[k]) for k in type_ids]
    fig.legend(
        handles=handles, loc="center", bbox_to_anchor=(.5, y),
        ncol=ncol, frameon=False, fontsize=fontsize,
    )


def plot_landuse_grid(
    ids: Sequence[int],
    lines: gpd.GeoSeries,     # Indexed by id
    corridors: gpd.GeoSeries, # Indexed by id
    shares: pd.DataFrame,     # Indexed by id
    raster: np.ndarray,
    transform: Affine,
    details: pd.Series | None = None, # Indexed by id
    unit: str = "Link",
    n_cols: int = 4,
    title: str | None = None,
    margin: float = .15,
    bar_height: float = .06, # Fraction of the map's height
    bar_gap: float = .02,    # Fraction of the map's height
    col_width: float = 3.4,  # Inches, map plus the gap to the next column
    col_gap: float = .25,    # Inches between maps
    row_gap: float = .25,    # Inches between a bar and the next row's title
    legend_gap: float = .1,  # Inches between the last bar and the legend
    title_height: float = .3,
    legend_height: float = .3, # Inches per legend row
    max_legend_cols: int = 8,
    min_corridor_fraction: float = .02,
    symbol: str | None = None, # Notation for length and pixels in panel titles, e.g. "e" or "L"
    show_pixels: bool = True,  # Pixel count in panel titles
    fontsize: float = 10 # Panel titles, the legend is one point smaller
) -> Figure:
    """
    Grid of panels, one per unit (link or loop): land use map with corridor, and a 100% bar of its shares
    below it. One legend for all panels lists the land use types present.
    Axes are placed at computed positions, so maps and bars align across panels whatever the titles contain.
    """
    n_rows = -(-len(ids) // n_cols)

    # Land use types present in any panel, known before the layout so the legend gets the rows it needs
    present = sorted(set().union(*(_present_shares(shares.loc[int(i)]).index for i in ids)))
    legend_rows = 1 if len(present) <= max_legend_cols else 2

    # Vertical sizes in inches
    n_first_lines = 2 if show_pixels else 1 # "Unit id" and sizes are split over two lines when pixels are shown
    n_title_lines = n_first_lines + (max((details[int(i)].count("\n") + 1 for i in ids), default=0) if details is not None else 0)
    title_pad = 4 # Points between title and map
    panel_title_h = (n_title_lines * fontsize * 1.2 + title_pad) / 72 # Points to inches
    map_size = col_width - col_gap
    bar_h, gap_h = bar_height * map_size, bar_gap * map_size
    row_h = panel_title_h + map_size + gap_h + bar_h + row_gap
    fig_title_h = title_height if title is not None else 0
    legend_h = legend_height * legend_rows

    fig_w = col_width * n_cols
    fig_h = fig_title_h + n_rows * row_h - row_gap + legend_gap + legend_h # No row gap after the last row
    fig = plt.figure(figsize=(fig_w, fig_h))

    def rect(left: float, bottom: float, width: float, height: float) -> list[float]:
        """Inches to figure fractions."""
        return [left / fig_w, bottom / fig_h, width / fig_w, height / fig_h]

    for k, unit_id in enumerate(ids):
        unit_id = int(unit_id)
        r, c = divmod(k, n_cols)
        left = c * col_width + col_gap / 2
        map_bottom = fig_h - (fig_title_h + r * row_h + panel_title_h + map_size)
        ax_map = fig.add_axes(rect(left, map_bottom, map_size, map_size))
        ax_bar = fig.add_axes(rect(left, map_bottom - gap_h - bar_h, map_size, bar_h))

        line = lines.loc[unit_id]
        row = shares.loc[unit_id]
        plot_landuse_map(ax_map, raster, transform, line, corridors.loc[unit_id], margin, min_corridor_fraction)
        panel_title = _panel_title(
            unit,
            unit_id,
            line.length / 1000, # m to km
            int(row["n_pixels"]),
            detail=details[unit_id] if details is not None else None,
            symbol=symbol,
            show_pixels=show_pixels,
        )
        ax_map.set_title(panel_title, fontsize=fontsize, loc="left", pad=title_pad)
        plot_share_bar(ax_bar, row)

    _add_landuse_legend(
        fig, present, ncol=-(-len(present) // legend_rows), fontsize=fontsize - 1, y=legend_h / 2 / fig_h
    )
    if title is not None:
        fig.suptitle(title, fontsize=14, y=1 - fig_title_h / 2 / fig_h, va="center")
    return fig


def plot_link_landuse_grid(
    edge_ids: Sequence[int],
    edges: gpd.GeoDataFrame,
    corridors: gpd.GeoSeries, # Same order as edges
    shares: pd.DataFrame,
    raster: np.ndarray,
    transform: Affine,
    **kwargs,
) -> Figure:
    """Land use grid for links: plot_landuse_grid with lines and corridors indexed by edge_id."""
    ids = edges["edge_id"].to_numpy()
    return plot_landuse_grid(
        edge_ids, edges.geometry.set_axis(ids), corridors.set_axis(ids),
        shares, raster, transform, unit="Link", **kwargs
    )


def plot_buffer_and_corridor(
    line: Geometry,
    r: float,
    raster: np.ndarray,
    transform: Affine,
    panel_size: float = 3.4,
    margin: float = .15,
    fontsize: float = 10
) -> Figure:
    """Land use map of one link with its uncut buffer (left) and its corridor with end cuts (right)."""
    fig, axes = plt.subplots(
        1, 2, figsize=(2 * panel_size, panel_size), layout="constrained"
    )
    plot_landuse_map(axes[0], raster, transform, line, line.buffer(r), margin)
    plot_landuse_map(axes[1], raster, transform, line, get_link_corridor(line, r), margin)
    axes[0].set_title(r"Buffer $\mathcal{B}(e)$", fontsize=fontsize)
    axes[1].set_title(r"Corridor $\mathcal{C}(e)$", fontsize=fontsize)
    return fig
