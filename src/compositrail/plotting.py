from numbers import Number
from types import NoneType
from PIL import Image
from pathlib import Path
import matplotlib as mpl
from matplotlib import layout_engine
from matplotlib.cm import ScalarMappable
from matplotlib.pylab import f
import seaborn as sns
from scipy.interpolate import interpn
import xarray as xr

from .open_composite import open_composite, prep_composite
from .geo import REGION
from .data import time_input_to_datetime
import numpy as np
import cartopy.crs as ccrs
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from cartopy.mpl.geoaxes import GeoAxes
import dask
from scipy.stats import mannwhitneyu


import matplotlib.pyplot as plt
from matplotlib.colors import (
    BoundaryNorm,
    ListedColormap,
    LogNorm,
    Normalize,
    CenteredNorm,
    TwoSlopeNorm,
)
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator


def _calculate_agg_field(
    ds,
    var,
    over_vars,
    matthews,
    suffix,
    coarsening,
    level_coarsening,
    coarsening_agg,
    agg_func,
    min_low_count,
):
    """
    Helper function to encapsulate the core aggregation logic.
    This avoids code duplication and centralizes the computation steps.
    """
    if matthews:
        # Matthews Correlation Coefficient calculation
        fields = [
            getattr(
                coarsen(
                    ds[v + suffix],
                    xy=coarsening,
                    level=level_coarsening,
                    coarsening_agg=coarsening_agg,
                ),
                agg_func,
            )("low_id")
            for v in ["tp", "tn", "fp", "fn"]
        ]

        tp, tn, fp, fn = fields[0], fields[1], fields[2], fields[3]
        numerator = tp * tn - fp * fn
        denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))

        # Calculate MCC, filling with 0 where the denominator is 0 (as per original logic)
        agg_field = (numerator / denominator).fillna(0)
        nan_mask = ds["tp" + suffix].isnull()

    else:
        # Check if the operation would result in a "mean of means"
        is_mean_of_means = (coarsening_agg == "mean") and (agg_func == "mean")

        # Sum the input variables
        agg_field = sum([ds[v] for v in var])
        # agg_field = ds[var[0]]

        # Define the NaN mask immediately after creating the field
        nan_mask = agg_field.isnull()

        if is_mean_of_means:
            # --- ROBUST MEAN CALCULATION ---
            # To avoid a biased "mean of means", we calculate the total sum and the
            # total count of valid data points across all aggregation steps,
            # then perform a single division at the end.

            # 1. Coarsen by summing the data values.
            coarsened_sum = coarsen(
                agg_field,
                xy=coarsening,
                level=level_coarsening,
                coarsening_agg="sum",  # NOTE: We use 'sum' here intentionally
            )

            # 2. Coarsen by counting the number of valid (non-NaN) points.
            valid_points = (~agg_field.isnull()).astype(int)
            coarsened_count = coarsen(
                valid_points,
                xy=coarsening,
                level=level_coarsening,
                coarsening_agg="sum",
            )

            if "low_id" in coarsened_sum.dims:
                # Aggregate the sums and counts across the 'low_id' dimension
                total_sum = coarsened_sum.sum("low_id")
                total_count = coarsened_count.sum("low_id")

                # Apply the filter based on the minimum number of valid members
                if min_low_count > 0:
                    # A member is considered valid if it contributes at least one data point
                    # to the coarse cell.
                    valid_member_count = (coarsened_count > 0).sum("low_id")
                    total_sum = total_sum.where(valid_member_count >= min_low_count)
                    total_count = total_count.where(valid_member_count >= min_low_count)

                # 3. Calculate the final, robust mean
                agg_field = total_sum / total_count
            else:
                # If no 'low_id' dimension, just perform the division
                agg_field = coarsened_sum / coarsened_count

        else:
            # --- ORIGINAL (NON-MEAN-OF-MEANS) LOGIC ---
            # This path is safe for combinations like a 'sum' followed by a 'mean'.
            agg_field = coarsen(
                agg_field,
                xy=coarsening,
                level=level_coarsening,
                coarsening_agg=coarsening_agg,
            )

            if min_low_count > 0:
                agg_field = agg_field.where(
                    (~agg_field.isnull()).sum(["low_id"]) >= min_low_count
                )
            if "low_id" in agg_field.dims:
                agg_field = getattr(agg_field, agg_func)("low_id")

        if over_vars is not None:
            # OPTIMIZED: Sum raw variables first, then apply operations once.
            over_field_raw = sum([ds[v] for v in over_vars])
            over_field = over_field_raw.where(~nan_mask)

            over_field = coarsen(
                over_field,
                xy=coarsening,
                level=level_coarsening,
                coarsening_agg=coarsening_agg,
            )
            if min_low_count > 0:
                over_field = over_field.where(
                    (~(over_field.isnull())).sum(["low_id"]) >= min_low_count
                )
            if "low_id" in over_field.dims:
                over_field = getattr(over_field, agg_func)("low_id")

            # Perform division, handling division-by-zero cases
            agg_field = (agg_field / over_field).where(over_field != 0, 0)

    return agg_field, nan_mask


def composite_plot(
    big_ds,
    ax=None,
    norm=None,
    var="issr",
    over_vars=None,
    agg="mean",
    outdir=None,
    coarsening=1,
    coarsening_agg="mean",
    level=2,
    counterfactual=None,
    isobars=True,
    legend=True,
    winds=True,
    pressure_kwargs=None,
    winds_kwargs=None,
    composite_kwargs=None,
    add_cbar=True,
    cbar_kwargs=None,
    min_low_count=0,
    title=False,
    mask_pressures_and_winds=False,
    label_ticks=True,
    label_axes=True,
    sizebar=False,
    significance_mask=None,  # MODIFIED: Added parameter for significance mask
):
    """
    Optimized function to create a composite plot from a Dask-backed dataset.
    """
    # --- 1. Initial Setup ---
    suffix = ""

    if var[:3] == "mcc":
        matthews = True
        suffix = var[3:]
        over_vars = None
    else:
        matthews = False
        var = [var] if isinstance(var, str) else var

    if isinstance(over_vars, str):
        over_vars = [over_vars]

    all_vars = var + (over_vars or [])
    if matthews:
        all_vars = [v + suffix for v in ["tp", "tn", "fp", "fn"]]

    pressure_kwargs = pressure_kwargs or {}
    winds_kwargs = winds_kwargs or {}
    composite_kwargs = composite_kwargs or {}
    cbar_kwargs = cbar_kwargs or {}

    if norm is None:
        norm = CenteredNorm(0) if counterfactual is not None else Normalize()

    if ax is None:
        fig, ax = plt.subplots(constrained_layout=True, figsize=(4, 4))
    else:
        fig = ax.get_figure()

    pressure_var = (
        "sea_level_pressure"
        if "sea_level_pressure" in big_ds
        else "pressures_for_detection"
    )

    if any(["level" in big_ds[v].dims for v in all_vars]) and (
        isinstance(level, (int, slice))
    ):
        big_ds = big_ds.sel(level=level)
        if counterfactual is not None:
            counterfactual = counterfactual.sel(level=level)

    check_var = var[0] if not matthews else "tp" + suffix
    level_coarsening = (
        big_ds.level.size
        if "level" in big_ds[check_var].dims
        and (level == "coarsen" or isinstance(level, slice))
        else 1
    )
    agg_func = "std" if agg == "std" else "mean"

    # --- 2. Build Lazy Dask Graph ---

    # Calculate the primary aggregated field
    agg_field, nan_mask = _calculate_agg_field(
        big_ds,
        var,
        over_vars,
        matthews,
        suffix,
        coarsening,
        level_coarsening,
        coarsening_agg,
        agg_func,
        min_low_count,
    )

    # Prepare nan_mask for masking other fields
    if "level" in nan_mask.dims:
        nan_mask = (
            nan_mask.all("level") if level == "coarsen" else nan_mask.sel(level=level)
        )

    if not mask_pressures_and_winds:
        nan_mask = xr.zeros_like(nan_mask, dtype=bool)

    # Define pressure and wind fields lazily
    if isobars:
        pressure_field = big_ds[pressure_var].where(~nan_mask).mean("low_id") / 100
    if winds:
        uwindlevel = 2 if not isinstance(level, int) else level
        uwinds = (
            big_ds.uwinds.sel(level=uwindlevel).where(~nan_mask).mean("low_id")
            if "level" in big_ds.uwinds.dims
            else big_ds.uwinds.where(~nan_mask).mean("low_id")
        )
        vwinds = (
            big_ds.vwinds.sel(level=uwindlevel).where(~nan_mask).mean("low_id")
            if "level" in big_ds.vwinds.dims
            else big_ds.vwinds.where(~nan_mask).mean("low_id")
        )

    # Handle counterfactual subtraction (still lazily)
    if counterfactual is not None:
        counter_agg_field, _ = _calculate_agg_field(
            counterfactual,
            var,
            over_vars,
            matthews,
            suffix,
            coarsening,
            level_coarsening,
            coarsening_agg,
            agg_func,
            min_low_count,
        )
        agg_field -= counter_agg_field
        if isobars:
            pressure_field -= counterfactual[pressure_var].mean("low_id") / 100
        if winds:
            windlevel = 2 if not isinstance(level, int) else level
            if "level" in counterfactual.uwinds.dims:
                uwinds -= counterfactual.uwinds.sel(level=windlevel).mean("low_id")
                vwinds -= counterfactual.vwinds.sel(level=windlevel).mean("low_id")
            else:
                uwinds -= counterfactual.uwinds.mean("low_id")
                vwinds -= counterfactual.vwinds.mean("low_id")

    # --- 3. Execute Dask Graph in a Single Step ---
    fields_to_compute = [agg_field]
    if isobars:
        fields_to_compute.append(pressure_field)
    if winds:
        fields_to_compute.extend([uwinds, vwinds])

    print("Computing fields...")
    results = dask.compute(*fields_to_compute)
    print("...computation done.")

    # Unpack the computed numpy-backed arrays
    agg_field_computed = results[0]
    result_idx = 1
    if isobars:
        pressure_field_computed = results[result_idx]
        result_idx += 1
    if winds:
        uwinds_computed = results[result_idx]
        vwinds_computed = results[result_idx + 1]

    # --- 4. Plot Computed Results ---
    print("Plotting...")
    h = agg_field_computed.plot.imshow(
        x="x", y="y", ax=ax, norm=norm, add_colorbar=False, **composite_kwargs
    )

    # NEW: Plotting significance
    if significance_mask is not None:
        # MODIFIED: Add a separate contour to draw the white dots on top
        with mpl.rc_context({"hatch.color": "white", "hatch.linewidth": 0.2}):
            ax.contourf(
                significance_mask.x,
                significance_mask.y,
                significance_mask,
                levels=[0.5, 1.5],
                colors=["none"],  # This makes the background transparent
                hatches=["...."],  # A dense dot pattern
            )

    if add_cbar:
        cbar_kwargs = {
            **dict(
                label=f"{agg} {var}",
                location="bottom",
                # shrink=0.9
            ),
            **cbar_kwargs,
        }
        plt.colorbar(h, ax=ax, **cbar_kwargs)

    if isobars:
        pressure_defaults = dict(
            locator=MultipleLocator(5), colors="lightgray", linewidths=0.5
        )
        cs = ax.contour(
            big_ds.x,
            big_ds.y,
            pressure_field_computed,
            **{**pressure_defaults, **pressure_kwargs},
        )
        ax.clabel(cs, colors="lightgray", fontsize="x-small")
        if legend:
            ax.legend(
                [Line2D([0], [0], color=pressure_kwargs.get("colors", "lightgray"))],
                ["Sea level pressure (hPa)"],
            )

    if winds:
        wind_ds_computed = xr.Dataset(
            {"uwinds": uwinds_computed, "vwinds": vwinds_computed}
        )
        wind_ds_computed.coarsen(x=5, y=5, boundary="trim").mean().plot.quiver(
            x="x", y="y", u="uwinds", v="vwinds", ax=ax, add_guide=False, **winds_kwargs
        )

    # --- 5. Final Figure Formatting ---
    ax.set_aspect("equal")
    if label_axes:
        ax.set_xlabel(f"Distance from system centre (km)")
        ax.set_ylabel(f"Distance from system centre (km)")
    else:
        ax.set_xlabel("")
        ax.set_ylabel("")

    if title:
        time_strs = (
            time_input_to_datetime(big_ds.start_time).strftime("%Y-%m-%d"),
            time_input_to_datetime(big_ds.end_time).strftime("%Y-%m-%d"),
        )
        fig.suptitle(
            f"{big_ds.sizes['low_id']} MSLP minima\nNorth Atlantic {time_strs[0]} - {time_strs[1]}"
        )

    ticklabels = (
        ["$-2000$", "$-1000$", "$0$", "$1000$", "$2000$"] if label_ticks else []
    )
    ax.set_xticks([-2000, -1000, 0, 1000, 2000], labels=ticklabels)
    ax.set_yticks([-2000, -1000, 0, 1000, 2000], labels=ticklabels)
    ax.set_xlim(-2000, 2000)
    ax.set_ylim(-2000, 2000)

    if sizebar:
        from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

        scalebar = AnchoredSizeBar(
            ax.transData,
            1000,
            "1000 km",
            "lower right",
            pad=0.0,
            color="white",
            frameon=False,
            size_vertical=1,
            fontproperties={"size": 8},
        )
        ax.add_artist(scalebar)

    return fig, ax


def inset_map(ax, region):
    inset_ax = inset_axes(
        ax,
        width="30%",
        height="17.5%",
        loc="upper left",
        axes_class=GeoAxes,
        axes_kwargs={"projection": ccrs.PlateCarree()},
        borderpad=0.2,
    )
    inset_ax.set_extent(region)
    # inset_ax.set_xlim(*region[:2])
    # inset_ax.set_ylim(*region[2:])
    inset_ax.set_aspect("equal")
    inset_ax.coastlines(linewidth=0.2)

    return inset_ax


def tile_plot(
    big_ds,
    var,
    region=(*REGION["lon"], *REGION["lat"]),
    to_save=False,
    outdir=None,
    vorticity=False,
    level=2,
    rng_seed=42,
):

    fig = plt.figure(figsize=(12 / 2.54, 7 / 2.54), layout="compressed")
    # plt.subplots(4, 4, sharex=True, sharey=True, layout="constrained", figsize=(12,8))
    norm = Normalize(big_ds[var].min().compute(), big_ds[var].max().compute())
    cmap = "viridis"
    if var == "rhi":
        # norm = Normalize(-0.05, 1.7)
        norm = TwoSlopeNorm(1.0, -0.05, 1.2)
        cmap = sns.diverging_palette(220, 280, s=70, l=75, as_cmap=True)

    generator = np.random.default_rng(rng_seed)
    ints = generator.integers(0, big_ds.sizes["low_id"], 16, endpoint=False)
    for i_ax, i in enumerate(np.sort(ints)):
        ax = plt.subplot(
            4,
            4,
            i_ax + 1,
            projection=ccrs.Orthographic(
                big_ds.sel(low_id=i).lon.values, big_ds.sel(low_id=i).lat.values
            ),
        )
        plot_low(
            big_ds,
            i,
            ax,
            level=level,
            var=var,
            norm=norm,
            cmap=cmap,
            vorticity=vorticity,
            region=region,
        )

    if to_save:
        fig.savefig(outdir / f"{var}_tiles.pdf", dpi=400)


def two_level_tileplot(big_ds, n_cols=3, rng_seed=42, ints_low=None):

    norm = TwoSlopeNorm(1.0, -0.05, 1.2)
    cmap = sns.diverging_palette(220, 280, s=70, l=75, as_cmap=True)
    cmap_iagos = sns.diverging_palette(180, 340, s=100, l=75, as_cmap=True)

    flare = sns.color_palette("flare", as_cmap=True)
    colors = list(sns.color_palette("Blues_r", n_colors=5)) + [
        flare(0.0),
        flare(0.5),
        flare(1.0),
        "purple",
    ]
    levels = [0.2 * i for i in range(5)] + [0.9, 0.9779, 1.0, 1.1, 1.2]
    cmap = ListedColormap(colors)
    cmap.set_over("mediumvioletred")
    norm = BoundaryNorm(levels, cmap.N)

    if ints_low is None:
        generator = np.random.default_rng(rng_seed)
        ints_low = generator.integers(0, big_ds.sizes["low_id"], n_cols, endpoint=False)
        ints_low = np.sort(ints_low)

    iis_low = range(n_cols)

    projections = [
        ccrs.Orthographic(
            big_ds.lon.isel(low_id=i).values, big_ds.lat.isel(low_id=i).values
        )
        for i in ints_low
    ]
    fig, axes = plt.subplot_mosaic(
        [
            ["."] + [f"low{i}" for i in iis_low] + ["cb_era5"],
            ["."] + [f"high{i}" for i in iis_low] + ["cb_era5"],
            ["."] + ["." for i in iis_low] + ["cb_era5"],
        ],
        width_ratios=[0.2] + [1 for i in iis_low] + [0.1],
        height_ratios=[1, 1, 0.1],
        # figsize=(15.6 / 2.54, 11 / 2.54),
        figsize=(12 / 2.54, 8 / 2.54),
        layout="compressed",
        # gridspec_kw=dict(hspace=0.05, wspace=0.05, left=0.2, bottom=0.2),
        per_subplot_kw={f"low{i}": dict(projection=projections[i]) for i in iis_low}
        | {f"high{i}": dict(projection=projections[i]) for i in iis_low},
    )
    letters = "abcdefghijklmnop"
    for i_ax, i in enumerate(ints_low):
        plot_low(
            big_ds,
            i,
            axes[f"low{i_ax}"],
            level=5,
            cbars=False,
            norm=norm,
            cmap=cmap,
            iagos=False,
        )
        plot_low(
            big_ds,
            i,
            axes[f"high{i_ax}"],
            level=2,
            cbars=False,
            norm=norm,
            cmap=cmap,
            iagos=False,
        )

        axes[f"low{i_ax}"].set_title("")
        axes[f"high{i_ax}"].set_title("")

        axes[f"low{i_ax}"].set_title(f"({letters[i_ax]})", loc="left")
        axes[f"high{i_ax}"].set_title(f"({letters[i_ax+3]})", loc="left")

        g1 = axes[f"high{i_ax}"].gridlines(
            xlocs=MultipleLocator(10),
            ylocs=MultipleLocator(10),
            linewidth=0.2,
            draw_labels=True,
        )
        g2 = axes[f"low{i_ax}"].gridlines(
            xlocs=MultipleLocator(10),
            ylocs=MultipleLocator(10),
            linewidth=0.2,
            draw_labels=True,
        )

        g1.xlabels_top = True
        g1.ylabels_right = True
        g1.right_labels = False
        g1.top_labels = False
        g1.xlabel_style = {"size": "x-small"}
        g1.ylabel_style = {"size": "x-small"}
        g1.xformatter = FuncFormatter(lambda x, pos: f"${x:.0f}$\\textdegree")
        g1.yformatter = FuncFormatter(lambda y, pos: f"${y:.0f}$\\textdegree")
        g1.xpadding = 2
        g1.ypadding = 2

        g2.xlabels_top = True
        g2.ylabels_right = True
        g2.right_labels = False
        g2.top_labels = False
        g2.xlabel_style = {"size": "x-small"}
        g2.ylabel_style = {"size": "x-small"}
        g2.xformatter = FuncFormatter(lambda x, pos: f"${x:.0f}$\\textdegree")
        g2.yformatter = FuncFormatter(lambda y, pos: f"${y:.0f}$\\textdegree")
        g2.xpadding = 2
        g2.ypadding = 2

        date = (
            big_ds.time.isel(low_id=i)
            .values.astype("datetime64[m]")
            .item()
            .strftime("%Y-%m-%d %H:%M")
        )
        axes[f"low{i_ax}"].set_title(date)
    # Add colorbars
    # plt.colorbar(
    #     ScalarMappable(norm=norm, cmap=cmap_iagos),
    #     cax=axes["cb_iagos"],
    #     label="IAGOS RHi",
    #     extend="both",
    # )
    # plt.colorbar(
    #     ScalarMappable(norm=norm, cmap=cmap),
    #     cax=axes["cb_era5"],
    #     label="ERA5 Relative humidity with respect to ice",
    #     extend="both",
    # )
    flare = sns.color_palette("flare", as_cmap=True)
    colors = list(sns.color_palette("Blues_r", n_colors=5)) + [
        flare(0.0),
        flare(0.5),
        flare(1.0),
        "purple",
    ]
    levels = [0.2 * i for i in range(5)] + [0.9, 0.9779, 1.0, 1.1, 1.2]

    norm_cb = BoundaryNorm(np.arange(len(levels)), cmap.N)
    cb = plt.colorbar(
        ScalarMappable(norm=norm_cb, cmap=cmap),
        cax=axes["cb_era5"],
        label="Relative humidity with respect to ice (\%)",
        extend="max",
        ticks=np.arange(len(levels)),
    )
    axes["cb_era5"].set_yticklabels(
        ["0", "20", "40", "60", "80", "90", "97.79", "100", "110", "120"],
    )
    axes["cb_era5"].grid(False, axis="y")
    # axes["cb_iagos"].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])

    # Add text rotated 90 degrees
    plt.text(
        -0.2,
        0.5,
        "High-level (260 hPa)",
        ha="center",
        va="center",
        transform=axes["high0"].transAxes,
        rotation=90,
    )
    plt.text(
        -0.2,
        0.5,
        "Mid-level (470 hPa)",
        ha="center",
        va="center",
        transform=axes["low0"].transAxes,
        rotation=90,
    )
    from matplotlib.cm import get_cmap

    purples = get_cmap("Purples")
    flare = sns.color_palette("flare", as_cmap=True)
    fig.legend(
        [
            Line2D([0], [0], color=flare(1.0), linewidth=4),
            Line2D([0], [0], color=flare(0.5), linewidth=4),
            Line2D([0], [0], color=flare(0.0), linewidth=4),
            Line2D([0], [0], color="gray"),
        ],
        [
            "ISSR (ERA5)",
            "ISSR (Teoh et al., 2022)",
            "90 \\% RH$_\\text{{ice}}$ (ERA5)",
            "Sea level pressure (hPa)",
        ],
        loc="lower left",
        ncol=2,
        bbox_to_anchor=(0.06, 0.0),
    )
    return fig


def plot_low(
    big_ds,
    i,
    ax,
    level=2,
    var="rhi",
    norm=None,
    cmap="viridis",
    vorticity=False,
    region=(*REGION["lon"], *REGION["lat"]),
    cbars=True,
    iagos=True,
):
    ax.set_aspect("equal")
    # breakpoint()
    h = ax.pcolormesh(
        big_ds.x * 1e3,
        big_ds.y * 1e3,
        big_ds[var].isel(low_id=i, level=level),
        norm=norm,
        cmap=cmap,
        rasterized=True,
    )

    if cbars and var == "rhi" and isinstance(norm, TwoSlopeNorm):
        cb = plt.colorbar(
            h,
            ax=ax,
            label=var,
            extend="both",
            # shrink=0.9
        )
        cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])
    elif cbars:
        cb = plt.colorbar(
            h,
            ax=ax,
            label=var,
            # shrink=0.9
        )
    if var == "rhi" and "iagos_rhi" in big_ds and iagos:
        h = ax.pcolormesh(
            big_ds.x * 1e3,
            big_ds.y * 1e3,
            big_ds.iagos_rhi.isel(low_id=i).mean("level"),
            norm=norm,
            cmap=sns.diverging_palette(180, 340, s=100, l=75, as_cmap=True),
            # alpha=0.5,
        )
        if cbars:
            cb = plt.colorbar(
                h,
                ax=ax,
                label="IAGOS RHi",
                extend="both",
                # shrink=0.9
            )
            cb.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])

    if vorticity:
        # vort = get_vorticity(big_ds.uwind.isel(low_id=i), big_ds.vwind.isel(low_id=i), xy=True) / * 1e6
        vort = (
            big_ds.vorticities.isel(
                low_id=i, x=slice(None, None, 5), y=slice(None, None, 5)
            )
            * 1e6
        )  # can I trace the 1e3...
        uwinds = big_ds.uwinds.isel(
            low_id=i, x=slice(None, None, 5), y=slice(None, None, 5)
        )
        vwinds = big_ds.vwinds.isel(
            low_id=i, x=slice(None, None, 5), y=slice(None, None, 5)
        )
        if "level" in big_ds.uwinds.dims:
            uwinds = uwinds.sel(level=level)
            vwinds = vwinds.sel(level=level)
            vort = vort.sel(level=level).values.flatten()
        else:
            vort = vort.values.flatten()

        args = {
            "X": big_ds.x[::5] * 1e3,
            "Y": big_ds.y[::5] * 1e3,
            "U": uwinds,
            "V": vwinds,
            "C": vort,
            "cmap": sns.diverging_palette(230, 290, s=100, l=75, as_cmap=True),
        }
        h = ax.quiver(**args)
        plt.colorbar(
            h,
            ax=ax,
            label="Vorticity ($10^6\\,\\mathrm{{s^{{-1}}}}$)",
            extend="both",
            # shrink=0.9,
        )
    else:
        uwinds = big_ds.uwinds.isel(
            low_id=i, x=slice(None, None, 5), y=slice(None, None, 5)
        )
        vwinds = big_ds.vwinds.isel(
            low_id=i, x=slice(None, None, 5), y=slice(None, None, 5)
        )
        if "level" in big_ds.uwinds.dims:
            uwinds = uwinds.sel(level=2)
            vwinds = vwinds.sel(level=2)
        ax.quiver(
            big_ds.x[::5] * 1e3,
            big_ds.y[::5] * 1e3,
            uwinds,
            vwinds,
            color="gray",
        )

    cs = ax.contour(
        big_ds.x * 1e3,
        big_ds.y * 1e3,
        big_ds.sea_level_pressure.isel(low_id=i) / 100,
        locator=MultipleLocator(10),
        linewidths=0.5,
        colors="gray",
    )
    ax.clabel(cs, fontsize="x-small")

    from matplotlib.cm import get_cmap

    purples = get_cmap("Purples")
    flare = sns.color_palette("flare", as_cmap=True)
    ax.set_title(f"Low {i}")
    ax.set_xlabel(f"x (km {big_ds.x.attrs['direction']})")
    ax.set_ylabel(f"y (km {big_ds.y.attrs['direction']})")
    if hasattr(ax, "coastlines"):
        ax.coastlines(linewidth=0.2, color="white")

    # region = (*REGION["lon"], *REGION["lat"])#(360-100, 360, 80, 20)
    region = (region[0] - 10, region[1] + 10, region[2] + 10, region[3] - 10)
    ax_map = inset_map(ax, region=region)
    comp_lon = big_ds.isel(low_id=i).lon
    comp_lat = big_ds.isel(low_id=i).lat
    ax_map.scatter(comp_lon, comp_lat, color="red", s=5)
    lons = big_ds.isel(low_id=i).rel_lon + comp_lon
    lats = big_ds.isel(low_id=i).rel_lat + comp_lat

    composite_region_edges_lons = np.concatenate(
        [lons[:, 0], lons[-1, :], lons[::-1, -1], lons[0, ::-1]]
    )
    composite_region_edges_lats = np.concatenate(
        [lats[:, 0], lats[-1, :], lats[::-1, -1], lats[0, ::-1]]
    )

    ax_map.plot(
        composite_region_edges_lons,
        composite_region_edges_lats,
        color="red",
        linewidth=0.5,
    )


def plot_locations(composite):
    _, ax = plt.subplots(
        subplot_kw=dict(projection=ccrs.PlateCarree()), constrained_layout=True
    )
    h = ax.scatter(
        composite.lon + 0.2 * np.random.random(composite.sizes["low_id"]),
        composite.lat + 0.2 * np.random.random(composite.sizes["low_id"]),
        s=0.5,
        c=(composite.time - np.datetime64("2018-01-01T00:00")).astype(float)
        / 1e9
        / 60
        / 60
        / 24,
    )
    plt.colorbar(h, label="Day of year")
    ax.coastlines()
    ax.gridlines(draw_labels=True)
    return ax


def digitize(vals, n_bins=1000):
    buffer = (np.max(vals) - np.min(vals)) / (n_bins * 10)
    bins = np.linspace(np.min(vals), np.max(vals) + buffer, n_bins)
    digitized = np.digitize(vals, bins)
    return (bins[digitized] + bins[digitized - 1]) / 2


def create_gif_from_pngs(png_dir: Path, output_path: str, duration: int = 200):
    """
    Create a GIF from a set of PNG images.

    :param png_dir: Directory containing PNG images
    :param output_path: Path to save the output GIF
    :param duration: Duration of each frame in milliseconds
    """
    # Load all PNG images
    images = [Image.open(file) for file in sorted(png_dir.glob("*.png"))]

    # Save as GIF
    images[0].save(
        output_path, save_all=True, append_images=images[1:], duration=duration, loop=0
    )


def outline_low(single_low, ax=None):
    lats = single_low.lat + single_low.rel_lat
    lons = single_low.lon + single_low.rel_lon

    composite_region_edges_lons = np.concatenate(
        [lons[:, 0], lons[-1, :], lons[::-1, -1], lons[0, ::-1]]
    )
    composite_region_edges_lats = np.concatenate(
        [lats[:, 0], lats[-1, :], lats[::-1, -1], lats[0, ::-1]]
    )
    if ax is None:
        ax = plt.gca()
    ax.plot(
        composite_region_edges_lons,
        composite_region_edges_lats,
        color="red",
        linewidth=0.5,
    )
    return ax


def coarsen(field, coarsening_agg="mean", xy=1, level=1):
    # This should be used for fields where there is a limited extent to the data
    coarsening_kwargs = {
        "x": xy,
        "y": xy,
        "level": level,
    }
    coarsening_kwargs = {
        k: v for k, v in coarsening_kwargs.items() if (k in field.dims) and (v > 1)
    }

    if len(coarsening_kwargs) == 0:
        return field

    if coarsening_agg == "area_normalised_sum":
        # TODO: get rid of this, it's a hack and i think mean should work
        all_na = field.isnull().all(
            ["x", "y"] + (["level"] if "level" in field.dims else [])
        )
        field = field.coarsen(boundary="trim", **coarsening_kwargs).reduce(
            lambda x, axis: np.nansum(x, axis)
            / ((~np.isnan(x)).sum(axis))
            * np.ones_like(x).sum(axis)
        )
        field = field.where(~all_na)
    elif coarsening_agg == "sum":
        # Where there is na at one edge (new_contrail_length, but idr why) .sum(skipna=False) breaks down, so use area normalised sum.

        coarsened_sum = field.coarsen(boundary="trim", **coarsening_kwargs).sum(
            skipna=True
        )
        valid_count = (
            (~field.isnull()).coarsen(boundary="trim", **coarsening_kwargs).sum()
        )
        field = coarsened_sum.where(valid_count >= 1)

        # TODO: make sure there is something sensible going on for *meaningful nans* i.e. iagos_rhi... Think .mean() should work for this.
        # Maybe fixed by min_count...?
    else:
        field = getattr(
            field.coarsen(boundary="trim", **coarsening_kwargs),
            coarsening_agg,
        )()
    return field.squeeze()


def decoarsen(field, shape=(161, 161)):
    coarse_field = field.interp(
        x=np.linspace(-2000, 2000, shape[0]),
        y=np.linspace(-2000, 2000, shape[1]),
        method="nearest",
        kwargs={"fill_value": "extrapolate"},
    )
    field_resolution = field.x[1] - field.x[0]
    extent = (-2000, field_resolution * field.sizes["x"])
    coarse_field.sel(x=slice(*extent), y=slice(*extent))
    return coarse_field


class CompositeCounterfactualPlotter:
    def __init__(self, composite=None, counterfactual=None, rotated=None):
        if rotated is not None and (
            composite is not None and counterfactual is not None
        ):
            raise ValueError(
                "composite and counterfactual already loaded. rotation argument ignored."
            )
        if composite is None:
            composite = open_composite(rotated=rotated)
            composite = prep_composite(composite)
        if counterfactual is None:
            counterfactual = open_composite(counterfactual=True, rotated=rotated)
            counterfactual = prep_composite(counterfactual)

        self.composite = prep_composite(composite)
        self.counterfactual = prep_composite(counterfactual)

    def plot(
        self,
        var,
        over_vars: NoneType | list[str] | str = None,
        level=2,
        coarsening=1,
        coarsening_agg="mean",
        cmaps=("viridis", "snsPuGr", "viridis"),
        norms=(None, None, None),
        min_low_count=0,
        ax_comp=None,
        ax_signal=None,
        ax_counter=None,
        sizebar=False,
        cbar_labels=None,
        significance_test=False,  # MODIFIED: New parameter to enable significance testing
        kwargs_comp={},
        kwargs_signal={},
        kwargs_coun={},
        **kwargs,
    ):
        """
        This method generates a plot for the given variable from the composite and counterfactual data.
        The plot consists of three subplots: the composite, the signal (composite minus counterfactual),
        and the counterfactual.

        Parameters:
            var (str): The variable to plot.
            level (int, optional): The level at which to slice the data. Defaults to 2.
            coarsening (int, optional): The factor by which to coarsen the data. Defaults to 1.
            cmaps (tuple, optional): The colormaps to use for the composite, signal, and counterfactual plots.
                                     Defaults to ("viridis", "snsPuGr", "Greens").
            norms (tuple, optional): The norms to use for the composite, signal, and counterfactual plots.
                                     Defaults to (None, CenteredNorm(0), None).
            min_low_count (int, optional): The minimum number of non-null values required in a column for it
                                           to be included in the plot. Defaults to 0.
            significance_test (bool, optional): If True, performs a Mann-Whitney U test and shows significance on the signal plot. Defaults to False.
            **kwargs: Additional keyword arguments to pass to the composite_plot function.

        Returns:
            fig: The figure object.
            (ax_comp, ax_signal, ax_counter): The axes objects for the composite, signal, and counterfactual plots.
        """

        # --- Variable Handling and Setup ---
        matthews = False
        suffix = ""
        if isinstance(var, str):
            if var[:3] == "mcc":
                matthews = True
                suffix = var[3:]
                over_vars = None
                all_vars_to_check = [
                    "tp" + suffix,
                    "tn" + suffix,
                    "fp" + suffix,
                    "fn" + suffix,
                ]
            else:
                var = [var]

        if not matthews:
            if isinstance(over_vars, str):
                over_vars = [over_vars]
            all_vars_to_check = var + (over_vars if over_vars is not None else [])

        # --- Significance Calculation ---
        significance_mask = None
        if significance_test:
            print("Performing significance test...")

            # Helper function to prepare the data for testing
            def _get_testable_field(
                ds, var_list, over_vars_list, matthews_flag, suffix_str
            ):
                if matthews_flag:
                    raise NotImplementedError(
                        "Significance test for MCC is not yet implemented."
                    )
                else:
                    field = sum([ds[v] for v in var_list])
                    if over_vars_list is not None:
                        over_field = sum([ds[v] for v in over_vars_list])
                        field = (field / over_field).where(over_field != 0)
                return field

            # Prepare data arrays
            comp_da = _get_testable_field(
                self.composite, var, over_vars, matthews, suffix
            )
            counter_da = _get_testable_field(
                self.counterfactual, var, over_vars, matthews, suffix
            )

            # --- Robust level handling ---
            level_coarsening_flag = False
            if "level" in comp_da.dims:
                if isinstance(level, (int, slice)):
                    comp_da = comp_da.sel(level=level)
                    counter_da = counter_da.sel(level=level)
                elif level == "coarsen":
                    level_coarsening_flag = True

            if coarsening > 1:
                comp_da = coarsen(comp_da, xy=coarsening, coarsening_agg=coarsening_agg)
                counter_da = coarsen(
                    counter_da, xy=coarsening, coarsening_agg=coarsening_agg
                )

            if level_coarsening_flag:
                comp_da = comp_da.mean("level")
                counter_da = counter_da.mean("level")

            # The core Mann-Whitney U test function for a single pair of 1D arrays
            def u_test(x, y):
                x_clean = x[~np.isnan(x)]
                y_clean = y[~np.isnan(y)]
                if len(x_clean) < 5 or len(y_clean) < 5:
                    return np.nan
                _, p = mannwhitneyu(x_clean, y_clean, alternative="two-sided")
                return p

            # --- Significance Calculation ---
        significance_mask = None
        if significance_test:
            print("Performing significance test...")

            # Helper function to prepare the data for testing
            def _get_testable_field(
                ds, var_list, over_vars_list, matthews_flag, suffix_str
            ):
                if matthews_flag:
                    raise NotImplementedError(
                        "Significance test for MCC is not yet implemented."
                    )
                else:
                    field = sum([ds[v] for v in var_list])
                    if over_vars_list is not None:
                        over_field = sum([ds[v] for v in over_vars_list])
                        field = (field / over_field).where(over_field != 0)
                return field

            # Prepare data arrays
            comp_da = _get_testable_field(
                self.composite, var, over_vars, matthews, suffix
            )
            counter_da = _get_testable_field(
                self.counterfactual, var, over_vars, matthews, suffix
            )

            # --- Robust level handling ---
            level_coarsening_flag = False
            if "level" in comp_da.dims:
                if isinstance(level, (int, slice)):
                    comp_da = comp_da.sel(level=level)
                    counter_da = counter_da.sel(level=level)
                elif level == "coarsen":
                    level_coarsening_flag = True

            if coarsening > 1:
                comp_da = coarsen(comp_da, xy=coarsening, coarsening_agg=coarsening_agg)
                counter_da = coarsen(
                    counter_da, xy=coarsening, coarsening_agg=coarsening_agg
                )

            if level_coarsening_flag:
                comp_da = comp_da.mean("level")
                counter_da = counter_da.mean("level")

            # The core Mann-Whitney U test function for a single pair of 1D arrays
            def u_test(x, y):
                x_clean = x[~np.isnan(x)]
                y_clean = y[~np.isnan(y)]
                if len(x_clean) < 5 or len(y_clean) < 5:
                    return np.nan
                _, p = mannwhitneyu(x_clean, y_clean, alternative="two-sided")
                return p

            # --- NEW: Simplified, sequential loop for verification ---

            # 1. Load the data into memory to make the loop faster
            print("Loading data into memory for sequential processing...")
            comp_da = comp_da.compute()
            counter_da = counter_da.compute()
            print("...Data loaded.")

            # 2. Create an empty container for the p-values
            p_values = xr.full_like(
                comp_da.isel(low_id=0, drop=True), np.nan, dtype=np.float64
            )

            # 3. Loop over every single grid point (this is the slow part)
            print(f"Processing {p_values.size} grid points sequentially...")
            for y_coord in p_values.y.values:
                for x_coord in p_values.x.values:
                    # Select the 1D arrays for this point
                    comp_slice = comp_da.sel(x=x_coord, y=y_coord).values
                    counter_slice = counter_da.sel(x=x_coord, y=y_coord).values

                    # Run the test
                    p_value = u_test(comp_slice, counter_slice)

                    # Store the result
                    p_values.loc[dict(x=x_coord, y=y_coord)] = p_value

            print("...computation complete.")

            # Create the significance mask
            significance_mask = p_values < 0.05
            print("...significance mask created.")

        # --- Plotting Setup ---
        if len(norms) == 2:
            norms += [norms[0]]
        if isinstance(norms[0], Number):
            norms = [
                Normalize(0, norms[0]),
                CenteredNorm(0, norms[1]),
                Normalize(0, norms[2]),
            ]

        if ax_comp is None and ax_signal is None and ax_counter is None:
            fig, (ax_comp, ax_signal, ax_counter) = plt.subplots(
                # 1, 3, figsize=(16.5 / 2.54, 7.5 / 2.54), constrained_layout=True
                1,
                3,
                figsize=(12 / 2.54, 5.5 / 2.54),
                layout="compressed",
            )
        elif ax_comp is None or ax_signal is None or ax_counter is None:
            raise ValueError("If any of the axes are provided, all must be provided.")
        else:
            fig = ax_comp.get_figure()
        cmaps = [
            (
                c
                if c != "snsPuGr"
                else sns.diverging_palette(
                    315, 145, s=100, l=85, as_cmap=True, center="dark"
                )
            )
            for c in cmaps
        ]

        print("getting fields")
        agg_dims = ["low_id", "level"]
        check_var = var[0] if isinstance(var, list) else "issr"
        for dim in agg_dims:
            if dim not in self.composite[check_var].dims:
                agg_dims.remove(dim)

        if min_low_count > 0 and coarsening == 1:
            composite = self.composite.where(
                (~(self.composite[check_var].isnull())).sum(agg_dims) >= min_low_count
            )

            counterfactual = self.counterfactual.where(
                (~(self.counterfactual[check_var].isnull())).sum(agg_dims)
                >= min_low_count
            )

            min_low_count = 0
        else:
            composite = self.composite
            counterfactual = self.counterfactual

        required_vars = all_vars_to_check + ["lat", "lon"]
        if kwargs.get("winds", True):
            required_vars += ["uwinds", "vwinds"]
        if kwargs.get("isobars", True):
            required_vars += ["sea_level_pressure"]

        composite = composite[required_vars]
        counterfactual = counterfactual[required_vars]

        print("fields loaded, moving onto plotting...")
        cbar_kwargs = kwargs.pop("cbar_kwargs", {})
        add_legend = kwargs.pop("legend", False)

        # --- Plotting Calls ---
        composite_plot(
            composite,
            ax_comp,
            level=level,
            var=var,
            over_vars=over_vars,
            coarsening=coarsening,
            coarsening_agg=coarsening_agg,
            norm=norms[0],
            composite_kwargs=dict(cmap=cmaps[0]),
            min_low_count=min_low_count,
            legend=False,
            sizebar=sizebar,
            cbar_kwargs=cbar_kwargs
            | dict(label=cbar_labels[0])
            | kwargs_comp.pop("cbar_kwargs", {}),
            **kwargs | kwargs_comp,
        )
        composite_plot(
            composite,
            ax_signal,
            level=level,
            var=var,
            over_vars=over_vars,
            counterfactual=counterfactual,
            norm=norms[1],
            composite_kwargs=dict(
                cmap=cmaps[1],
            ),
            coarsening=coarsening,
            coarsening_agg=coarsening_agg,
            min_low_count=min_low_count,
            legend=False,
            cbar_kwargs=cbar_kwargs
            | dict(label=cbar_labels[1])
            | kwargs_signal.pop("cbar_kwargs", {}),
            significance_mask=significance_mask,  # Pass the mask here
            **kwargs | kwargs_signal,
        )
        composite_plot(
            counterfactual,
            ax_counter,
            level=level,
            var=var,
            over_vars=over_vars,
            norm=norms[2],
            composite_kwargs=dict(cmap=cmaps[2]),
            coarsening=coarsening,
            coarsening_agg=coarsening_agg,
            min_low_count=min_low_count,
            legend=add_legend,
            cbar_kwargs=cbar_kwargs
            | dict(label=cbar_labels[2])
            | kwargs_coun.pop("cbar_kwargs", {}),
            **kwargs | kwargs_coun,
        )

        ax_comp.set_title("Composite")
        ax_signal.set_title("Signal")
        ax_counter.set_title("Counterfactual")

        labels = iter("abcdef")
        for ax in [ax_comp, ax_signal, ax_counter]:
            ax.set_title(f"({next(labels)})", loc="left")
        for ax in [ax_signal, ax_counter]:
            ax.tick_params(axis="y", labelleft=False)
            ax.set_ylabel("")

        return fig, (ax_comp, ax_signal, ax_counter)

    def single_plot(
        self,
        var,
        plot_type="composite",  # Options: "composite", "signal", "counterfactual"
        over_vars=None,
        level=2,
        coarsening=1,
        coarsening_agg="mean",
        cmap="viridis",
        norm=None,
        min_low_count=0,
        ax=None,
        sizebar=True,
        cbar_label=None,
        significance_test=False,  # NEW: Parameter to enable significance testing
        **kwargs,
    ):
        """
        Generates a single plot for the given variable.
        Now includes significance testing capability for the 'signal' plot type.
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(2, 3), constrained_layout=True)
        else:
            fig = ax.get_figure()

        if cmap == "snsPuGr":
            cmap = sns.diverging_palette(
                315, 145, s=100, l=85, as_cmap=True, center="dark"
            )

        # --- Significance Calculation ---
        # This logic is now included here to be used when needed.
        significance_mask = None
        if significance_test and plot_type == "signal":
            print(f"Performing significance test for var='{var}'...")

            matthews = False
            suffix = ""
            var_list = [var] if isinstance(var, str) else var
            over_vars_list = [over_vars] if isinstance(over_vars, str) else over_vars

            def _get_testable_field(
                ds, var_list, over_vars_list, matthews_flag, suffix_str
            ):
                # (This is the same helper function as before)
                if matthews_flag:
                    raise NotImplementedError(
                        "Significance test for MCC is not yet implemented."
                    )
                else:
                    field = sum([ds[v] for v in var_list])
                    if over_vars_list is not None:
                        over_field = sum([ds[v] for v in over_vars_list])
                        field = (field / over_field).where(over_field != 0)
                return field

            comp_da = _get_testable_field(
                self.composite, var_list, over_vars_list, matthews, suffix
            )
            counter_da = _get_testable_field(
                self.counterfactual, var_list, over_vars_list, matthews, suffix
            )

            # (The same robust level handling and sequential loop as before)
            level_coarsening_flag = False
            if "level" in comp_da.dims:
                if isinstance(level, (int, slice)):
                    comp_da = comp_da.sel(level=level)
                    counter_da = counter_da.sel(level=level)
                elif level == "coarsen":
                    level_coarsening_flag = True
            if coarsening > 1:
                comp_da = coarsen(comp_da, xy=coarsening, coarsening_agg=coarsening_agg)
                counter_da = coarsen(
                    counter_da, xy=coarsening, coarsening_agg=coarsening_agg
                )
            if level_coarsening_flag:
                comp_da = comp_da.mean("level")
                counter_da = counter_da.mean("level")

            def u_test(x, y):
                x_clean = x[~np.isnan(x)]
                y_clean = y[~np.isnan(y)]
                if len(x_clean) < 5 or len(y_clean) < 5:
                    return np.nan
                _, p = mannwhitneyu(x_clean, y_clean, alternative="two-sided")
                return p

            print("Loading data into memory for sequential processing...")
            comp_da = comp_da.compute()
            counter_da = counter_da.compute()
            print("...Data loaded.")
            p_values = xr.full_like(
                comp_da.isel(low_id=0, drop=True), np.nan, dtype=np.float64
            )
            print(f"Processing {p_values.size} grid points sequentially...")
            for y_coord in p_values.y.values:
                for x_coord in p_values.x.values:
                    comp_slice = comp_da.sel(x=x_coord, y=y_coord).values
                    counter_slice = counter_da.sel(x=x_coord, y=y_coord).values
                    p_value = u_test(comp_slice, counter_slice)
                    p_values.loc[dict(x=x_coord, y=y_coord)] = p_value

            significance_mask = p_values < 0.05
            print("...significance mask created.")

        # Determine the dataset to use
        if plot_type == "composite":
            dataset = self.composite
            title = "Composite"
        elif plot_type == "counterfactual":
            dataset = self.counterfactual
            title = "Counterfactual"
        else:  # plot_type == "signal"
            dataset = self.composite
            title = "Signal"

        # Plot the data
        composite_plot(
            dataset,
            ax=ax,
            level=level,
            var=var,
            over_vars=over_vars,
            coarsening=coarsening,
            coarsening_agg=coarsening_agg,
            norm=norm,
            composite_kwargs=dict(cmap=cmap),
            min_low_count=min_low_count,
            sizebar=sizebar,
            counterfactual=self.counterfactual if plot_type == "signal" else None,
            significance_mask=significance_mask,  # Pass the mask to the plotting function
            cbar_kwargs=dict(label=cbar_label) | kwargs.pop("cbar_kwargs", {}),
            **kwargs,
        )

        ax.set_title(title)
        return fig, ax

    def plot_two_levels(
        self,
        var,
        over_vars=None,
        coarsening=1,
        coarsening_agg="mean",
        min_low_count=1,
        share_cbars=False,
        sizebar=False,
        **kwargs,
    ):
        if share_cbars:
            if kwargs.get("norms") is None:
                raise ValueError(
                    "norms must be provided to plot only one set of colorbars."
                )

            fig, axes = plt.subplots(
                3,
                3,
                figsize=(12 / 2.54, 8.5 / 2.54),
                layout="compressed",
                height_ratios=[1, 1, 0.03],
            )

        else:
            fig, axes = plt.subplots(
                2,
                3,
                figsize=(12 / 2.54, 8.5 / 2.54),
                layout="compressed",
                height_ratios=[1, 1],
            )
        for ax in axes.flat[:6]:
            ax.sharex(axes[0, 0])
            ax.sharey(axes[0, 0])

        is_first = True
        for i, level in enumerate([5, 2]):
            self.plot(
                var,
                over_vars=over_vars,
                level=level,
                coarsening=coarsening,
                coarsening_agg=coarsening_agg,
                min_low_count=min_low_count,
                ax_comp=axes[i, 0],
                ax_signal=axes[i, 1],
                ax_counter=axes[i, 2],
                add_cbar=not share_cbars,
                sizebar=is_first and sizebar,
                legend=is_first,
                **kwargs,
            )
            is_first = False

        cbar_labels = kwargs.get("cbar_labels", [None, None, None])
        if share_cbars:
            for i, ax in enumerate(axes[1, :]):
                plt.colorbar(
                    ax.get_images()[0],
                    cax=axes[2, i],
                    label=cbar_labels[i] if cbar_labels[i] is not None else var,
                    orientation="horizontal",
                    location="bottom",
                )
                axes[2, i].grid(False)

        labels = iter("abcdef")
        for ax in axes[0, :]:
            ax.tick_params(axis="x", labelbottom=False)
            ax.set_xlabel("")
            ax.set_title(f"({next(labels)})", loc="left")
        for ax in axes[1, :]:
            ax.set_title("")
            ax.set_title(f"({next(labels)})", loc="left")
        for ax in axes[:, 1:].flat:
            ax.tick_params(axis="y", labelleft=False)
            ax.set_ylabel("")

        # put the ylabels on the left side. need to move these out to make room for geoaxes labels.
        axes[0, 0].set_ylabel(
            f"Mid-level (470 hPa)\nDistance from system centre (km)",
        )
        axes[1, 0].set_ylabel(
            f"High-level (260 hPa)\nDistance from system centre (km)",
        )

        return fig, axes

    def plot_signal_grid(self, plot_configs, figsize=(6.5, 5.0), main_title=""):
        """
        Generates a 2x3 grid of signal plots, each with different analysis parameters.

        Parameters:
            plot_configs (list): A list of 6 dictionaries. Each dictionary defines the
                                 parameters for one subplot (e.g., 'var', 'level',
                                 'coarsening', 'norm', 'cmap', 'title').
            figsize (tuple): The overall size of the figure.
            main_title (str): The suptitle for the entire figure.
        """
        if not isinstance(plot_configs, list) or len(plot_configs) != 6:
            raise ValueError(
                "plot_configs must be a list containing exactly 6 configuration dictionaries."
            )

        fig, axes = plt.subplots(
            2, 3, figsize=figsize, layout="compressed", sharex=False, sharey=True
        )
        fig.suptitle(main_title, fontsize=16)

        letters = "abcdef"

        for i, (ax, config) in enumerate(zip(axes.flatten(), plot_configs)):
            print(f"\n--- Plotting panel {i+1}/{len(plot_configs)} ---")

            # Extract parameters from the config dict, providing defaults
            var = config.get("var")
            title = config.get("title", f"Signal: {var}")
            norm = config.get("norm", CenteredNorm())
            cmap = config.get(
                "cmap",
                sns.diverging_palette(
                    315, 145, s=100, l=85, as_cmap=True, center="dark"
                ),
            )
            isobars = config.get("isobars", False)
            winds = config.get("winds", False)

            self.single_plot(
                ax=ax,
                plot_type="signal",
                significance_test=True,  # Always run the test for this plot
                var=var,
                over_vars=config.get("over_vars"),
                level=config.get("level", 2),
                coarsening=config.get("coarsening", 1),
                coarsening_agg=config.get("coarsening_agg", "mean"),
                norm=norm,
                cmap=cmap,
                cbar_label=config.get("cbar_label", f"{var} change"),
                # Disable elements that are shared or managed manually
                sizebar=False,
                label_axes=False,
                isobars=isobars,
                winds=winds,
            )

            ax.set_title(title)
            ax.set_title(f"({letters[i]})", loc="left")

        # --- Clean up shared axes ---
        for i, ax in enumerate(axes.flatten()):
            # X-axis labels only on the bottom row
            # if i < 3:
            #     ax.set_xlabel("")
            # else:
            # Everyone gets xlabels because of the colorbars
            ax.set_xlabel("Distance from system centre (km)")

            # Y-axis labels only on the left column
            if i % 3 != 0:
                ax.set_ylabel("")
            else:
                ax.set_ylabel("Distance from system centre (km)")

        # # Add a single sizebar to the first plot
        # from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

        # scalebar = AnchoredSizeBar(
        #     axes[0, 0].transData,
        #     1000,
        #     "1000 km",
        #     "lower right",
        #     pad=0.1,
        #     color="white",
        #     frameon=False,
        #     size_vertical=10,
        # )
        # axes[0, 0].add_artist(scalebar)

        return fig, axes

    def plot_some_lows(self, var, seed=22):
        fig, axes = plt.subplots(
            2, 2, figsize=(16.5 / 2.54, 16.5 / 2.54), layout="compressed"
        )
        generator = np.random.default_rng(seed)
        var_dims = list(self.composite[var].dims)
        var_dims.remove("low_id")
        big_ds = self.composite.where(
            self.composite[var].notnull().any(var_dims).compute(), drop=True
        )
        for i, ax in enumerate(axes.flat):
            plot_low(
                big_ds,
                generator.integers(0, big_ds.sizes["low_id"]),
                ax,
                level=2,
                var=var,
            )
            ax.set_title(f"Low {i}")
        return fig, axes

    def plot_time_available(self, var, as_pc_of_lows=False):
        fig, ax = plt.subplots(figsize=(16.5 / 2.54, 6 / 2.54), constrained_layout=True)
        var_dims = list(self.composite[var].dims)
        var_dims.remove("low_id")
        time_available = self.composite.time.where(
            self.composite[var].notnull().any(var_dims)
        ).values
        if not as_pc_of_lows:
            time_available = np.unique(time_available)
            years = [time_input_to_datetime(t).year for t in time_available]
            months = [time_input_to_datetime(t).month for t in time_available]

            _, _, _, h = ax.hist2d(
                years,
                months,
                bins=(np.arange(2017.5, 2024.5), np.arange(0.5, 13.5)),
                vmin=0,
                vmax=28 * 4,
                cmin=1,
            )
            plt.colorbar(h, label="Number of timesteps", extend="max")
        else:
            years = [time_input_to_datetime(t).year for t in time_available]
            months = [time_input_to_datetime(t).month for t in time_available]

            all_years = [
                time_input_to_datetime(t).year for t in self.composite.time.values
            ]
            all_months = [
                time_input_to_datetime(t).month for t in self.composite.time.values
            ]

            (
                counts,
                _,
                _,
            ) = np.histogram2d(
                all_years,
                all_months,
                bins=(np.arange(2017.5, 2023.5), np.arange(0.5, 12.5)),
            )
            withdata, X, Y = np.histogram2d(
                years, months, bins=(np.arange(2017.5, 2023.5), np.arange(0.5, 12.5))
            )
            h = ax.pcolormesh(
                X, Y, (withdata / counts).T, vmin=0, vmax=1, cmap="viridis"
            )
            plt.colorbar(h, label="Fraction of lows")

        # reverse the y-axis
        ax.invert_yaxis()

        ax.set_xlabel("Year")
        ax.set_ylabel("Month")
        return fig, ax

    def plot_mapped_agg(self, var):
        fig, ax = plt.subplots(
            constrained_layout=True, subplot_kw={"projection": ccrs.PlateCarree()}
        )
        data = self.composite[var].where(
            self.composite[var].notnull().any(["x", "y"]).compute(), drop=True
        )

        lat_axis = np.arange(-90, 91, 0.25)
        lon_axis = np.arange(-180, 181, 0.25)
        lon_grid, lat_grid = np.meshgrid(lon_axis, lat_axis)
        platecarreepoints = np.column_stack([lon_grid.ravel(), lat_grid.ravel()])
        lows = data.low_id.values

        mapped_data = xr.DataArray(
            dims=["low_id", "lat", "lon"],
            coords={
                "low_id": lows,
                "lon": lon_axis,
                "lat": lat_axis,
            },
        )
        for low in lows:
            proj = ccrs.Orthographic(
                self.composite.lon.sel(low_id=low).values.item(),
                self.composite.lat.sel(low_id=low).values.item(),
            )
            transformer = proj.transform_points(
                ccrs.PlateCarree(), *platecarreepoints.T
            )
            x = transformer[:, 0] / 1000
            y = transformer[:, 1] / 1000
            orthographic_coords_tofind = np.column_stack([x, y])

            values = data.sel(low_id=low).transpose("x", "y").values
            mapped_data.loc[low] = interpn(
                (data.x.values, data.y.values),
                values,
                orthographic_coords_tofind,
                method="linear",
                bounds_error=False,
            ).reshape(lat_axis.size, lon_axis.size)
        mapped_data.mean("low_id").plot.imshow(
            x="lon",
            y="lat",
            ax=ax,
            transform=ccrs.PlateCarree(),
            extent=[-180, 180, -90, 90],
        )
        ax.coastlines()
        return fig, ax
