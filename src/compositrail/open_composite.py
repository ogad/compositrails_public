from calendar import c
from hmac import new
from json import load
from re import L
import os
import xarray as xr
from compositrail.composite import datadir, standardize_data, IS_JASMIN
from scipy.ndimage import label
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from tqdm import tqdm, trange
from geopy.distance import distance

MAX_6H_SEPARATION_KM = 500

from scipy.ndimage import rotate
from concurrent.futures import ProcessPoolExecutor, as_completed


def open_single_composite(partial_filename="", partial=True, selection=None, dir=None):
    filedir = datadir / "output"
    if dir is not None:
        filedir = filedir / dir
    if partial:
        potentials = list(filedir.glob(f"Composites_{partial_filename}*.nc"))
    else:
        potentials = list(filedir.glob(f"{partial_filename}*.nc"))
    # potentials = list(filedir.glob(f"Composites_{partial_filename}*.nc"))
    if len(potentials) == 0:
        raise FileNotFoundError("No composite files found.")
    if len(potentials) > 1:
        print(
            f"Multiple files found. Select:"
            + "\n[q] to quit\n"
            + "\n".join([f"[{i}] {str(p)}" for i, p in enumerate(potentials)])
        )
        if selection is None:
            selection = input("Selection: ")
        else:
            print(f"Selection: {selection}")
        if selection == "q":
            return
        selection = int(selection)
    else:
        selection = 0
    return xr.load_dataset(potentials[selection])


def open_composite_3d(partial_filename="", selection=None):
    return open_single_composite(partial_filename, selection, "3d")


def open_composite_year(year, counterfactual=False):
    filedir = datadir / "output" / "3d"
    files = filedir.glob(
        f"Composites_{'Counterfactual_' if counterfactual else ''}{year}-*.nc"
    )
    files = sorted([str(f) for f in files])
    print(files)
    return xr.open_mfdataset(
        files, combine="nested", concat_dim="low_id", coords="minimal"
    )


def get_ocean_mask():

    if IS_JASMIN:
        ocean = xr.load_dataarray(
            "/badc/ecmwf-era5/data/invariants/ecmwf-era5_oper_an_sfc_200001010000.lsm.inv.nc"
        ).isel(
            time=0
        )  # 0 = ocean, 1 = land
    else:
        ocean = xr.load_dataarray(datadir / "landsea_ECMWF.nc").isel(
            time=0
        )  # 0 = ocean, 1 = land

    ocean = standardize_data(ocean, pad=True)
    ocean = ocean.where(label(ocean < 0.5)[0] == 1)
    ocean = ~ocean.isnull()
    ocean = ocean.astype(float)
    return ocean


ocean = get_ocean_mask()


def filter_ocean(composite: xr.Dataset, ocean: xr.DataArray = ocean):
    # Extract the lon/lat values for each low_id
    lons = composite.lon
    lats = composite.lat

    # Vectorized selection of the ocean mask for each lon/lat point
    ocean_mask = ocean.sel(lon=lons, lat=lats, method="nearest")

    # Create a boolean mask where ocean_mask is less than 0.5 (i.e., it's land)
    is_not_ocean = ocean_mask < 0.5

    # Drop low_id indices where is_not_ocean is True (i.e., it's land)
    return composite.drop_isel(low_id=np.where(is_not_ocean)[0])


def area_of_pixel(lat, grid_resolution=0.5):
    """
    Calculate the area of a pixel in km^2
    """
    import numpy as np

    # Earth radius in km
    R = 6371.0

    # Calculate the area of a pixel
    area = np.abs(
        (np.pi / 180)
        * R**2
        * grid_resolution
        * grid_resolution
        * np.cos(np.radians(lat))
    ) * np.abs((np.pi / 180) * grid_resolution)
    return area


def open_composite(counterfactual=False, rotated=False, prep=True, subdir=""):
    filedir = (
        datadir / "output" / "3d" if not rotated else datadir / "output" / "3d_rotated"
    )

    filedir = filedir / subdir
    files = filedir.glob(
        f"Composites_{'Counterfactual_' if counterfactual else ''}20*.nc"
    )
    files = sorted([str(f) for f in files])
    # print(files)

    ds = xr.open_mfdataset(
        files, combine="nested", concat_dim="low_id", parallel=True, engine="h5netcdf"
    )
    ds = ds.unify_chunks()
    # it opens into many small chunks. we want larger chunks along low_id, ideally split by month.
    # find all the indices where the month changes
    month_starts = np.where(np.diff(ds.time.dt.month.values) != 0)[0] + 1
    new_chunks = []
    last_index = 0
    i_month_start = 1
    for month_start in month_starts:
        if i_month_start % 3 == 0:
            new_chunks.append((month_start - last_index).item())
            last_index = month_start
        i_month_start += 1
    if last_index < len(ds.low_id):
        new_chunks.append((len(ds.low_id) - last_index).item())

    ds = ds.chunk({"low_id": tuple(new_chunks)})

    low_ids = (
        ds.time.dt.strftime("%Y%m%d%H%M")
        .str.cat(ds.lat.round(2).astype(str), ds.lon.round(2).astype(str), sep="_")
        .compute()
    )
    ds["low_id"] = low_ids

    ds.attrs["identifier"] = "composite" if not counterfactual else "counterfactual"
    if rotated:
        ds.attrs["identifier"] += "_rotated"

    if rotated:
        ds.y.attrs["direction"] = "along stormtrack"
        ds.x.attrs["direction"] = "perpendicular"

    if prep:
        ds = prep_composite(ds)

    ds["local_lat"] = ds.lat + ds.rel_lat
    ds["px_area"] = area_of_pixel(ds.local_lat)
    ds["flight_dist_kmperkm2_perhour"] = ds.flight_dist / ds.px_area

    ds["segment_length_kmperkm2"] = (
        ds.segment_length.sum("level", min_count=1) / ds.px_area / 1000
    )

    ds["trf_net_kW"] = (ds.trf_net * 1000).sum("level", min_count=1)
    ds["trf_lw_kW"] = (ds.trf_lw * 1000).sum("level", min_count=1)
    ds["trf_sw_kW"] = (ds.trf_sw * 1000).sum("level", min_count=1)
    ds["trf_net_kW"] = ds.trf_net_kW.where(ds.trf_net_kW != 0)

    ds["trf_lw_kW"] = ds.trf_lw_kW.where(ds.trf_net_kW.notnull())
    ds["trf_sw_kW"] = ds.trf_sw_kW.where(ds.trf_net_kW.notnull())

    ds["total_seg_length"] = ds.segment_length.sum("level", min_count=1)
    ds["total_seg_length"] = ds.total_seg_length.where(ds.total_seg_length != 0)

    return ds


def prep_composite(composite, load_filter_cache=True, rhi_filter=True):
    if composite.attrs.get("prepped", False):
        return composite

    # OD 2025-02-18: don't filter the ocean.
    # composite = filter_ocean(composite)
    det_var = (
        "sea_level_pressure"
        if composite.pressures_for_detection.isnull().all()
        else "pressures_for_detection"
    )

    # OD 2025-02-18: don't filter based on depth: only > 5deg apart anyway
    # composite = composite.where(
    #     composite[det_var].min(["x", "y"]).compute() < 990e2, drop=True
    # )
    # composite = composite.where(
    #     composite[det_var]
    #     .sel(x=0, y=0, method="nearest")
    #     .drop_vars(["x", "y"])
    #     .compute()
    #     < 990e2,
    #     drop=True,
    # )

    if "iagos_rhi" in composite:
        # remove the edge pixels from iagos_rhi
        # dont do this! it fucks up the chunking.
        # composite["iagos_rhi"] = composite.iagos_rhi.isel(
        #     x=slice(1, -1), y=slice(1, -1)
        # )
        composite["iagos_rhi"] = composite.iagos_rhi.where(
            ~(
                composite.x.isin([composite.x.min(), composite.x.max()])
                | composite.y.isin([composite.y.min(), composite.y.max()])
            )
        )

    if "rhi" in composite:
        # if rhi_filter: # OD 2025-02-18: don't filter RHI - is manually calculated in era5
        #     composite["rhi"] = composite.rhi.where(composite.rhi < 273.15 - 23.0)
        composite["rhi_teoh"] = composite.rhi / 0.9779
        composite["rhi_teoh"] = composite.rhi_teoh.where(
            composite.rhi_teoh <= 1.0, np.minimum(composite.rhi_teoh**1.776, 1.65)
        )

        composite["issr"] = (composite.rhi > 1.0).where(composite.rhi.notnull())
        composite["issr_teoh"] = (composite.rhi_teoh > 1.0).where(
            composite.rhi_teoh.notnull()
        )
        composite["issr_90pc"] = (composite.rhi > 0.9).where(composite.rhi.notnull())

        composite["iagos_issr"] = (composite.iagos_rhi > 1.0).where(
            composite.iagos_rhi.notnull()
        )

        for suffix in ["", "_teoh", "_90pc"]:
            composite["tp" + suffix] = (
                composite.iagos_issr.astype(bool)
                & composite["issr" + suffix].astype(bool)
            ).where(
                composite.iagos_issr.notnull() & composite["issr" + suffix].notnull()
            )
            composite["fp" + suffix] = (
                ~composite.iagos_issr.astype(bool)
                & composite["issr" + suffix].astype(bool)
            ).where(
                composite.iagos_issr.notnull() & composite["issr" + suffix].notnull()
            )
            composite["tn" + suffix] = (
                ~composite.iagos_issr.astype(bool)
                & ~composite["issr" + suffix].astype(bool)
            ).where(
                composite.iagos_issr.notnull() & composite["issr" + suffix].notnull()
            )
            composite["fn" + suffix] = (
                composite.iagos_issr.astype(bool)
                & ~composite["issr" + suffix].astype(bool)
            ).where(
                composite.iagos_issr.notnull() & composite["issr" + suffix].notnull()
            )

    # filter out lows within 100km of each other in the same timestep
    composite["depth"] = composite[det_var].sel(x=0, y=0, method="nearest")

    # OD 2025-02-18: don't filter out close lows - we aren't joining to tracks any more
    # n_at_t = composite.time.groupby(composite.time).count().compute()
    # multi_times = n_at_t.where(n_at_t > 1, drop=True).time

    # if load_filter_cache:
    #     try:
    #         lows_to_keep = np.loadtxt(
    #             Path.home()
    #             / f"data/output/lows_to_keep{composite.attrs['identifier']}.txt",
    #             dtype=str,
    #         )
    #         composite = composite.where(composite.low_id.isin(lows_to_keep), drop=True)
    #         return composite
    #     except FileNotFoundError:
    #         pass

    # filter_out = []
    # for time in tqdm(multi_times, desc="Filtering out close lows"):
    #     comp_at_t = composite.where(composite.time == time, drop=True)
    #     lows_at_t = comp_at_t.low_id
    #     # Your coordinates in degrees (lat, lon)
    #     depths = comp_at_t.depth.values
    #     coords = np.vstack((comp_at_t.lat.values, comp_at_t.lon.values)).T

    #     # Build the cKDTree for efficient nearest neighbor search
    #     tree = cKDTree(coords)

    #     # Query for neighbors within 5 degrees
    #     neighbors = tree.query_ball_tree(tree, r=5)

    #     # Create a mask to filter out points that are too close
    #     # We'll keep the first point of each group and remove the rest
    #     to_remove = np.full(len(coords), False)

    #     for group in neighbors:
    #         if len(group) > 1:
    #             # Mark all but the first point in the group for removal
    #             # remove all but the deepest low
    #             group_to_remove = np.arange(len(group)) != np.argmin(depths[group])
    #             to_remove[group] = group_to_remove

    #         else:
    #             continue

    #     if to_remove.any():
    #         filter_out += lows_at_t[to_remove].values.tolist()
    #     # Now filter the composite dataset to remove the close points
    # composite = composite.drop_sel(low_id=filter_out)

    # if load_filter_cache:
    #     lows_to_keep = composite.low_id.values
    #     np.savetxt(
    #         Path.home()
    #         / f"data/output/lows_to_keep{composite.attrs['identifier']}.txt",
    #         lows_to_keep,
    #         fmt="%s",
    #     )

    if "level" in composite[det_var].dims:
        composite[det_var] = composite[det_var].sel(level=0)
    composite = composite.where(
        (composite.depth - composite[det_var].mean(["x", "y"]) < -1500).compute(),
        drop=True,
    )

    for field in [
        "segment_length",
        "trf_lw",
        "trf_sw",
        "trf_net",
    ]:
        composite[field] = composite[field].where(
            (composite.time.dt.year == 2019).compute()
        )
        # fillna with 0 at low_id values where composite[field].notnull().any(['x','y','level']), EXCEPT for the edge pixels (x=0, y=0, x=-1, y=-1)

        mask_out = (
            ~((composite[field].fillna(0) != 0).any(["x", "y", "level"]))
            | composite.x.isin([composite.x.min(), composite.x.max()])
            | composite.y.isin([composite.y.min(), composite.y.max()])
        ).compute()

        composite[field] = composite[field].fillna(0).where(~mask_out, np.nan)

    composite.attrs["prepped"] = True
    return composite


def look_for_low(comp, at_time, near_lat, near_lon, max_radius=MAX_6H_SEPARATION_KM):
    comp_at_time = comp.low_id.where(
        comp.time == at_time,
        drop=True,
    )
    if len(comp_at_time) == 0:
        return None

    lats = comp.lat.sel(low_id=comp_at_time).values
    lons = comp.lon.sel(low_id=comp_at_time).values

    dists = [
        distance((near_lat, near_lon), (lat_i, lon_i)).km
        for lat_i, lon_i in zip(lats, lons)
    ]
    idx = np.argmin(dists)
    candidate = comp_at_time.isel(low_id=idx).values
    dist = dists[idx]
    if dist > max_radius:
        return None

    return candidate.item()


def find_adjacent_lows(comp):
    next_low = []
    for i_low in trange(comp.sizes["low_id"]):
        potential_next = look_for_low(
            comp,
            comp.time.isel(low_id=i_low).values + np.timedelta64(6, "h"),
            comp.lat.isel(low_id=i_low).values,
            comp.lon.isel(low_id=i_low).values,
        )
        if potential_next is not None:
            next_low.append(potential_next)
        else:
            next_low.append(None)

    return ("low_id", next_low)


def angle_between(comp, low_id_1, low_id_2):
    lat1 = np.full_like(low_id_1, np.nan, dtype=float)
    lon1 = np.full_like(low_id_1, np.nan, dtype=float)
    lat2 = np.full_like(low_id_2, np.nan, dtype=float)
    lon2 = np.full_like(low_id_2, np.nan, dtype=float)

    low_id_1_mask = np.isin(low_id_1, comp.low_id)
    low_id_2_mask = np.isin(low_id_2, comp.low_id)
    mask = low_id_1_mask & low_id_2_mask

    lat1[mask] = np.deg2rad(comp.sel(low_id=low_id_1[mask]).lat.values)
    lon1[mask] = np.deg2rad(comp.sel(low_id=low_id_1[mask]).lon.values)
    lat2[mask] = np.deg2rad(comp.sel(low_id=low_id_2[mask]).lat.values)
    lon2[mask] = np.deg2rad(comp.sel(low_id=low_id_2[mask]).lon.values)

    angles = np.arctan2(
        np.sin(lon2 - lon1) * np.cos(lat2),
        np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(lon2 - lon1),
    )

    return np.rad2deg(angles)


def rotate_slice(args):
    data_slice, angle, order = args
    rotated = rotate(
        data_slice,
        angle,
        reshape=False,
        mode="constant",
        cval=np.nan,
        order=order,
    )
    return rotated


def parallel_rotate(data, angles, order):
    with ProcessPoolExecutor(max_workers=16) as executor:
        futures = [
            executor.submit(rotate_slice, (data_slice, angle, order))
            for data_slice, angle in zip(data, angles)
        ]
        result = np.array(
            [fut.result() for fut in tqdm(as_completed(futures), total=len(futures))]
        )
    return result


def add_angle(comp):
    comp["next_low_id"] = find_adjacent_lows(comp)

    singlets = comp.next_low_id.isnull() & ~(comp.low_id.isin(comp.next_low_id))
    comp = comp.drop_isel(low_id=np.where(singlets)[0])

    comp["angle"] = (
        "low_id",
        angle_between(comp, comp.low_id.values, comp.next_low_id.values),
    )

    prior_low_id = [
        (
            comp.low_id.isel(low_id=np.where(comp.next_low_id == nlow)[0]).values[0]
            if np.isin(nlow, comp.next_low_id)
            else np.nan
        )
        for nlow in comp.low_id.values
    ]
    prior_angle = angle_between(comp, np.array(prior_low_id), comp.low_id.values)
    comp["angle"] = ("low_id", np.nanmean([comp.angle.values, prior_angle], axis=0))

    return comp


def detect_stormtracks_and_align(comp):
    comp = comp.transpose("low_id", "x", "y", "level")
    for data_var in tqdm(comp.data_vars):
        if "x" not in comp[data_var].dims:
            continue

        data = comp[data_var].values
        angles = comp.angle.values

        if data_var in [
            "iagos_rhi",
            "new_contrail_length",
            "total_contrail_length",
            "observable",
            "too_narrow",
            "too_optically_thin",
            "trf_lw",
            "trf_sw",
            "trf_net",
        ]:
            order = 0
        else:
            order = 1

        rotated_data = parallel_rotate(data, angles, order)

        comp[data_var].values = rotated_data

    vel_mag = (comp.uwinds**2 + comp.vwinds**2) ** 0.5
    vel_ang = np.arctan2(comp.vwinds, comp.uwinds)
    vel_ang += np.deg2rad(comp.angle)
    comp["uwinds"] = vel_mag * np.cos(vel_ang)
    comp["vwinds"] = vel_mag * np.sin(vel_ang)

    return comp
