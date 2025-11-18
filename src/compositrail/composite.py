# %%
from datetime import timedelta
import os
from re import L
from typing import Iterable
from pyproj import CRS, Transformer
from tqdm import tqdm
from pathlib import Path
from csat2.ECMWF.ECMWF import ERA5Data
from matplotlib.colors import LogNorm, Normalize
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import seaborn as sns
import logging
from shapely.geometry import Polygon, Point

from compositrail.cocip import CoCiPSummaryGridData
from .detections import ContrailDetections
from .data import (
    HighLevelWinds,
    IceSupersaturationData,
    time_input_to_datetime,
    ERA5EnsembleRHi,
)
from .geo import (
    get_vorticity,
    standardize_data,
    symmetrize_lon,
    EARTH_RADIUS,
    REGION,
    UNROTATED_FOOTPRINT_SIZE,
)
from .physics import svp_ice
import xarray as xr
from scipy.ndimage import minimum_filter
from scipy.ndimage import rotate, map_coordinates
from scipy.interpolate import griddata

datadir = Path.home() / "data"

from scipy.ndimage import label


IS_JASMIN = (
    "ic.ac.uk" not in os.environ.get("HOSTNAME", "")
    and os.environ.get("HOST", "") != "IC-Y2WQVRXV7W"
)


def construct_dataset(from_das: xr.DataArray | list[xr.DataArray] | dict, **coords):
    if isinstance(from_das, xr.DataArray):
        from_das = [from_das]

    if isinstance(from_das, list):
        from_das = dict(range(len(from_das), zip(from_das)))

    # das = {name: da for name, da in from_das.items()}
    from_das = {name: da for name, da in from_das.items() if da is not None}
    return xr.Dataset(from_das).sel(**coords)


def identify_extrema(dataarray: xr.DataArray, **kwargs):
    kwargs = {"size": 40, "mode": "wrap"} | kwargs
    extrema = dataarray == minimum_filter(dataarray, **kwargs)
    ext_lats = xr.where(extrema, dataarray.lat, np.nan).values.reshape(-1)
    ext_lats = ext_lats[~np.isnan(ext_lats)]
    ext_lons = xr.where(extrema, dataarray.lon, np.nan).values.reshape(-1)
    ext_lons = ext_lons[~np.isnan(ext_lons)]

    return ext_lons, ext_lats


def in_region(lat, lon, region=REGION):
    if (
        lat < min(region["lat"])
        or lat > max(region["lat"])
        or lon < min(region["lon"])
        or lon > max(region["lon"])
    ):
        return False
    return True


def load_data_at_time(
    time,
    ensemble=True,
    winds=True,
    cocip_data=True,
    detections=True,
    detect_lows_offset=timedelta(0),
    jasmin=False,
):
    """Load all the data needed for a composite at a given time.

    All composites include Mean Sea Level Pressure, Ice Supersaturation and
    temperature. ERA5 pressure, temperature, and relative humidity must be pre-
    downloaded. Optionally, they can include ensemble data, wind data, and
    CoCiP data.

    Args:
        time (str): The time to load data for. Requires ERA5
        ensemble (bool, optional): Whether to load ensemble data.
            Requires data store in ~/data/ERA5Ensemble. Defaults to True.
        winds (bool, optional): Whether to load wind data. Requires ERA5 uwinds
            and vwinds. Defaults to True.
        cocip_data (bool, optional): Whether to load CoCiP data. Defaults to True.

    Returns:
        tuple: A tuple of xarray.DataArray objects."""

    if jasmin:
        return load_data_at_time_jasmin(
            time,
            ensemble=ensemble,
            winds=winds,
            cocip_data=cocip_data,
            detections=detections,
            detect_lows_offset=detect_lows_offset,
        )

    time = time_input_to_datetime(time)

    pressures = ERA5Data("Mean_sea_level_pressure", "surf", "0.25grid").get_data_time(
        time
    )
    pressures = standardize_data(pressures)

    rhis = IceSupersaturationData().get_data_time(
        time=time
    )  # Old infrastructure! not using the rhi relationships... need to use jasmin
    raise Exception(
        "Old infrastructure! not using the rhi relationships... need to use jasmin"
    )
    rhis = standardize_data(rhis)

    temperatures = ERA5Data("Temperature", "250hPa", "0.25grid").get_data_time(time)

    if ensemble:
        ens_issr_fraction = ERA5EnsembleRHi().get_issr_fraction_time(
            time=time,
            interp_like=pressures,  # pass the interp_like s.t. interpolated before thresholding.
        )
    else:
        ens_issr_fraction = None

    if winds:
        uwinds, vwinds = HighLevelWinds().get_data_time(time=time)
        uwinds, vwinds = standardize_data(uwinds, vwinds)

        vorticities = get_vorticity(uwinds, vwinds)
    else:
        uwinds, vwinds, vorticities = None, None, None

    if cocip_data:
        flight_dist = CoCiPSummaryGridData("total_flight_dist").get_data_time(
            time + timedelta(hours=1)
        )  # Use the hour after (as the data is for the previous hour)
        flight_dist = standardize_data(flight_dist, pad=True)
        flight_dist = (
            flight_dist.interp_like(pressures) / 4
        )  # Moving from 0.5 to 0.25 grid, so 1/4 the distance attributed to each grid cell.
        flight_dist["time"] = time

        new_contrail_length = CoCiPSummaryGridData("new_contrail_length").get_data_time(
            time + timedelta(hours=1)
        )  # Use the hour after (as the data is for the previous hour)
        new_contrail_length = standardize_data(new_contrail_length, pad=True)
        new_contrail_length = (
            new_contrail_length.interp_like(pressures) / 4
        )  # Moving from 0.5 to 0.25 grid, so 1/4 the distance attributed to each grid cell.
        new_contrail_length["time"] = time

        total_contrail_length = CoCiPSummaryGridData(
            "total_contrail_length"
        ).get_data_time(
            time + timedelta(hours=1)
        )  # Use the hour after (as the data is for the previous hour)
        total_contrail_length = standardize_data(total_contrail_length, pad=True)
        total_contrail_length = (
            total_contrail_length.interp_like(pressures) / 4
        )  # Moving from 0.5 to 0.25 grid, so 1/4 the distance attributed to each grid cell.
        total_contrail_length["time"] = time

        rf_lw = CoCiPSummaryGridData("rf_lw").get_data_time(
            time + timedelta(hours=1)
        )  # Use the hour after (as the data is for the previous hour)
        rf_lw = standardize_data(rf_lw, pad=True)
        rf_lw = rf_lw.interp_like(pressures)
        rf_lw["time"] = time

        rf_net = CoCiPSummaryGridData("rf_net").get_data_time(
            time + timedelta(hours=1)
        )  # Use the hour after (as the data is for the previous hour)
        rf_net = standardize_data(rf_net, pad=True)
        rf_net = rf_net.interp_like(pressures)
        rf_net["time"] = time

        cc_natural_cirrus = CoCiPSummaryGridData("cc_natural_cirrus").get_data_time(
            time + timedelta(hours=1)
        )  # Use the hour after (as the data is for the previous hour)
        cc_natural_cirrus = standardize_data(cc_natural_cirrus, pad=True)
        cc_natural_cirrus = cc_natural_cirrus.interp_like(pressures)
        cc_natural_cirrus["time"] = time
        cc_natural_cirrus = cc_natural_cirrus.astype(float)
    else:
        (
            flight_dist,
            new_contrail_length,
            total_contrail_length,
            rf_lw,
            rf_net,
            cc_natural_cirrus,
        ) = (
            None,
            None,
            None,
            None,
            None,
            None,
        )

    if detections:
        try:
            detections_data = ContrailDetections().get_data_time(time)
            detections_data = standardize_data(detections_data, regrid=True)

        except FileNotFoundError:
            logging.warning(f"No detections found for {time}")
            detections_data = xr.ones_like(pressures) * np.nan
    else:
        detections_data = None

    if detect_lows_offset != timedelta(0):
        pressures_for_detection = (
            ERA5Data("Mean_sea_level_pressure", "surf", "0.25grid")
            .get_data_time(time + detect_lows_offset)
            .squeeze(drop=True)
        )
        pressures_for_detection = standardize_data(pressures_for_detection)
    else:
        pressures_for_detection = None

    ds = xr.Dataset()
    ds["sea_level_pressure"] = pressures
    ds["pressure"] = None
    ds["pressures_for_detection"] = pressures_for_detection
    ds["rhi"] = rhis
    ds["temperature"] = temperatures
    ds["ens_issr_fraction"] = ens_issr_fraction
    ds["uwinds"] = uwinds
    ds["vwinds"] = vwinds
    ds["vorticities"] = vorticities
    ds["flight_dist"] = flight_dist
    ds["new_contrail_length"] = new_contrail_length
    ds["total_contrail_length"] = total_contrail_length
    ds["rf_lw"] = rf_lw
    ds["rf_net"] = rf_net
    ds["cc_natural_cirrus"] = cc_natural_cirrus
    ds["detections"] = detections_data

    return ds


var_abbreviation = {
    "Temperature": "t",
    "Mean_sea_level_pressure": "msl",
    "U-wind-component": "u",
    "V-wind-component": "v",
    "Specific_humidity": "q",
    "Geopotential": "z",
    "Vorticity": "vo",
    "Logarithm_of_surface_pressure": "lnsp",
    "Ozone_mass_mixing_ratio": "o3",
    "10_metre_u_wind_component": "u10",
    "10_metre_v_wind_component": "v10",
    "2_metre_temperature": "t2m",
    "2_metre_dewpoint_temperature": "d2m",
    "Convective_available_potential_energy": "cape",
    "Mean_sea_level_pressure": "msl",
    "Sea_ice_area_fraction": "siconc",
    "Sea_surface_temperature": "sst",
    "Skin_temperature": "skt",
    "Snow_depth": "sd",
    "Total_cloud_cover": "tcc",
    "Total_column_water_vapour": "tcwv",
}


def load_era5_jasmin(variable, time, surface_var=False):
    time = time_input_to_datetime(time)

    if variable in var_abbreviation:
        variable_abbreved = var_abbreviation[variable]
    else:
        variable_abbreved = variable

    filepath = Path("/badc/ecmwf-era5/data/oper/")
    filepath /= "an_sfc" if surface_var else "an_ml"
    filepath /= time.strftime("%Y/%m/%d")
    filepath /= f"ecmwf-era5_oper_{'an_sfc' if surface_var else 'an_ml'}_{time.strftime('%Y%m%d%H%M')}.{variable_abbreved}.nc"
    data = xr.open_dataset(filepath)[variable_abbreved]
    data = standardize_data(data)

    # FIXME: this leaves NaNs in the data
    data = data.sel(lat=slice(80, 10), lon=slice(-110, 10))

    if "level" in data.dims:
        data = data.sel(level=slice(70, 100))

    return data


def remap_to_pressure_levels(ds, pressure_levels):
    from scipy.interpolate import interp1d

    # Define pressure levels of interest
    pressure_levels = xr.DataArray(
        pressure_levels,  # pressure levels in hPa
        dims="plev",
        coords={"plev": pressure_levels},
        attrs={"units": "hPa"},
    )

    # interpolation function
    def interpolate_var_to_pressure(data_var, pressure, pressure_levels):
        """
        Interpolates a data variable to the specified pressure levels.

        Parameters:
        - data_var: xarray.DataArray, the variable to interpolate.
        - pressure: xarray.DataArray, pressure values corresponding to the levels.
        - pressure_levels: xarray.DataArray, target pressure levels for interpolation.

        Returns:
        - Interpolated xarray.DataArray
        """
        f = interp1d(
            pressure, data_var, axis=0, bounds_error=False, fill_value="extrapolate"
        )
        return f(pressure_levels)

    interpolated_data_vars = {}

    for var_name, da in ds.data_vars.items():
        if "level" in da.dims:
            interpolated_da = xr.apply_ufunc(
                interpolate_var_to_pressure,
                da,
                ds["pressure"],
                pressure_levels,
                input_core_dims=[["level"], ["level"], ["plev"]],
                output_core_dims=[["plev"]],
                vectorize=True,
                output_dtypes=[da.dtype],
            )
            # Assign new coordinates for pressure levels
            interpolated_da = interpolated_da.assign_coords({"plev": pressure_levels})
            interpolated_data_vars[var_name] = interpolated_da
        else:
            # Keep variables that don't depend on level as they are
            interpolated_data_vars[var_name] = da

    # Create a new dataset with the interpolated variables
    interpolated_ds = xr.Dataset(
        interpolated_data_vars, coords={"plev": pressure_levels}
    )

    return interpolated_ds


def get_pressures_at_altitude(time):
    lnsp = load_era5_jasmin("Logarithm_of_surface_pressure", time, surface_var=False)
    model_level_parameters = np.loadtxt(
        Path.home() / "era5_model-level_parameters.csv", delimiter=","
    )
    levels = model_level_parameters[1:, 0].astype(int)
    a = model_level_parameters[:, 1]
    b = model_level_parameters[:, 2]
    p_half = a + b * np.exp(np.expand_dims(lnsp.values.squeeze(), axis=2))
    # squeeze away dim 0 (time), add dim -1 (level) at end so broadcastable
    p_half = np.transpose(p_half, (2, 0, 1))  # (level, lat, lon)
    pressures_at_altitude = (p_half[1:] + p_half[:-1]) / 2
    pressures_at_altitude = xr.DataArray(
        pressures_at_altitude,
        dims=("level", "lat", "lon"),
        coords={"level": levels, "lat": lnsp.lat, "lon": lnsp.lon},
    )
    return pressures_at_altitude


def load_data_at_time_jasmin(
    time,
    ensemble=True,
    winds=True,
    cocip_data=True,
    detections=True,
    detect_lows_offset=timedelta(0),
):
    """Load all the data needed for a composite at a given time.

    All composites include Mean Sea Level Pressure, Ice Supersaturation and
    temperature. ERA5 pressure, temperature, and relative humidity must be pre-
    downloaded. Optionally, they can include ensemble data, wind data, and
    CoCiP data.

    Args:
        time (str): The time to load data for. Requires ERA5
        ensemble (bool, optional): Whether to load ensemble data.
            Requires data store in ~/data/ERA5Ensemble. Defaults to True.
        winds (bool, optional): Whether to load wind data. Requires ERA5 uwinds
            and vwinds. Defaults to True.
        cocip_data (bool, optional): Whether to load CoCiP data. Defaults to True.

    Returns:
        tuple: A tuple of xarray.DataArray objects."""

    time = time_input_to_datetime(time)

    ds = xr.Dataset()

    ds["sea_level_pressure"] = load_era5_jasmin(
        "Mean_sea_level_pressure", time, surface_var=True
    )
    ds["specific_humidity"] = load_era5_jasmin(
        "Specific_humidity", time, surface_var=False
    )
    ds["temperature"] = load_era5_jasmin("Temperature", time, surface_var=False)

    ds["pressure"] = get_pressures_at_altitude(time)

    if ensemble:
        logging.warn("Jasmin does not have ensemble data.")
        ds["ens_issr_fraction"] = None
    else:
        ds["ens_issr_fraction"] = None

    if winds:
        ds["uwinds"] = load_era5_jasmin("U-wind-component", time, surface_var=False)
        ds["vwinds"] = load_era5_jasmin("V-wind-component", time, surface_var=False)
        ds["vorticities"] = load_era5_jasmin("Vorticity", time, surface_var=False)
    else:
        ds["uwinds"] = None
        ds["vwinds"] = None
        ds["vorticities"] = None

    if detect_lows_offset != timedelta(0):
        ds["pressures_for_detection"] = load_era5_jasmin(
            "Mean_sea_level_pressure", time + detect_lows_offset, surface_var=True
        ).squeeze(drop=True)
    else:
        ds["pressures_for_detection"] = None

    # interpolate onto pressure levels.
    # ds = remap_to_pressure_levels(ds, np.array([200, 250, 300, 350, 400, 450]) * 100)
    ds = ds.isel(level=slice(None, None, 5))

    svps = svp_ice(ds.temperature)  # TODO: too slow
    vap_pressure = ds.pressure / (
        1 - 0.622 + 0.622 / ds.specific_humidity
    )  # TODO: too slow
    ds["rhi"] = vap_pressure / svps
    del svps, vap_pressure

    if cocip_data:
        logging.warn("Jasmin does not have CoCiP data.")
        (
            ds["flight_dist"],
            ds["new_contrail_length"],
            ds["total_contrail_length"],
            ds["rf_lw"],
            ds["rf_net"],
            ds["cc_natural_cirrus"],
        ) = (
            None,
            None,
            None,
            None,
            None,
            None,
        )
    else:
        (
            ds["flight_dist"],
            ds["new_contrail_length"],
            ds["total_contrail_length"],
            ds["rf_lw"],
            ds["rf_net"],
            ds["cc_natural_cirrus"],
        ) = (
            None,
            None,
            None,
            None,
            None,
            None,
        )

    if detections:
        logging.warn("Jasmin does not have detections.")
        ds["detections"] = None
    else:
        ds["detections"] = None

    return ds


def composite_time(
    time,
    footprint_size,
    rotate_in_wind,
    projection,
    make_gif=False,
    **kwargs,
):
    kwargs = {"jasmin": IS_JASMIN} | kwargs
    # Load data
    try:
        ds_in = load_data_at_time(time, **kwargs)
    except FileNotFoundError:
        logging.warning(f"No data found for {time}")
        return []
    except ValueError as e:
        logging.warning(f"Failed to load data at {time}: {e}")
        return []

    # Identify extrema

    if not ds_in.pressures_for_detection.isnull().all():
        pressures_for_detection = ds_in.pressures_for_detection
    elif "sea_level_pressure" in ds_in:
        pressures_for_detection = ds_in.sea_level_pressure
    else:
        pressures_for_detection = ds_in.pressure
    ext_lons, ext_lats = identify_extrema(pressures_for_detection, size=footprint_size)

    # Set up coordinate systems
    latlon_coords = CRS("EPSG:4326")

    x_new = np.arange(
        -UNROTATED_FOOTPRINT_SIZE, UNROTATED_FOOTPRINT_SIZE + 1, 25, "float64"
    )
    y_new = np.arange(
        -UNROTATED_FOOTPRINT_SIZE, UNROTATED_FOOTPRINT_SIZE + 1, 25, "float64"
    )
    x_new_mesh, y_new_mesh = np.meshgrid(x_new, y_new)

    datasets = []
    # Loop over extrema in region
    for lon, lat in zip(ext_lons.tolist(), ext_lats.tolist()):
        if not in_region(lat, lon):
            continue

        # Transform to a low-centred orthographic projection
        orthographic = CRS.from_proj4(
            f"+proj=ortho +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=km"
        )
        transformer = Transformer.from_crs(latlon_coords, orthographic)

        lat_grid_new, lon_grid_new = transformer.transform(
            x_new_mesh.flatten(),
            y_new_mesh.flatten(),
            direction="INVERSE",
        )
        # lon_grid_new = lon_grid_new - 360 * (lon_grid_new // 360)
        lat_grid_new = lat_grid_new.reshape(x_new_mesh.shape)
        lon_grid_new = lon_grid_new.reshape(x_new_mesh.shape)

        untransformed_region = [
            lon_grid_new.min() - 0.5,
            lon_grid_new.max() + 0.5,
            lat_grid_new.max() + 0.5,
            lat_grid_new.min() - 0.5,
        ]

        ds = construct_dataset(
            {
                "sea_level_pressure": ds_in.sea_level_pressure,
                "pressure": ds_in.pressure,
                "pressures_for_detection": ds_in.pressures_for_detection,
                "rhi": ds_in.rhi,
                "issr": ds_in.rhi > 1,
                "temperature": ds_in.temperature,
                "ens_issr_fraction": ds_in.ens_issr_fraction,
                "uwinds": ds_in.uwinds,
                "vwinds": ds_in.vwinds,
                "vorticities": ds_in.vorticities,
                "flight_dist": ds_in.flight_dist,
                "new_contrail_length": ds_in.new_contrail_length,
                "total_contrail_length": ds_in.total_contrail_length,
                "rf_lw": ds_in.rf_lw,
                "rf_net": ds_in.rf_net,
                "cc_natural_cirrus": ds_in.cc_natural_cirrus,
                "detections": ds_in.detections,
            },
            lon=slice(*untransformed_region[:2]),
            lat=slice(*untransformed_region[2:]),
        )
        ds = ds.expand_dims("low_id")
        ds["lon0"] = ("low_id", [lon])
        ds["lat0"] = ("low_id", [lat])
        ds["time"] = ("low_id", [np.datetime64(time, "ns")])

        # ds = ds.transpose("low_id", "lat", "lon", ...)  # make sure lat then lon
        # ds = ds.isel(lat=slice(None, None, -1))  # flip latitudes

        lon_mesh, lat_mesh = np.meshgrid(ds.lon, ds.lat)

        # Flatten the lat-lon grid for transformation
        lon_flat = lon_mesh.flatten()
        lat_flat = lat_mesh.flatten()

        # Transform lat-lon coordinates to x-y coordinates
        if projection == "orthographic":
            x_coords, y_coords = transformer.transform(lat_flat, lon_flat)
        elif projection == "plate_carree_expfansion":
            dx_dlon = lambda lat: 2 * np.pi * EARTH_RADIUS * np.cos(np.deg2rad(lat))
            dy_dlat = 2 * np.pi * EARTH_RADIUS / 360

            x_coords = (lon_flat - lon) * dx_dlon(lat)
            y_coords = (lat_flat - lat) * dy_dlat
        else:
            raise ValueError("Projection not recognised")

        data = {}

        convert_field_3d = lambda field: np.array(
            [
                [
                    griddata(
                        (x_coords, y_coords),
                        ds[field]
                        .isel(level=i_level)
                        .values.flatten(),  # not sure why we now need .T
                        (x_new_mesh, y_new_mesh),
                        method="linear",
                    )
                    for i_level in range(ds.level.size)
                ]
            ]
        )

        convert_field_2d = lambda field: np.array(
            [
                griddata(
                    (x_coords, y_coords),
                    ds[field].values.flatten(),
                    (x_new_mesh, y_new_mesh),
                    method="linear",
                )
            ]
        )

        for field in ds.data_vars:
            if "level" in ds[field].dims:
                data[field] = (
                    ["low_id", "level", "y", "x"],
                    convert_field_3d(field),
                )  # I've spent time trying to figure out why this is y, x and not x, y. But it only works this way.
            elif "lat" in ds[field].dims:
                data[field] = (["low_id", "y", "x"], convert_field_2d(field))
                # FIXME: Vector quantities are not properly tranformed---they are still eastwards and northwards.
            else:
                if field[-1] == "0":
                    new_name = field[:-1]
                else:
                    new_name = field
                data[new_name] = ds[field]

        ds = xr.Dataset(data, attrs=ds.attrs)
        if projection == "orthographic":
            ds["rel_lat"] = (["y", "x"], lat_grid_new - lat)
            ds["rel_lon"] = (["y", "x"], lon_grid_new - lon)
        elif projection == "plate_carree_expansion":
            ds["rel_lat"] = (["x", "y"], y_new_mesh / dy_dlat)
            ds["rel_lon"] = (["x", "y"], x_new_mesh / dx_dlon(lat + ds.lat.values))
        ds["x"] = x_new
        ds["y"] = y_new

        if np.isnan(ds.rel_lon).any() or np.isnan(ds.rel_lat).any():
            # overlap with out of region, skip this low
            continue
        datasets.append(ds)

    # if make_gif:
    #     pressures_gif_frame(pressures, rhis, ext_lons, ext_lats, time, i)

    return datasets


def add_to_composite(composite: xr.Dataset, get_data_at_time: callable, name: str):
    # FIXME: this consistently adds stuff sideways!!!! --> Tried adding .T
    new_composite_fields = []
    loaded_time = None
    for i, (lon, lat, time) in enumerate(
        zip(composite.lon, composite.lat, tqdm(composite.time))
    ):
        if time != loaded_time:
            try:
                data = get_data_at_time(time.values)  # on global lat-lon grid
            except Exception as e:
                print(f"Failed to load data at {time.values}: {e}")
                new_composite_fields.append(
                    np.ones((composite.x.size, composite.y.size)) * np.nan
                )
                continue
            if data is None:
                new_composite_fields.append(
                    np.ones((composite.x.size, composite.y.size)) * np.nan
                )
                continue
            data = standardize_data(data, regrid=True)
            loaded_time = time
        lats = lat.values + composite.isel(low_id=i).rel_lat.values
        lons = lon.values + composite.isel(low_id=i).rel_lon.values

        to_interp = data.sel(
            lon=slice(lons.min() - 0.5, lons.max() + 0.5),
            lat=slice(lats.max() + 0.5, lats.min() - 0.5),
        )

        data_lons, data_lats = np.meshgrid(to_interp.lon, to_interp.lat)

        new_composite_fields.append(
            np.array(
                [
                    griddata(
                        (data_lats.flatten(), data_lons.flatten()),
                        to_interp.values.flatten(),
                        (lats, lons),
                        method="linear",
                    )
                ]
            )
            .squeeze()
            .T
        )

    composite[name] = (["low_id", "x", "y"], np.array(new_composite_fields))
    return composite


# from Ed.
def hPa_to_hft(press):
    return 1453.6645 * (1 - (press / 1013.25) ** 0.190284)


def hPa_to_km(press):
    return hPa_to_hft(press) * 0.1 / 3.28084


def hft_to_hPa(alt):
    return 1013.25 * ((1 - (alt / 1453.6645)) ** (1 / 0.190284))


def km_to_hPa(alt):
    return hft_to_hPa(alt * 3.28084 / 0.1)


def add_points_to_composite(
    composite: xr.Dataset, get_points, var_df: str, var_composite=None
):
    if not isinstance(var_df, list):
        var_df = [var_df]

    if isinstance(var_composite, list):
        var_composite = [
            v_comp if v_comp is not None else v_df
            for v_df, v_comp in zip(var_df, var_composite)
        ]
    elif var_composite is None:
        var_composite = var_df
    else:
        var_composite = [var_composite]

    new_composite_fields = [[] for _ in var_df]
    loaded_time = None
    for i, (lon, lat, time) in enumerate(
        zip(composite.lon, composite.lat, tqdm(composite.time))
    ):
        if time != loaded_time:
            try:
                points = get_points(time)  # on global lat-lon grid
            except Exception as e:
                print(f"Failed to load data at {time}: {e}")
                for i in range(len(var_composite)):
                    new_composite_fields[i].append(
                        np.ones((composite.x.size, composite.y.size)) * np.nan
                    )
                continue

        lats = lat.values + composite.isel(low_id=i).rel_lat.values
        lons = lon.values + composite.isel(low_id=i).rel_lon.values

        composite_region = [
            [lons[0, 0], lons[0, -1], lons[-1, -1], lons[-1, 0], lons[0, 0]],
            [lats[0, 0], lats[0, -1], lats[-1, -1], lats[-1, 0], lats[0, 0]],
        ]
        polygon_region = Polygon(zip(*composite_region))
        points = points[
            points.apply(lambda x: polygon_region.contains(Point(x.lon, x.lat)), axis=1)
        ]
        if points.empty:
            for i in range(len(var_composite)):
                new_composite_fields[i].append(
                    np.ones((composite.x.size, composite.y.size)) * np.nan
                )
            continue

        lats_points = points.lat.values.reshape(-1)
        lons_points = points.lon.values.reshape(-1)

        new_fields = [
            np.empty((composite.x.size, composite.y.size, len(points))) for _ in var_df
        ]
        for new_field in new_fields:
            new_field[:] = np.nan

        for i_point, (lon, lat, values) in enumerate(
            zip(lons_points, lats_points, points[var_df].values)
        ):
            distances = np.sqrt((lons - lon) ** 2 + (lats - lat) ** 2)
            pos = np.argmin(distances)
            for new_field, value in zip(new_fields, values):
                new_field[pos // composite.x.size, pos % composite.x.size, i_point] = (
                    value
                )

        for i, new_field in enumerate(new_fields):
            new_field = np.nanmean(new_field, axis=2)
            new_composite_fields[i].append(new_field)

    for i, var_composite in enumerate(var_composite):
        composite[var_composite] = (
            ["low_id", "x", "y"],
            np.array(new_composite_fields[i]),
        )
    return composite


def add_points_to_composite_3d(
    composite: xr.Dataset, get_points, var_df: str, var_composite=None, agg="mean"
):
    # Changes:
    # - Use the low-centred orthographic projection to place points in the composite's x/y grid.
    # - Remove lat/lon corner polygon test and distance-in-latlon; instead, project points and clip by x/y bounds.
    # - Snap points to nearest x,y indices directly in projected km space.
    # - Fix final assigned dimension name from "level" to "plevel".
    # - Set loaded_time after successful points load.

    if not isinstance(var_df, list):
        var_df = [var_df]

    if not isinstance(agg, list):
        agg = [agg]
    if len(agg) != len(var_df):
        agg = [agg[0]] * len(var_df)
    if isinstance(var_composite, list):
        var_composite = [
            v_comp if v_comp is not None else v_df
            for v_df, v_comp in zip(var_df, var_composite)
        ]
    elif var_composite is None:
        var_composite = var_df
    else:
        var_composite = [var_composite]

    if "plevel" not in composite:
        composite = composite.assign_coords(
            plevel=composite.pressure.mean(["x", "y", "low_id"]) / 100
        )

    x_vals = composite.x.values
    y_vals = composite.y.values
    x_min, x_max = float(x_vals.min()), float(x_vals.max())
    y_min, y_max = float(y_vals.min()), float(y_vals.max())

    new_composite_fields = [[] for _ in var_df]
    loaded_time = None
    for i, (lon0, lat0, time) in enumerate(
        zip(composite.lon, composite.lat, tqdm(composite.time))
    ):
        if time != loaded_time:
            try:
                points = get_points(time)  # on global lat-lon grid
                loaded_time = time
            except Exception as e:
                print(f"Failed to load data at {time}: {e}")
                for j in range(len(var_composite)):
                    new_composite_fields[j].append(
                        np.ones(
                            (composite.x.size, composite.y.size, composite.plevel.size)
                        )
                        * np.nan
                    )
                continue

        # Compute pressure level per point if needed
        if not points.empty:
            if "baro_alt_AC" in points:
                points["plevel"] = km_to_hPa(points["baro_alt_AC"] / 1000)
            elif "alt" in points:
                points["plevel"] = km_to_hPa(points["alt"])
            elif "plevel" not in points:
                raise ValueError("No altitude information in points.")

            points = points[
                points["plevel"].between(
                    composite.plevel.values.min(), composite.plevel.values.max()
                )
            ]

        if points.empty:
            for j in range(len(var_composite)):
                new_composite_fields[j].append(
                    np.ones((composite.x.size, composite.y.size, composite.plevel.size))
                    * np.nan
                )
            continue

        # Project points into the low-centred orthographic coordinates (km)
        latlon_coords = CRS("EPSG:4326")
        orthographic = CRS.from_proj4(
            f"+proj=ortho +lat_0={float(lat0.values)} +lon_0={float(lon0.values)} +datum=WGS84 +units=km"
        )
        transformer = Transformer.from_crs(latlon_coords, orthographic)

        # Match the transform call signature used elsewhere in this file (lat, lon order)
        x_pts, y_pts = transformer.transform(points.lat.values, points.lon.values)

        # Clip to composite x/y bounds (proper projected extent)
        mask = (x_pts >= x_min) & (x_pts <= x_max) & (y_pts >= y_min) & (y_pts <= y_max)
        if not np.any(mask):
            for j in range(len(var_composite)):
                new_composite_fields[j].append(
                    np.ones((composite.x.size, composite.y.size, composite.plevel.size))
                    * np.nan
                )
            continue

        pts = points.loc[mask]
        x_pts = x_pts[mask]
        y_pts = y_pts[mask]

        plevels_points = pts.plevel.values.reshape(-1)

        # Initialize the arrays to accumulate values and counts
        accumulated_fields = [
            np.zeros((composite.x.size, composite.y.size, composite.plevel.size))
            for _ in var_df
        ]
        count_fields = [
            np.zeros((composite.x.size, composite.y.size, composite.plevel.size))
            for _ in var_df
        ]

        # Iterate over the points and accumulate values and counts
        for (x_pt, y_pt, plevel, values) in zip(
            x_pts, y_pts, plevels_points, pts[var_df].values
        ):
            ix = int(np.abs(x_vals - x_pt).argmin())
            iy = int(np.abs(y_vals - y_pt).argmin())
            i_plevel = int(np.abs(composite.plevel.values - plevel).argmin())

            for accumulated_field, count_field, value in zip(
                accumulated_fields, count_fields, values
            ):
                accumulated_field[ix, iy, i_plevel] += value
                count_field[ix, iy, i_plevel] += 1

        # Compute the aggregated field
        for j, (accumulated_field, count_field, agg_method) in enumerate(
            zip(accumulated_fields, count_fields, agg)
        ):
            if agg_method == "mean":
                with np.errstate(invalid="ignore", divide="ignore"):
                    aggregated = np.where(
                        count_field > 0, accumulated_field / count_field, np.nan
                    )
            elif agg_method == "sum":
                aggregated = accumulated_field
            else:
                aggregated = np.where(
                    count_field > 0, accumulated_field / count_field, np.nan
                )
            new_composite_fields[j].append(aggregated)

    # Edge cells to NaN (outermost values are unreliable)
    for j, var_name in enumerate(var_composite):
        new_composite_fields[j] = np.array(new_composite_fields[j])
        new_composite_fields[j][:, :, 0, :] = np.nan
        new_composite_fields[j][:, :, -1, :] = np.nan
        new_composite_fields[j][:, 0, :, :] = np.nan
        new_composite_fields[j][:, -1, :, :] = np.nan
        
        # transpose by convention (low_id, y, x, level)
        composite[var_name] = (
            ["low_id", "y", "x", "level"],
            new_composite_fields[j].transpose(0, 2, 1, 3),
        )
    return composite


def pressures_gif_frame(pressures, rhis, ext_lons, ext_lats, time, i):
    # frames of gif
    fig, ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
    h = ax.pcolormesh(
        pressures.lon,  # - (360 * (pressures.lon // 360)),
        pressures.lat,
        pressures / 100,
        norm=Normalize(990, 1020),
    )
    ax.scatter(ext_lons, ext_lats, color="orange")

    ax.coastlines()
    plt.colorbar(h, ax=ax, label="Mean surface level pressure (hPa)")
    cs = ax.contour(
        rhis.lon,
        rhis.lat,
        rhis,
        levels=[100],
        colors="red",
        linewidths=0.5,
    )
    ax.set_title(str(time))
    fig = ax.get_figure()
    fig.savefig(datadir / "output" / f"gif/{i:02}.png", dpi=400)
    plt.close(fig)


def join_composite(datasets, rotate_in_wind):
    big_ds = xr.concat(datasets, "low_id")
    big_ds["x"] = big_ds.x.assign_attrs(
        direction="Downstream" if rotate_in_wind else "East"
    )
    big_ds["y"] = big_ds.y.assign_attrs(
        direction="Perpendicular to wind" if rotate_in_wind else "North"
    )
    return big_ds


def composite_daterange(
    start_time="2018-06-01T00:00",
    end_time="2018-09-01T00:00",
    dt_hrs=6,
    footprint_size=150,
    rotate_in_wind=False,
    make_gif=False,
    projection="orthographic",
    **kwargs,
):
    """Create a composite of the data over a range of times."""
    datasets = []

    if make_gif:
        raise NotImplementedError("Deprecated.")
        (datadir / "output" / "gif/").mkdir(exist_ok=True)
        for file in (datadir / "output" / "gif/").glob("*"):
            file.unlink()

    # time = np.datetime64(start_time)
    dt = np.timedelta64(dt_hrs, "h")
    for i, time in enumerate(
        tqdm(np.arange(np.datetime64(start_time), np.datetime64(end_time), dt))
    ):
        datasets += composite_time(
            time,
            footprint_size,
            rotate_in_wind,
            projection,
            make_gif=make_gif,
            **kwargs,
        )

    big_ds = join_composite(datasets, rotate_in_wind)
    big_ds.attrs["start_time"] = time_input_to_datetime(start_time).isoformat()
    big_ds.attrs["end_time"] = time_input_to_datetime(end_time).isoformat()

    # if make_gif:
    #     create_gif_from_pngs(
    #         datadir / "output" / "gif",
    #         datadir / "output".parent / "ISSRs_pressure.gif",
    #     )

    return big_ds


def composite_year_to_months(
    year, footprint_size=150, rotate_in_wind=False, check=None, **kwargs
):
    """Create a composite of the data over a range of times."""

    for month in range(1, 13):
        logging.info(f"Month {month}")
        start_time = f"{year}-{month:02d}-01T00:00"
        end_time = f"{year}-{month+1:02d}-01T00:00"
        if check is not None:
            if check(start_time):
                logging.info(f"Skipping {start_time}")
                yield None
        if month == 12:
            end_time = f"{year+1}-01-01T00:00"
        yield composite_daterange(
            start_time=start_time,
            end_time=end_time,
            footprint_size=footprint_size,
            rotate_in_wind=rotate_in_wind,
            **kwargs,
        )


def rotate_in_wind(composite):
    xbounds = composite.x[[0, -1]].values
    ybounds = composite.y[[0, -1]].values
    xbounds *= np.sqrt(2) / 2
    ybounds *= np.sqrt(2) / 2

    rotated_datasets = []
    for i in range(composite.sizes["low_id"]):
        ds = composite.isel(low_id=i)
        gauss_weights = np.exp(-1 * (ds.x**2 + ds.y**2) / (2 * 100**2))
        local_wind_direction = np.arctan(ds.vwind / ds.uwind)
        mean_wind_direction = local_wind_direction.weighted(gauss_weights).mean()
        for field in ds.data_vars:
            if field in ["lon", "lat", "time"]:
                continue
            rotated = rotate(
                ds[field],
                -np.rad2deg(mean_wind_direction),
                reshape=False,
                mode="constant",
                cval=np.nan,
            )
            if np.isnan(rotated).all():
                breakpoint()
            ds[field] = (["x", "y"], rotated)

        abs_wind = np.sqrt(ds.uwind**2 + ds.vwind**2)
        ds["uwind"] = abs_wind * np.cos(local_wind_direction - mean_wind_direction)
        ds["vwind"] = abs_wind * np.sin(local_wind_direction - mean_wind_direction)
        ds = ds.sel(x=slice(*xbounds), y=slice(*ybounds))
        rotated_datasets.append(ds)
    return xr.concat(rotated_datasets, "low_id")


def filter_vorticity_maxima(composite, keep=True):
    # TODO: deactivate this
    todrop = []
    for i in range(composite.sizes["low_id"]):
        vort = composite.vorticity.isel(low_id=i)
        vort_local_maxima = (vort == minimum_filter(vort, size=10)).any()
        # breakpoint()
        if (keep and not vort_local_maxima) or (not keep and vort_local_maxima):
            todrop.append(i)
    composite = composite.drop_isel(low_id=todrop)
    return composite


def what_footprint_size(**kwargs):
    footprint_sizes = np.arange(10, 100, 10)
    counts_storms = []
    peak_pcs_issr = []
    for size in footprint_sizes:
        big_ds = composite_daterange(footprint_size=size)
        counts_storms.append(big_ds.sizes["low_id"])
        peak_pcs_issr.append(big_ds.issr.mean("low_id").max() * 100)

    fig = plt.figure()
    ax_pcs = fig.add_subplot()

    ax_counts = ax_pcs.twinx()
    ax_pcs.scatter(footprint_sizes, peak_pcs_issr)
    ax_counts.scatter(footprint_sizes, counts_storms, color="C1")
    ax_pcs.set_xlabel("Size of footprint (px)")
    ax_pcs.set_ylabel("% of supersaturation occurrances")
    ax_counts.spines["right"].set_color("C1")
    ax_counts.grid(color="C1")
    ax_counts.set_ylabel("Number of pressure lows identified")

    fig.savefig("footprint_sizes.pdf")


def main2():
    """Test RHi data"""
    data = IceSupersaturationData()
    da = data.get_data_time("2018-01-06T12:00")
    da = da.sel(**REGION)
    fig, ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})
    h = ax.pcolormesh(da.lon, da.lat, da, cmap="Reds")
    plt.colorbar(h, ax=ax, label="Relative Humidity wrt. Ice at 250 hPa (%)")
    cs = plt.contour(da.lon, da.lat, da, levels=[100])
    ax.clabel(cs)
    ax.coastlines()
    fig.savefig("RHi.png", dpi=400)


# %%
