import numpy as np
import xarray as xr
from skimage.transform import rescale

REGION = dict(lon=(-100, 0), lat=(70, 20))
EARTH_RADIUS = 6371
UNROTATED_FOOTPRINT_SIZE = 2000


def positive_lons(lon):
    return lon - 360 * (lon // 360)


def symmetrize_lon(lon):
    return np.where(lon > 180, lon - 360, lon)


def _standardize_data(field, pad=False, regrid=False):
    try:
        field = field.rename({"longitude": "lon", "latitude": "lat"})
    except ValueError:
        pass

    lon_attrs = field.lon.attrs
    field = field.assign_coords({"lon": symmetrize_lon(field.lon)}).sortby("lon")
    # remove duplicate longitudes
    field = field.drop_duplicates("lon")
    field.lon.attrs = lon_attrs

    field = field.sortby("lat", ascending=False)

    if pad:
        leading_lon = field.isel(lon=-1)
        final_lon = field.isel(lon=0)
        dlon = field.isel(lon=1).lon.values - final_lon.lon.values
        leading_lon_val = final_lon.lon.values - dlon
        final_lon_val = leading_lon.lon.values + dlon
        leading_lon = leading_lon.assign_coords(lon=leading_lon_val)
        final_lon = final_lon.assign_coords(lon=final_lon_val)
        field = xr.concat([leading_lon, field, final_lon], dim="lon")

        leading_lat = field.isel(lat=-1)
        final_lat = field.isel(lat=0)
        dlat = field.isel(lat=1).lat.values - final_lat.lat.values
        leading_lat_val = final_lat.lat.values - dlat
        final_lat_val = leading_lat.lat.values + dlat
        leading_lat = leading_lat.assign_coords(lat=leading_lat_val)
        final_lat = final_lat.assign_coords(lat=final_lat_val)
        field = xr.concat([leading_lat, field, final_lat], dim="lat")

    if regrid:
        # globalize
        lon_spacing = np.round(field.lon.diff("lon").values[0], 10)
        lat_spacing = np.round(field.lat.diff("lat").values[0], 10)
        lon = np.arange(-180, 180, lon_spacing)
        lat = np.arange(90, -90, lat_spacing)
        field = field.interp(lon=lon, lat=lat)
        field = rescale(
            field.transpose("lat", "lon").values,
            [np.abs(lon_spacing) / 0.25, np.abs(lat_spacing) / 0.25],
        )
        field = xr.DataArray(
            field,
            coords=dict(
                lat=np.arange(90, -90, -0.25),
                lon=np.arange(-180, 180, 0.25),
            ),
        )
        field = xr.concat(
            [field, field.sel(lon=-180).assign_coords(lon=180)], dim="lon"
        )
        field = xr.concat([field, field.sel(lat=90).assign_coords(lat=-90)], dim="lat")

    field = field.sortby("lon", "lat").transpose("lat", "lon", ...)
    return field


def standardize_data(*fields, pad=False, regrid=False):
    if len(fields) > 1:
        return tuple([_standardize_data(field, pad, regrid) for field in fields])
    else:
        return _standardize_data(fields[0], pad, regrid)


def slice_global_field(
    global_field, lat=(90, -90), lon=(0, 361), cautious_extremes=False
):
    if not (global_field.lon < 0).any():
        global_field = global_field.assign_coords(
            {"lon": symmetrize_lon(global_field.lon)}
        ).sortby("lon")
        # global_field = global_field.assign_coords({"lon": global_field.lon -360*(global_field.lon // 360)}).sortby("lon")
        # lon = (lon[0] - 360 * (lon[0] // 360), lon[1] - 360 * (lon[0] // 360))

    if not global_field.lat.values[1] < global_field.lat.values[0]:
        lat = tuple(sorted(lat))

    if cautious_extremes:
        lat = (lat[0] - 1, lat[1] + 1)
        lon = (lon[0] - 1, lon[1] + 1)

    return global_field.sel(lon=slice(*lon), lat=slice(*lat))


def get_vorticity(uwind: xr.DataArray, vwind: xr.DataArray, xy=False):
    if xy:
        vorticity = (vwind.differentiate("x") - uwind.differentiate("y")) / 1e3
    else:
        # #old
        # uwind["polar_angle"] = np.deg2rad(90 - uwind.lat)
        # vwind["rad_lon"] = np.deg2rad(vwind.lon)
        # vorticity = (
        #     1
        #     / (EARTH_RADIUS * np.sin(uwind.polar_angle))
        #     * (
        #         (uwind * np.sin(uwind.polar_angle)).differentiate("polar_angle")
        #         + vwind.differentiate("rad_lon")
        #     )
        # )

        # new
        uwind["rad_lat"] = np.deg2rad(uwind.lat)
        vwind["rad_lon"] = np.deg2rad(vwind.lon)
        vorticity = (
            1
            / (EARTH_RADIUS * 1e3)  # 1e3 to convert to m to cancel m/s velocity
            * (
                vwind.differentiate("rad_lon")
                - (uwind * np.cos(uwind.rad_lat)).differentiate("rad_lat")
                / np.cos(uwind.rad_lat)
            )
        )
    return vorticity
