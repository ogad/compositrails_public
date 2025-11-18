from compositrail.physics import svp_ice, svp_liq
from .geo import slice_global_field, get_vorticity, standardize_data
from csat2.ECMWF import ECMWF
import cartopy.crs as ccrs
import numpy as np
from pathlib import Path
import xarray as xr

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes


from datetime import datetime


def time_input_to_datetime(
    time: str | pd.Timestamp | np.datetime64 | datetime,
) -> datetime:
    """Take time input and return as a python datetime.datetime object"""
    if hasattr(time, "values"):
        time = time.values

    # Check if the input is already a datetime object
    if isinstance(time, datetime):
        return time

    # Check if the input is a pandas Timestamp
    elif isinstance(time, pd.Timestamp):
        return time.to_pydatetime()

    # Check if the input is a numpy datetime64
    elif isinstance(time, np.datetime64):
        return pd.to_datetime(time).to_pydatetime()

    # Check if the input is a string
    elif isinstance(time, str):
        try:
            return datetime.fromisoformat(time)
        except ValueError:
            return pd.to_datetime(time).to_pydatetime()

    # Raise an error if the input type is not supported
    else:
        raise TypeError("Unsupported type for time input")


class HighLevelWinds(ECMWF.ERA5WindData):
    def __init__(
        self,
        # lon: tuple[float, float] = (-180, 180),
        # lat: tuple[float, float] = (90, -90),
        level="250hPa",
        res="0.25grid",
    ):
        super().__init__(level=level, res=res)
        # self.slices = dict(lon=lon, lat=lat)

    def get_data_time(self, time):
        time = time_input_to_datetime(time)
        uwind, vwind = super().get_data_time(time)
        # uwind = uwind.assign_coords({"lon":uwind.lon - (360 * (uwind.lon // 360))}).sortby("lon")
        # vwind = vwind.assign_coords({"lon":vwind.lon - (360 * (vwind.lon // 360))}).sortby("lon")
        return uwind, vwind

    def plot_vorticity(
        self,
        time: str | pd.Timestamp | np.datetime64 | datetime,
        ax: Axes = None,
        winds=False,
        quiver_kwargs={},
        **kwargs,
    ):
        if ax is None:
            _, ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})

        time = time_input_to_datetime(time)
        uwind, vwind = self.get_data_time(time)
        uwind = slice_global_field(uwind, lat=(80, -80))
        vwind = slice_global_field(vwind, (-80, 80))
        vorticity = get_vorticity(uwind, vwind)

        h = plt.pcolormesh(
            vorticity.lon,
            vorticity.lat,
            vorticity,
            cmap=sns.diverging_palette(145, 300, s=60, as_cmap=True).reversed(),
            **kwargs,
        )
        if winds:
            quiver_kwargs = {"alpha": 0.4} | quiver_kwargs
            ax.quiver(
                *np.meshgrid(uwind.lon[::5], uwind.lat[::5]),
                uwind[::5, ::5],
                vwind[::5, ::5],
                **quiver_kwargs,
            )
        ax.coastlines()
        plt.colorbar(
            h, ax=ax, label="Vorticity ($\\mathrm{{m}}/\\mathrm{{s}}/\\mathrm{{km}}$)"
        )
        return ax


class IceSupersaturationData:
    def __init__(
        self,
        level="250hPa",
    ):

        self.temp_data = ECMWF.ERA5Data("Temperature", level)
        self.rh_data = ECMWF.ERA5Data("Relative_humidity", level)

    def get_data_time(self, time):
        time = time_input_to_datetime(time)

        temp = self.temp_data.get_data_time(time)
        # rhi_over_rh = svp_liq(temp) / svp_ice(temp)

        rh = self.rh_data.get_data_time(time)
        rh = rh.where(temp < 273.15 - 23, np.nan)
        # rhi = rh * rhi_over_rh
        return rh

    def plot_issr(self, time, ax=None, fill=False, **kwargs):
        if ax is None:
            _, ax = plt.subplots(subplot_kw={"projection": ccrs.PlateCarree()})

        rhi = self.get_data_time(time)
        if fill:
            ax.contourf(rhi.lon, rhi.lat, rhi, levels=[100, np.inf], **kwargs)
        else:
            ax.contour(rhi.lon, rhi.lat, rhi, levels=[100], **kwargs)

        return ax


class ERA5EnsembleRHi:
    def __init__(self, level="250hPa", res="0.5grid"):
        self.level = level
        self.res = res

    def get_rhi_time(self, time):
        time = time_input_to_datetime(time)
        t_file = (
            Path.home()
            / f"data/ERA5Ensemble/Temperature_{self.level}_{self.res}_timed/{time.year}/Temperature_{self.level}_{time.timetuple().tm_yday:03d}.nc"
        )
        rh_file = (
            Path.home()
            / f"data/ERA5Ensemble/Relative_humidity_{self.level}_{self.res}_timed/{time.year}/Relative_humidity_{self.level}_{time.timetuple().tm_yday:03d}.nc"
        )

        temp = xr.open_dataset(t_file).sel(time=time).t
        rh = xr.open_dataset(rh_file).sel(time=time).r
        rhi = rh.where(temp < 273.15 - 23, np.nan)
        return rhi

    def get_issr_time(self, time, interp_like=None):
        rhi = self.get_rhi_time(time)
        if interp_like is not None:
            rhi = standardize_data(rhi, pad=True)
            rhi = rhi.interp_like(interp_like)
        return rhi > 100

    def get_issr_fraction_time(self, time, interp_like=None):
        issr = self.get_issr_time(time, interp_like=interp_like)
        return issr.mean("number")
