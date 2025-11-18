from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from shapely.geometry import LineString
import rasterio.features
from scipy.interpolate import griddata

from .data import time_input_to_datetime
from csat2.GOES import Granule


class ContrailDetections:

    def get_df_date(self, time):
        time = time_input_to_datetime(time)
        try:
            df = pd.read_parquet(
                Path.home() / f"data/detections/goes16_{time.strftime('%Y-%m-%d')}.pq"
            )
        except FileNotFoundError:
            return None

        df["time"] = df.contrail_timestamp.astype("datetime64[s]")
        df["time"] = df.time.values.astype("datetime64[m]")
        return df

    @staticmethod
    def filter_time(df, time):
        df = df[df.time == np.datetime64(time, "m")]
        return df

    def get_data_time(self, time):
        df = self.get_df_date(time)
        df = self.filter_time(df, time)

        if df.empty:
            return None

        if df is None:
            return None

        # convert to grid - accounting for in-between points 1 and 2...

        # Define the global grid with 0.1-degree resolution
        lats = np.arange(90, -90, -0.25)
        lons = np.arange(-180, 180, 0.25)

        # Create an empty DataArray (boolean) for the global grid
        data = np.zeros((len(lats), len(lons)))
        grid = xr.DataArray(data, coords=[lats, lons], dims=["lat", "lon"])

        # Function to create a line geometry from endpoints
        def create_line(lat1, lng1, lat2, lng2):
            return LineString([(lng1, lat1), (lng2, lat2)])

        # Rasterize the lines onto the global grid
        for _, row in df.iterrows():
            line = create_line(
                row["contrail_lat1"],
                row["contrail_lng1"],
                row["contrail_lat2"],
                row["contrail_lng2"],
            )

            # Rasterize the line into the grid
            shapes = [(line, 1)]  # (geometry, value) for rasterization
            grid.values += rasterio.features.rasterize(
                shapes,
                out_shape=(len(lats), len(lons)),
                transform=rasterio.transform.from_bounds(
                    -180, -90, 180, 90, len(lons), len(lats)
                ),
                fill=0,
            )

        # Define the GOES-16 footprint region
        lon_min, lon_max = -130, -20  # Approximate longitude range for GOES-16
        lat_min, lat_max = -65, 65  # Approximate latitude range for GOES-16

        # Create a mask for the footprint
        goes_mask = (
            (grid["lon"] >= lon_min)
            & (grid["lon"] <= lon_max)
            & (grid["lat"] >= lat_min)
            & (grid["lat"] <= lat_max)
        )

        # Apply the mask: set values inside the GOES-16 footprint to False
        grid = grid.where(goes_mask)
        return grid


class ContrailDetectionsEG:
    def __init__(self, coarsening=10):
        self.coarsening = coarsening

        # da contains CONUS field, need to embed in a global lat-lon grid (0.25 degree resolution)
        # Define the global grid with 0.1-degree resolution
        self.lat_axis = np.arange(90, -90, -0.25)
        self.lon_axis = np.arange(-180, 180, 0.25)
        lon_grid, lat_grid = np.meshgrid(self.lon_axis, self.lat_axis)
        self.platecarreepoints = np.column_stack([lon_grid.ravel(), lat_grid.ravel()])

        gran = Granule.fromtext("G16.2018001.0000.RadC")
        gran.download(14)
        goeslon, goeslat = gran.get_lonlat(14)
        goeslon = (
            xr.DataArray(goeslon[:, -1200:], dims=["y", "x"])
            .coarsen(x=self.coarsening, y=self.coarsening)
            .mean()
            .values
        )
        goeslat = (
            xr.DataArray(goeslat[:, -1200:], dims=["y", "x"])
            .coarsen(x=self.coarsening, y=self.coarsening)
            .mean()
            .values
        )
        self.goespoints = np.column_stack([goeslon.ravel(), goeslat.ravel()])

    def get_data_time(self, time):
        datapath = Path("/net/seldon/disk1/Users/erg10/contrails/con5-128_masks")
        doy = time_input_to_datetime(time).timetuple().tm_yday
        datapath /= f"{doy:03d}"
        year = time_input_to_datetime(time).year
        hhmm = time_input_to_datetime(time).strftime("%H%M")
        file = datapath / f"G16.{year}{doy:03d}.{hhmm}.RadC.nc"

        da = xr.open_dataarray(file)
        da = da.coarsen(x=self.coarsening, y=self.coarsening).mean()

        data = griddata(
            self.goespoints, da.values.ravel(), self.platecarreepoints, method="linear"
        ).reshape(self.lat_axis.size, self.lon_axis.size)

        data = xr.DataArray(
            data, coords=[self.lat_axis, self.lon_axis], dims=["lat", "lon"]
        )

        return data
