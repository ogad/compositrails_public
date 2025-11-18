from pathlib import Path

import numpy as np
import xarray as xr

from .data import time_input_to_datetime


class CoCiPSummaryGridData:
    def __init__(
        self,
        variable: str,
    ):
        # self.slices = dict(lon=lon, lat=lat)
        self.variable = variable

    def get_data_time(self, time):
        time = time_input_to_datetime(time)
        ds = xr.open_dataset(
            Path.home() / f"data/cocip/2019-jet-a/grid-{time.strftime('%Y-%m-%d')}.nc"
        )
        ds = ds.sel(time=time)
        ds = ds.rename({"latitude": "lat", "longitude": "lon"})

        if self.variable == "nonzero_flight_dist":
            return ds.total_flight_dist.where(ds.total_flight_dist != 0, np.nan)

        return ds[self.variable]
