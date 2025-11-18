import xarray as xr
from pathlib import Path
from compositrail.data import time_input_to_datetime


class TurbulenceData:
    def __init__(
        self,
        variable: str = "frontogenesis",  # or "richardson" or "ti1"
    ):
        # self.slices = dict(lon=lon, lat=lat)
        self.variable = variable
        self.dir = Path.home() / "data/turbulence" / self.variable

    def get_data_time(self, time):
        time = time_input_to_datetime(time)

        filepath = (
            self.dir / f"{self.variable}_recent-{time.year}-{time.month}-{time.day}.nc"
        )
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")

        ds = xr.open_dataset(filepath)
        ds = ds.sel(valid_time=time, pressure_level=200).turbulence_intensity

        return ds
