# Oliver Driver
# 2024-08-16

# This is a hack to get the ERA5Data class to work with CEDA/Jasmin

from datetime import datetime, timedelta
import os
from pathlib import Path
from csat2.ECMWF.ECMWF import ERA5Data
import xarray as xr

is_jasmin = "jasmin.ac.uk" in os.environ["HOSTNAME"]


class ERA5Data(ERA5Data):
    def get_data_time(self, time):
        if not is_jasmin:
            return super().get_data_time(time)

        # This is a hack to get the ERA5Data class to work with CEDA/Jasmin
        is_surface = self.level == "surf"
        filepath = Path("/badc/ecmwf-era5/data/oper/")
        filepath /= "an_sfc" if is_surface else "an_ml"
        date = datetime(year=self.year) + timedelta(days=self.doy - 1)
        filepath /= date.strftime("%Y/%m/%d")

        # Special case for relative humidity
        if var_abbreviation[self.variable] == "r":
            sh = self.get_data_time(time, "Specific_humidity")
            t = self.get_data_time(time, "Temperature")

            # Calculate relative humidity to ice

        filename = f"ecmwf-era5_oper_{'an_sfc' if is_surface else 'an_ml'}_{time.strftime('%Y%m%d%H%M')}.{var_abbreviation[self.variable]}.nc"

        if not (filepath / filename).exists():
            raise FileNotFoundError(f"{filepath / filename} does not exist")

        # Open the file
        data = xr.open_dataset(filepath / filename)

        # Deal with levels
        if not is_surface:
            data = data.sel(level=self.level)

        lnsp = xr.open_dataset(
            era5_path + "ecmwf-era5_oper_an_ml_201503130900.lnsp.nc"
        ).lnsp
        lnsp = lnsp.sel(latitude=60, longitude=360 - 5).values

        def calculate_era5_137_pressure(lnsp):
            era5_single_levels_path = "/home/users/sp1016/IMS_20220316/rttov12/wrapper/IMS_TESTS/era_5_model_levels3.csv"
            era5 = np.loadtxt(era5_single_levels_path, delimiter=",")
            a = np.concatenate([[0], era5[:, 1]])
            b = np.concatenate([[0], era5[:, 2]])
            p_half = a + b * np.exp(lnsp)
            era5_137_ml_pres = np.empty(137)
            for i in range(137):
                era5_137_ml_pres[i] = (p_half[i] + p_half[i + 1]) / 2
            return era5_137_ml_pres

        era5_137_ml_pres = calculate_era5_137_pressure(lnsp) / 1e2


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
