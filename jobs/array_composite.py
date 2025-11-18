from compositrail import composite_daterange
from pathlib import Path

from datetime import timedelta

# get command line options from array job index
# year, month, counterfactual(bool)
import sys

year = int(sys.argv[1])
month = int(sys.argv[2])
counterfactual = bool(int(sys.argv[3]))

start_date = f"{year}-{month:02d}-01"
end_date = f"{year}-{month+1:02d}-01" if month != 12 else f"{year+1}-01-01"

outdir = Path.home() / "data" / "output"
outdir.mkdir(exist_ok=True, parents=True)

composite = composite_daterange(
    start_date,
    end_date,
    rotate_in_wind=False,
    winds=True,
    ensemble=False,
    cocip_data=False,
    detections=False,
    **({"detect_lows_offset": timedelta(days=-365)} if counterfactual else {}),
)

composite.to_netcdf(
    outdir
    / "3d"
    / f"Composites{'_Counterfactual' if counterfactual else ''}_{year}-{month:02d}.nc"
)
