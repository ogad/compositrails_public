# compositrails
Weather system compositing for contrails


## The process to produce a composite
Composites are generated in the following procedure:
1. Generate monthly composites of ERA5 data
    - Use the `array_composite.py` script to generate month-by-month 3-D composites on Jasmin, via the `lots_of_composite.slurm` array job.
    - Use the same tools to generate "counterfactuals", where data is composited around the location of storms 365 days earlier.
2. Add additional data
    - Move the composites to hardin.
    - Use the `add_points_to_composite_3d()` function of `compositrail.composite` to add sparse data to the composites and counterfactuals, including IAGOS measurements and CoCiP-modelled contrail waypoints.

This is operational analysis code, and is not intended to find significant application elsewhere, but I am happy to help where it's useful, get in touch!
