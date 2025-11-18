import numpy as np


def svp_liq(temp):
    return np.exp(
        54.842763
        - 6763.22 / temp
        - 4.21 * np.log(temp)
        + 0.000367 * temp
        + np.tanh(0.0415 * (temp - 218.8))
        * (53.878 - 1331.22 / temp - 9.44523 * np.log(temp) + 0.014025 * temp)
    )


def svp_ice(temp):
    return np.exp(
        9.550426 - 5723.265 / temp + 3.53068 * np.log(temp) - 0.00728332 * temp
    )
