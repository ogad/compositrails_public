import numpy as np
import matplotlib.pyplot as plt
from pycontrails.models.cocip.radiative_forcing import (
    shortwave_radiative_forcing,
    longwave_radiative_forcing,
)


def sw_rf_sensitivity(**kwargs):
    default_args = dict(
        r_vol_um=10.0,
        sdr=1372.0,
        albedo=0.1,
        sd0=1372.0,
        tau_contrail=1.0,
        tau_cirrus=0.0,
        habit_weights_=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    )
    kwargs = {k: v for k, v in kwargs.items() if k in default_args}
    kwargs = default_args | kwargs

    kwargs = {k: np.atleast_1d(np.array(v)) for k, v in kwargs.items()}
    kwargs["habit_weights_"] = np.atleast_2d(kwargs["habit_weights_"])
    max_len = max([v.shape[0] for v in kwargs.values()])

    kwargs = {
        k: (
            np.broadcast_to(v, max_len)
            if k != "habit_weights_"
            else np.broadcast_to(v, (max_len, 8))
        )
        for k, v in kwargs.items()
    }
    if "albedo" in kwargs:
        kwargs["rsr"] = kwargs["sdr"] * kwargs.pop("albedo")

    return shortwave_radiative_forcing(**kwargs)


def lw_rf_sensitivity(**kwargs):
    default_args = dict(
        r_vol_um=10.0,
        olr=270.0,
        air_temperature=230.0,
        tau_contrail=1.0,
        tau_cirrus=0.0,
        habit_weights_=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    )
    kwargs = {k: v for k, v in kwargs.items() if k in default_args}
    kwargs = default_args | kwargs

    kwargs = {k: np.atleast_1d(np.array(v)) for k, v in kwargs.items()}
    kwargs["habit_weights_"] = np.atleast_2d(kwargs["habit_weights_"])
    max_len = max([v.shape[0] for v in kwargs.values()])

    kwargs = {
        k: (
            np.broadcast_to(v, max_len)
            if k != "habit_weights_"
            else np.broadcast_to(v, (max_len, 8))
        )
        for k, v in kwargs.items()
    }

    return longwave_radiative_forcing(**kwargs)


def rf_sensitivity(**kwargs):
    sw = sw_rf_sensitivity(**kwargs)
    lw = lw_rf_sensitivity(**kwargs)
    sw, lw = np.broadcast_arrays(sw, lw)
    return sw, lw


def plot_rfs(x, sw, lw, ax=None):
    if ax is None:
        fig, ax = plt.subplots()
    plt.axes(ax)
    ax.axhline(0, color="gray", linestyle="-")
    ax.plot(x, sw, label="SW RF", color="darkblue", linestyle="--")
    ax.plot(x, lw, label="LW RF", color="darkred", linestyle="--")
    ax.plot(x, sw + lw, label="Net RF", color="black")
    ax.set_xlabel("Parameter")
    ax.set_ylabel("RF (W/m2)")
    # ax.legend(loc="upper right")
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(-150, 150)
    return ax
