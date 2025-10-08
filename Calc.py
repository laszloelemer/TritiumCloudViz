#IMPORT
import numpy as np
import pandas as pd
import netCDF4 as  nc
import matplotlib.pyplot as plt
import glob


#FUNCTIONS
def calc_t(p, pb, t):
    """
    WRF potential temperature -> temperature [K]
    """
    press = p + pb
    theta = t + 300.0
    temp = theta * (press / 1e5) ** 0.286
    return temp

def calc_hgt(ph, phb):
    """
    Geopotential height [m]
    """
    g = 9.80665  # standard gravity
    hgt = (ph + phb) / g
    hgt = hgt - hgt[0]
    return hgt


def calc_tu(var_hto, var, denom_thresh=1e-20):
    """
    Tritium Units (TU) = (HTO/H2O) / (2 * 1e-18)
    Biztonságos osztás: csak ott számolunk, ahol a nevező (var) > denom_thresh.
    Ahol nem, ott NaN (nem definiált), így a LogNorm ábrázolás is stabil.

    Parameters
    ----------
    var_hto : array-like
        HTO keverési arány (ugyanabban a dimenzióban, mint var)
    var : array-like
        H2O megfelelő fázisának keverési aránya (pl. QICE, QRAIN, QVAPOR)
    denom_thresh : float
        Küszöb a biztonságos osztáshoz (alapértelmezés: 1e-20)

    Returns
    -------
    tu : ndarray
        Tritium Units (NaN ahol a nevező túl kicsi/0)
    """
    var = np.asarray(var)
    var_hto = np.asarray(var_hto)

    mask = var > denom_thresh
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.empty_like(var_hto, dtype=float)
        ratio[:] = np.nan
        ratio[mask] = var_hto[mask] / var[mask]

    tu = ratio / (2.0 * 1e-18)

    # Tisztítás: -0, inf, -értékek -> NaN
    tu[~np.isfinite(tu)] = np.nan
    tu = np.where(tu < 0, np.nan, tu)

    return tu


def calc_area_avg(var):
    """
    Pozitív értékek területi átlaga (NaN-ok figyelmen kívül hagyása).
    Ha minden NaN, 0-t ad vissza.
    """
    a = np.where(var > 0, var, np.nan)
    with np.errstate(invalid='ignore'):
        b = np.nanmean(a, axis=1).mean(axis=1)
    area_avg = np.nan_to_num(b, nan=0.0)
    return area_avg

def calc_area_avgb(var):
    """
    Pozitív értékek globális területi átlaga (NaN-ok figyelmen kívül hagyása).
    Ha minden NaN, 0-t ad vissza.
    """
    a = np.where(var > 0, var, np.nan)
    with np.errstate(invalid='ignore'):
        b = np.nanmean(a, axis=1).mean()
    area_avg = np.nan_to_num(b, nan=0.0)
    return area_avg


def calc_x_bound(ax1, ax2, ax3):
    xmax = max(ax1.get_xlim()[1], ax2.get_xlim()[1], ax3.get_xlim()[1])
    xmin = min(ax1.get_xlim()[0], ax2.get_xlim()[0], ax3.get_xlim()[0])
    return xmin, xmax


def area_avg_3d(var):
    """
    3D (z,y,x) mező területi átlaga rétegenként (z),
    NaN-ok figyelmen kívül hagyásával.
    """
    with np.errstate(invalid='ignore'):
        areaavg = np.nanmean((np.mean(var, axis=1)), axis=1)
    return areaavg


def area_avg_2d(var):
    """
    2D (y,x) mező y-irányú átlaga (soronként),
    NaN-ok figyelmen kívül hagyásával.
    """
    with np.errstate(invalid='ignore'):
        areaavg = np.nanmean(var, axis=1)
    return areaavg