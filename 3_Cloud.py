#IMPORT
import time
start_time = time.time()
import numpy as np
import pandas as pd
import netCDF4 as nc
import glob as g
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib import gridspec
from matplotlib.cm import ScalarMappable
import matplotlib.colors as colors
import cartopy.crs as ccrs
import cartopy.feature as cf
import matplotlib
import time
import Calc
print("\nImport finished --- %s seconds ---" % (time.time() - start_time))

matplotlib.use("ps")

#PREPROCESS
dirnum = "10"
nme = "3_QCLOUD_9_TU__P2C2_08_01"
nt = 15
jp = 237
ip = 242

#j = slice(217,257) #237
#i = slice(272,312) #242 
mp = 25 #middle point of the slices

rg = 25
j = slice(jp-rg,jp+rg) #237
i = slice(ip-rg,ip+rg) #242 
#Location of wrf files
fls = sorted(g.glob('/home/laszlo.elemer/data/hto_pecs/hto/'+dirnum+'/wrf*'))

print("\nPreprocess finished --- %s seconds ---" % (time.time() - start_time))

#READ
#Read 3d data nc files
ds = nc.MFDataset(fls)

p_raw = ds.variables['P'][nt,:,j,i]
pb_raw = ds.variables['PB'][nt,:,j,i]
t_raw = ds.variables['T'][nt,:,j,i]

qv = ds.variables['QVAPOR'][nt,:,j,i]
qv_hto = ds.variables['QVAPOR_HTO'][nt,:,j,i]
refl = ds.variables['RAINNC'][nt,:,:]
rn = ds.variables['RAINNC'][:,:,:]

qv0 = ds.variables['QVAPOR'][0,:,jp-2:jp+2,ip-2:ip+2]
qv_hto0 = ds.variables['QVAPOR_HTO'][0,:,jp-2:jp+2,ip-2:ip+2]

qc = ds.variables['QCLOUD'][nt,:,j,i]
qi = ds.variables['QICE'][nt,:,j,i]
qg = ds.variables['QGRAUP'][nt,:,j,i]           # nálad így szerepel a név
qs = ds.variables['QSNOW'][nt,:,j,i]
qr = ds.variables['QRAIN'][nt,:,j,i]

qc_hto = ds.variables['QCLOUD_HTO'][nt,:,j,i]
qi_hto= ds.variables['QICE_HTO'][nt,:,j,i]
qg_hto = ds.variables['QGRAUPEL_HTO'][nt,:,j,i] # itt GRAUPEL a név
qs_hto= ds.variables['QSNOW_HTO'][nt,:,j,i]
qr_hto = ds.variables['QRAIN_HTO'][nt,:,j,i]

ph = ds.variables['PH'][nt,:,j,i]
phb = ds.variables['PHB'][nt,:,j,i]
hgt_raw = ds.variables['HGT'][nt,j,i]

xlon = ds.variables['XLONG'][nt,:,:]
xlat = ds.variables['XLAT'][nt,:,:]

print("\nRead finished --- %s seconds ---" % (time.time() - start_time))

#CALCULATION
g = 9.80665 #standard gravity
height = 16000

#Calc temp
t = Calc.calc_t(p_raw,pb_raw,t_raw)

#Calc height
hgt_all = Calc.calc_hgt(ph,phb)
z = np.where(hgt_all > height)[0][0]+2

hgt = hgt_all[:z,:,:]

#X for fill the terrain contour
x1 = np.tile(xlon[jp,i],(len(ph[:z,0]),1)) #west-east | i slice
x2 = np.tile(xlon[jp,i],(len(ph[:z,0]),1)) #west-east | i slice

# HTO mezők a felső paneleken: QSNOW-hez
hto = qc_hto[:z,:,:]
# Alsó panelek referencia (vapor)
hto0 = qv_hto0[:z,:,:]

# TU számítás
tu  = Calc.calc_tu(qc_hto, qc)   # TU QCLOUD-re
tu  = tu[:z,:,:]
tu0 = Calc.calc_tu(qv_hto0, qv0) # alsó panelek: vapor TU
tu0 = tu0[:z,:,:]

# Küszöböléshez segédfüggvény
def mp_0_small(data):
    a = lambda x: x if x > 1e-7 else 0.
    return a(data)
mp_0_v = np.vectorize(mp_0_small)

# Fekete kontúr: összhidrometeor (felhő + jég + graupel + hó)
ccontour = mp_0_v(qc[:z,:] + qi[:z,:] + qg[:z,:] + qs[:z,:])

# 🔴 Piros kontúr: releváns hidrometeor = QCLOUD
rel_contour = mp_0_v(qc[:z,:])

#reflectivity
dbz = np.where(refl < -10, np.nan, refl)

#Calc 0 °C line
t01 = t[:z, mp, :] - 273.15

print("\nCalculation finished --- %s seconds ---" % (time.time() - start_time))

#VISUALIZATION
fig = plt.figure(figsize=(8.8,6.8), dpi=800)
gs = gridspec.GridSpec(2, 2, height_ratios=[1,1], width_ratios=[0.1,1]) 
ax1 = plt.subplot(gs[0,1])
ax2 = plt.subplot(gs[1,1])
ax3 = plt.subplot(gs[0,0])
ax4 = plt.subplot(gs[1,0])

#Plotting
tumax = max(tu[:40, mp, :].max(), tu[:40, :, mp].max())

def vis1(ax, x, y, z1, cloud_contour, rel_contour, hgt):
    xz1 = hgt   # height of terrain
    xz2 = hgt*0 # 0 line

    vis1 = ax.pcolormesh(x, y, z1,
                         norm=colors.LogNorm(vmin=1, vmax=10000),
                         shading='gouraud', cmap='jet')

    # Fekete kontúr: összhidrometeor
    c1 = ax.contour(x, y, cloud_contour, [1e-7, 1e-3], colors='k', linewidths=0.8)
    fmt1 = ticker.LogFormatterMathtext(); fmt1.create_dummy_axis()
    ax.clabel(c1, fontsize=7, inline=True, fmt=fmt1)

    # 🔴 Piros kontúr: QSNOW
    c2 = ax.contour(x, y, rel_contour, [1e-7, 1e-3], colors='r', linewidths=0.8)
    fmt2 = ticker.LogFormatterMathtext(); fmt2.create_dummy_axis()
    ax.clabel(c2, fontsize=7, inline=True, fmt=fmt2)

    ax.fill_between(x[0,:], xz1, xz2, color='black')
    plt.colorbar(vis1, ax=ax)

def vis2(ax, x, y, z1, cloud_contour, rel_contour, hgt):
    xz1 = hgt
    xz2 = hgt*0

    vis1 = ax.pcolormesh(x, y, z1,
                         norm=colors.LogNorm(vmin=1e-22, vmax=1e-18),
                         shading='gouraud', cmap='jet')

    # Fekete kontúr: összhidrometeor
    c1 = ax.contour(x, y, cloud_contour, [1e-7, 1e-3], colors='k', linewidths=0.8)
    fmt1 = ticker.LogFormatterMathtext(); fmt1.create_dummy_axis()
    ax.clabel(c1, fontsize=7, inline=True, fmt=fmt1)

    # 🔴 Piros kontúr: QRAIN
    c2 = ax.contour(x, y, rel_contour, [1e-7, 1e-3], colors='r', linewidths=0.8)
    fmt2 = ticker.LogFormatterMathtext(); fmt2.create_dummy_axis()
    ax.clabel(c2, fontsize=7, inline=True, fmt=fmt2)

    ax.fill_between(x[0,:], xz1, xz2, color='black')
    plt.colorbar(vis1, ax=ax)

def axdetails(ax, ylab, xlab, form, vline):
    ax.grid(alpha=0.4)
    ax.set_ylabel(ylab)
    ax.set_xlabel(xlab)
    ax.axvline(vline, color='black', alpha=0.75, lw=1, ls='dashed')
    ax.set_ylim(0, height)
    ax.get_yaxis().set_visible(False)
    formatter = ticker.FormatStrFormatter('%1.2f' + form)
    ax.xaxis.set_major_formatter(formatter)

from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# AX 1 | West-East Cross Section with Cloud Contour and 0°C Isotherm
vis1(ax1, x1, hgt[:, mp, :], tu[:, mp, :],
     ccontour[:, mp, :], rel_contour[:, mp, :], hgt_raw[mp, :])
contour_0c = ax1.contour(x1, hgt[:, mp, :], t[:z, mp, :] - 273.15,
                         levels=[0], colors="black", linestyles='dashed', linewidths=2)
ax1.clabel(contour_0c, fmt="0°C", inline=True, fontsize=7)
axdetails(ax1, "Height [m]", "Longitude", "°", xlon[jp, ip])

# AX 2 | West-East Cross Section with Cloud Contour and 0°C Isotherm
vis2(ax2, x2, hgt[:, mp, :], hto[:, mp, :],
     ccontour[:, mp, :], rel_contour[:, mp, :], hgt_raw[mp, :])
contour_0c = ax2.contour(x2, hgt[:, mp, :], t[:z, mp, :] - 273.15,
                         levels=[0], colors="black", linestyles='dashed', linewidths=2)
ax2.clabel(contour_0c, fmt="0°C", inline=True, fontsize=7)
axdetails(ax2, "", "West-East", "°", xlon[jp, ip])

#AX 3 | west-east | according to i slice | j is a single point
hgt0 = hgt[:, mp, mp-2:mp+2]
vis3 = ax3.pcolormesh([0,1,2,3], hgt0, tu0[:, 2, :],
                      norm=colors.LogNorm(vmin=5, vmax=10000),
                      shading='gouraud', cmap='jet')
ax3.set_ylabel("Height [m]")
ax3.get_xaxis().set_visible(False)
ax3.set_ylim(0, 16000)
ax3.set_title("TU", fontsize=9)

#AX 4 | west-east | according to i slice | j is a single point
vis4 = ax4.pcolormesh([0, 1, 2, 3], hgt0, hto0[:, 2, :],
                      cmap='jet', norm=colors.LogNorm(vmin=1e-22, vmax=1e-18),
                      shading='gouraud')
ax4.set_ylabel("Height [m]")
ax4.get_xaxis().set_visible(False)
ax4.set_ylim(0, 16000)
ax4.set_title("HTO", fontsize=9)

#Title
name = fls[nt][-19:]
fig.suptitle(name + ' CLOUD WATER', fontsize=14)
print("\nVisualization finished --- %s seconds ---" % (time.time() - start_time))

#SAVE FIGURE
plt.tight_layout()
plt.savefig(nme + '_' + str(nt) + '_radarlike.jpg')
plt.close()
print("\nProgram finished --- %s seconds ---" % (time.time() - start_time))
exit()