#%%
import xarray as xr
import pandas as pd
import numpy as np
# import proplot as pplot
import matplotlib.pyplot as plt
import cmaps
import matplotlib as mpl
#import cnmaps

import cartopy.crs as ccrs
import cartopy.feature as cfeature

import cartopy.io.shapereader as shpreader
from cartopy.feature import ShapelyFeature
from matplotlib.colors import ListedColormap
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import metpy.calc as mpcalc
from metpy.units import units
import scipy.signal
import warnings
from scipy import stats
warnings.filterwarnings('ignore')
# %%
ds = xr.open_dataset('/home/Fujian/hwjstu/Students/Fenghuiting/code/Hua/TP_regression/data_ERA5/500hPa/500hPa_z_amo_lanczos.nc', decode_times=False)
amo_stand = np.loadtxt('/home/Fujian/hwjstu/Students/Fenghuiting/code/Hua/TP_regression/AMO Index.txt')
pc1_index = np.loadtxt('/home/Fujian/hwjstu/Students/Fenghuiting/code/Hua/TP_regression/pc1 Index.txt')

lon = ds.lon.values
lat = ds.lat.values
z500 = ds.z_amo_smth.values
z500_mean = np.nanmean(z500, axis=0)
# z500 = z500 - z500_mean[np.newaxis, ...]
z500_detrend = z500
xiabiao = np.isnan(z500)
z500[xiabiao] = 0
z500_detrend = scipy.signal.detrend(z500, axis=0, type='linear', overwrite_data=False)
z500_detrend[xiabiao] = np.nan
z500_detrend = z500_detrend + z500_mean[np.newaxis, ...]

b_z = np.zeros((z500_detrend.shape[1], z500_detrend.shape[2]))
p_z = np.zeros((z500_detrend.shape[1], z500_detrend.shape[2]))
b_z_pc1 = np.zeros((z500_detrend.shape[1], z500_detrend.shape[2]))
p_z_pc1 = np.zeros((z500_detrend.shape[1], z500_detrend.shape[2]))
for i in np.arange(z500_detrend.shape[1]):
    for j in np.arange(z500_detrend.shape[2]):
        b_z[i, j],_,_,p_z[i, j],_= stats.linregress(amo_stand[40:], z500_detrend[:, i, j])
        b_z_pc1[i, j],_,_,p_z_pc1[i, j],_= stats.linregress(pc1_index[39:], z500_detrend[:, i, j])
# %%
u500 = xr.open_dataset('/home/Fujian/hwjstu/Students/Fenghuiting/code/Hua/TP_regression/data_ERA5/500hPa/500hPa_u_amo_lanczos.nc', decode_times=False)
v500 = xr.open_dataset('/home/Fujian/hwjstu/Students/Fenghuiting/code/Hua/TP_regression/data_ERA5/500hPa/500hPa_v_amo_lanczos.nc', decode_times=False)

u = u500.u_amo_smth.values
v = v500.v_amo_smth.values
u_mean = np.nanmean(u, axis=0)
v_mean = np.nanmean(v, axis=0)
# u = u - u_mean[np.newaxis, ...]
# v = v - v_mean[np.newaxis, ...]
u_detrend = u
v_detrend = v

xiabiao_u = np.isnan(u)
u[xiabiao_u] = 0
xiabiao_v = np.isnan(v)
v[xiabiao_v] = 0
u_detrend = scipy.signal.detrend(u, axis=0, type='linear', overwrite_data=False)
v_detrend = scipy.signal.detrend(v, axis=0, type='linear', overwrite_data=False)
u_detrend[xiabiao_u] = np.nan
v_detrend[xiabiao_v] = np.nan
u_detrend = u_detrend + u_mean[np.newaxis, ...]
v_detrend = v_detrend + v_mean[np.newaxis, ...]

u_b = np.zeros((u_detrend.shape[1], u_detrend.shape[2]))
v_b = np.zeros((v_detrend.shape[1], v_detrend.shape[2]))
u_p = np.zeros((u_detrend.shape[1], u_detrend.shape[2]))
v_p = np.zeros((v_detrend.shape[1], v_detrend.shape[2]))
u_b_pc1 = np.zeros((u_detrend.shape[1], u_detrend.shape[2]))
v_b_pc1 = np.zeros((v_detrend.shape[1], v_detrend.shape[2]))
u_p_pc1 = np.zeros((u_detrend.shape[1], u_detrend.shape[2]))
v_p_pc1 = np.zeros((v_detrend.shape[1], v_detrend.shape[2]))
for i in np.arange(u_detrend.shape[1]):
    for j in np.arange(u_detrend.shape[2]):
        u_b[i, j],_,_,u_p[i, j],_= stats.linregress(amo_stand[40:], u_detrend[:, i, j])
        v_b[i, j],_,_,v_p[i, j],_= stats.linregress(amo_stand[40:], v_detrend[:, i, j])
        u_b_pc1[i, j],_,_,u_p_pc1[i, j],_= stats.linregress(pc1_index[39:], u_detrend[:, i, j])
        v_b_pc1[i, j],_,_,v_p_pc1[i, j],_= stats.linregress(pc1_index[39:], v_detrend[:, i, j])
# %%
u_clim = xr.open_dataset('/home/Fujian/hwjstu/Students/Fenghuiting/code/Hua/TP_regression/data_ERA5/500hPa/500hPa_u_JJA_clim_lanczos.nc', decode_times=False)
v_clim = xr.open_dataset('/home/Fujian/hwjstu/Students/Fenghuiting/code/Hua/TP_regression/data_ERA5/500hPa/500hPa_v_JJA_clim_lanczos.nc', decode_times=False)

u_clim_mean = u_clim.u_JJA_clim_smth.values
v_clim_mean = v_clim.v_JJA_clim_smth.values


xiabiao_uclim = np.isnan(u_clim_mean)
u_clim_mean[xiabiao_uclim] = 0
xiabiao_vcim = np.isnan(v_clim_mean)
v_clim_mean[xiabiao_vcim] = 0

u_clim_detrend = scipy.signal.detrend(u_clim_mean, axis=0, type='linear', overwrite_data=False)
v_clim_detrend = scipy.signal.detrend(v_clim_mean, axis=0, type='linear', overwrite_data=False)
u_clim_detrend[xiabiao_uclim] = np.nan
v_clim_detrend[xiabiao_vcim] = np.nan
u_clim_detrend = u_clim_detrend + u_clim_mean
v_clim_detrend = v_clim_detrend + v_clim_mean

u_clim_detrend = np.nanmean(u_clim_detrend, axis=0)
v_clim_detrend = np.nanmean(v_clim_detrend, axis=0)
# %%
def T_N_wave(u_c,v_c,za,lat,lon):
    a=6400000 #地球半径
    omega=7.292e-5 #自转角速度
    lev = 200/1000#p/p0
    
    dlon=(np.gradient(lon)*np.pi/180.0).reshape((1,-1))
    dlat=(np.gradient(lat)*np.pi/180.0).reshape((-1,1))
    coslat = (np.cos(np.array(lat)*np.pi/180)).reshape((-1,1))
    sinlat = (np.sin(np.array(lat)*np.pi/180)).reshape((-1,1))

    #计算科氏力
    f=np.array(2*omega*np.sin(lat*np.pi/180.0)).reshape((-1,1))
    #计算|U|
    wind = np.sqrt(u_c**2+v_c**2)
    
    #计算括号外的参数，a^2可以从括号内提出
    c=(lev)*coslat/(2*a*a*wind)
    #Φ`
    za = za
    #Ψ`
    streamf = 9.8*za/f

    #计算各个部件，难度在于二阶导，变量的名字应该可以很容易看出我是在计算哪部分
    dzdlon = np.gradient(streamf,axis = 1)/dlon
    ddzdlonlon = np.gradient(dzdlon,axis = 1)/dlon
    dzdlat = np.gradient(streamf,axis = 0)/dlat
    ddzdlatlat = np.gradient(dzdlat,axis = 0)/dlat
    ddzdlatlon = np.gradient(dzdlat,axis = 1)/dlon

    #这是X,Y分量共有的部分
    x_tmp = dzdlon*dzdlon-streamf*ddzdlonlon#圈1
    y_tmp = dzdlon*dzdlat-streamf*ddzdlatlon#圈2
    #计算两个分量
    fx = c * ((u_c/coslat/coslat)*x_tmp+ v_c*y_tmp/coslat)
    fy = c * ((u_c/coslat)*y_tmp+ v_c*x_tmp)

    magU = np.sqrt(fx ** 2 + fy ** 2)
    mask_index = np.where(magU <= 0.01)
    fx[mask_index] = np.nan
    fy[mask_index] = np.nan

    return fx,fy
fx_amo,fy_amo = T_N_wave(u_clim_detrend,v_clim_detrend,b_z,lat,lon)
fx_pc1,fy_pc1 = T_N_wave(u_clim_detrend,v_clim_detrend,b_z_pc1,lat,lon)

# %%
from cartopy.util import add_cyclic_point
cycle_b_z, cycle_lon = add_cyclic_point(b_z, coord=lon)
cycle_p_z, cycle_lon = add_cyclic_point(p_z, coord=lon)
cycle_b_z_pc1, cycle_lon = add_cyclic_point(b_z_pc1, coord=lon)
cycle_p_z_pc1, cycle_lon = add_cyclic_point(p_z_pc1, coord=lon)
cycle_lon, cycle_lat = np.meshgrid(cycle_lon, lat)
# %%
import matplotlib.patheffects as path_effects
from matplotlib.font_manager import FontProperties
levels=np.arange(-8,11, 1)
print(levels)
print(levels.shape)
cmap=cmaps.BlueWhiteOrangeRed  #引用NCL的colormap
list_cmap1=cmap(np.linspace(0,0.4,8))#表示从蓝色到白色的渐变                                      
list_cmap2=cmap(np.linspace(0.55,1,11))   #表示从白色到红色的渐变    
new_color_list=np.vstack((list_cmap1,list_cmap2))                                          
new_cmap=ListedColormap(new_color_list,name='new_cmap') 
new_cmap 
norm=mpl.colors.BoundaryNorm(levels,new_cmap.N)#生成索引

font = FontProperties(size=12, family='Times New Roman', weight='bold')

fig = plt.figure(figsize = [15,10],dpi = 700)
ax = fig.add_axes([0.2,0.42,0.5,0.5], projection=ccrs.PlateCarree())

#print(ax)
ax.set_extent([-80,150,10,80],crs = ccrs.PlateCarree())
ax.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=1.2)  #加载分辨率为50的海岸线
ax.add_feature(cfeature.LAKES.with_scale('110m'),edgecolor='k',facecolor='white',linewidth=1.2)  #加载分辨率为50的湖泊
ax.set_xticks(np.arange(-80, 150+1, 30), crs=ccrs.PlateCarree())#在此处修改经纬度
ax.set_yticks(np.arange(10, 80+1, 20), crs=ccrs.PlateCarree())
lon_formatter = LongitudeFormatter(number_format='.0f',degree_symbol='',dateline_direction_label=True)
lat_formatter = LatitudeFormatter(number_format='.0f',degree_symbol='')
ax.xaxis.set_major_formatter(lon_formatter)
ax.yaxis.set_major_formatter(lat_formatter)
ax.spines['geo'].set_linewidth(2)
# ax.set_ylabel('Latitude')
# ax.grid(linewidth=0.6, color='k', alpha=0.45, linestyle='--')#内部经纬度
ax.tick_params(axis='both',which='major',labelsize=12,direction='in',length=6,width=2,right=True,top=True,pad=8)
ax.tick_params(axis='both',which='minor',labelsize=6,direction='in',length=4,width=1.4,right=True,top=True,pad=8)


mesh = ax.contourf(cycle_lon, cycle_lat,cycle_b_z,transform=ccrs.PlateCarree(),cmap=new_cmap,levels=levels,norm=norm,extend='both')#,extend='both',levels=np.arange(-20,21,5)，shading='auto', vmin=vmin, vmax=vmax

# 对通过90%显著性检验的区域进行标记，即将p=0-0.1的区域标记为白色
#c1b = ax.contourf(olon, olat, cycle_p_z_amo,[0,0.01,1], zorder=1,hatches=['....', None],colors="None", transform=ccrs.PlateCarree())
step = 5
# lat[20:111]:-20-70N 
wind = ax.quiver(lon[::step],lat[10:111:step],u_b[10:111,:][::step,::step], v_b[10:111,:][::step,::step] ,
                   scale = 15,color='k',width=0.002,headwidth=3, transform=ccrs.PlateCarree()) 
ax.quiverkey(wind, X=0.92, Y=1.05, U=0.5,label=r'0.5m/s', labelpos='E',coordinates='axes',
             fontproperties=font)#{'size':12, 'family':'Times New Roman','weight':'bold'}
shp_path = r'/home/Fujian/hwjstu/Students/Fenghuiting/data/tools/qingzang_boundary.shp'
reader = shpreader.Reader(shp_path)
for record in reader.records():
   ax.add_geometries(record.geometry, crs=ccrs.PlateCarree(), facecolor='none', edgecolor='blue', linewidth=1.2)
# tep = 5

# #lat[20:61]
# flux = ax.quiver(lon[::tep], lat[10:78:tep], fx_amo[10:78, :][::tep, ::tep], 
#                  fy_amo[10:78, :][::tep, ::tep], pivot='mid', scale=0.6, 
#                  color='b', width=0.005, headwidth=3, transform=ccrs.PlateCarree())
# ax.quiverkey(flux, X=0.75, Y=1.05, U=0.02, label=r'$0.02 m^2/s^2$', labelpos='E', 
#              coordinates='axes', fontproperties=font)#{'size': 12, 'family': 'Times New Roman', 'weight': 'bold'})
# flux.set_path_effects([path_effects.PathPatchEffect(edgecolor='w', facecolor='b', linewidth=0.3)])

ax.set_title('(b) Reg.500hgt.uv.onto AMO',loc='left',fontsize=15,weight='bold')#levels=np.arange(-20,21,5)



ax2 = fig.add_axes([0.2,0.72,0.5,0.5], projection=ccrs.PlateCarree())

#print(ax)
ax2.set_extent([-80,150,10,80],crs = ccrs.PlateCarree())
ax2.add_feature(cfeature.COASTLINE.with_scale('50m'), linewidth=1.2)  #加载分辨率为50的海岸线
ax2.add_feature(cfeature.LAKES.with_scale('110m'),edgecolor='k',facecolor='white',linewidth=1.2)  #加载分辨率为50的湖泊
ax2.set_xticks(np.arange(-80, 150+1, 30), crs=ccrs.PlateCarree())#在此处修改经纬度
ax2.set_yticks(np.arange(10, 80+1, 20), crs=ccrs.PlateCarree())
lon_formatter = LongitudeFormatter(number_format='.0f',degree_symbol='',dateline_direction_label=True)
lat_formatter = LatitudeFormatter(number_format='.0f',degree_symbol='')
ax2.xaxis.set_major_formatter(lon_formatter)
ax2.yaxis.set_major_formatter(lat_formatter)
ax2.spines['geo'].set_linewidth(2)
# ax.set_ylabel('Latitude')
# ax.grid(linewidth=0.6, color='k', alpha=0.45, linestyle='--')#内部经纬度
ax2.tick_params(axis='both',which='major',labelsize=12,direction='in',length=6,width=2,right=True,top=True,pad=8)
ax2.tick_params(axis='both',which='minor',labelsize=6,direction='in',length=4,width=1.4,right=True,top=True,pad=8)

mesh2 = ax2.contourf(cycle_lon, cycle_lat,cycle_b_z_pc1,transform=ccrs.PlateCarree(),cmap=new_cmap,levels=levels,norm=norm,extend='both')#,extend='both',levels=np.arange(-20,21,5)，shading='auto', vmin=vmin, vmax=vmax

#对通过90%显著性检验的区域进行标记，即将p=0-0.1的区域标记为白色
#c1b = ax2.contourf(olon, olat, cycle_p_z_pc1,[0,0.01,1], zorder=1,hatches=['....', None],colors="None", transform=ccrs.PlateCarree())
step = 5
#lat[20:111]:-20-70N 
wind2 = ax2.quiver(lon[::step],lat[20:111:step],u_b_pc1[20:111,:][::step,::step], v_b_pc1[20:111,:][::step,::step] ,
                   scale = 15,color='k',width=0.002,headwidth=3, transform=ccrs.PlateCarree()) 
ax2.quiverkey(wind2, X=0.92, Y=1.05, U=0.5,label=r'0.5m/s', labelpos='E',
              coordinates='axes',fontproperties={'size':12, 'family':'Times New Roman','weight':'bold'})
shp_path = r'/home/Fujian/hwjstu/Students/Fenghuiting/data/tools/qingzang_boundary.shp'
reader = shpreader.Reader(shp_path)
for record in reader.records():
   ax2.add_geometries(record.geometry, crs=ccrs.PlateCarree(), facecolor='none', edgecolor='blue', linewidth=1.2)

# tep = 5

# #lat[20:61]
# flux2 = ax2.quiver(lon[::tep], lat[10:78:tep], fx_pc1[10:78, :][::tep, ::tep], 
#                    fy_pc1[10:78, :][::tep, ::tep], pivot='mid', scale=0.6, 
#                    color='b', width=0.005, headwidth=3, transform=ccrs.PlateCarree())

# ax2.quiverkey(flux2, X=0.75, Y=1.05, U=0.02, label=r'$0.02m^2/s^2$', labelpos='E', 
#               coordinates='axes', fontproperties={'size': 12, 'family': 'Times New Roman', 'weight': 'bold'})
# flux2.set_path_effects([path_effects.PathPatchEffect(edgecolor='w', facecolor='b', linewidth=0.3)])

ax2.set_title('(a) Reg.500hgt.uv.onto PC1',loc='left',fontsize=15,weight='bold')#levels=np.arange(-20,21,5)


ax_cb=fig.add_axes([0.32,0.48,0.25,0.02])  
ticklabels = ['-8','','-6','','-4','','-2','','0','','2','','4','','6','','8','','']
fc2=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=new_cmap),cax=ax_cb,format='%.2g',
ticks=[-8,-7,-6,-5,-4,-3,-2,-1,0,1,2,3,4,5,6,7,8,9,10],orientation='horizontal')#,extendrect=True,extend='both',extendfrac='auto')  #extend='both',extendfrac='auto',drawedges=True,extendrect=True,, label='new cmap' ,extend='both',
fc2.set_ticklabels(ticklabels)
fc2.ax.tick_params(which='major',direction='in',labelsize=15,length=15,color='k',width=2)#-10,-9,-8,-7,-6,-5,
fc2.outline.set_linewidth(2.5)

# plt.savefig(r'/home/Fujian/hwjstu/Students/Fenghuiting/code/Hua/TP_regression/Regression500hPa_hgt.uv.jpg',
#             pad_inches=0.1,bbox_inches='tight',dpi=600)
# %%
