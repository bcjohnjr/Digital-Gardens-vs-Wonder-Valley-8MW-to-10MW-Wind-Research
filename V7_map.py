from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pyproj import CRS,Transformer,Geod
R=Path(__file__).resolve().parent
d=pd.read_csv(R/'V5_node_capacity.csv').merge(pd.read_csv(R/'V5_node_coordinates.csv'),on='node',validate='one_to_one');d['id']=np.arange(1,len(d)+1)
tr=Transformer.from_crs('EPSG:4326',CRS.from_proj4('+proj=aeqd +lat_0=50 +lon_0=-121 +datum=WGS84 +units=m +no_defs'),always_xy=True)
X,Y=tr.transform(d.longitude,d.latitude);d['x']=np.array(X)/1000;d['y']=np.array(Y)/1000
fig,(ax,tab)=plt.subplots(1,2,figsize=(11,6.8),gridspec_kw={'width_ratios':[1.55,1]},layout='constrained');colors=['#19754d','#bf6523']
for lon in range(-123,-118):
 la=np.linspace(48.85,51.05,120);x,y=tr.transform(np.full_like(la,lon),la);ax.plot(np.array(x)/1000,np.array(y)/1000,color='.86',lw=.6,zorder=0);ax.text(x[-1]/1000,y[-1]/1000,f'{abs(lon)}°W',fontsize=8,ha='center',color='.35')
for lat in [49,50]:
 lo=np.linspace(-123,-118,160);x,y=tr.transform(lo,np.full_like(lo,lat));ax.plot(np.array(x)/1000,np.array(y)/1000,color='.55' if lat==49 else '.86',ls='--' if lat==49 else '-',lw=.8,zorder=0);ax.text(x[0]/1000,y[0]/1000,f'{lat}°N',fontsize=8,va='bottom',color='.35')
for phase,g in d.groupby('phase'):
 ax.plot(g.x,g.y,color=colors[phase-1],lw=1.6,label=f'Phase {phase}: conceptual links',zorder=2);ax.scatter(g.x,g.y,s=35,c=colors[phase-1],edgecolor='white',linewidth=.6,zorder=3)
for i,j in [(12,1),(12,3)]:
 g=d.set_index('id').loc[[i,j]];ax.plot(g.x,g.y,'--',color='#7753a4',lw=1.2,zorder=1,label='Conceptual fibre backbone' if j==1 else None)
off={1:(-10,9),2:(0,10),3:(0,10),4:(0,10),5:(8,7),6:(9,0),7:(19,13),8:(-21,-12),9:(10,0),10:(10,0),11:(10,0),12:(17,-13),13:(5,10),14:(-4,-13),15:(-7,-14),16:(0,12),17:(-11,6)}
for r in d.itertuples():
 dx,dy=off[r.id];ax.annotate(str(r.id),(r.x,r.y),xytext=(dx,dy),textcoords='offset points',ha='center',va='center',fontsize=9,fontweight='bold',color=colors[r.phase-1],bbox=dict(boxstyle='round,pad=.15',fc='white',ec='none',alpha=.9),arrowprops=dict(arrowstyle='-',color=colors[r.phase-1],lw=.5))
ax.set_aspect('equal');ax.set_xlim(-155,190);ax.set_ylim(-137,128);ax.set_xticks([]);ax.set_yticks([]);ax.set_title('Southern British Columbia | town-centre proxies',fontsize=12,weight='bold');ax.annotate('N',xy=(.94,.92),xytext=(.94,.82),xycoords='axes fraction',ha='center',arrowprops=dict(arrowstyle='-|>',lw=1.4))
x0,y0=-135,-126;ax.plot([x0,x0+100],[y0,y0],c='black',lw=1.7);ax.plot([x0,x0],[y0-2,y0+2],c='black');ax.plot([x0+100,x0+100],[y0-2,y0+2],c='black');ax.text(x0+50,y0+4,'100 km',ha='center',fontsize=9);ax.legend(loc='upper right',bbox_to_anchor=(1,-.015),fontsize=8,frameon=False)
inv=Transformer.from_crs(tr.target_crs,'EPSG:4326',always_xy=True);lon1,lat1=inv.transform(x0*1000,y0*1000);lon2,lat2=inv.transform((x0+100)*1000,y0*1000);dist=Geod(ellps='WGS84').inv(lon1,lat1,lon2,lat2)[2]/1000;assert abs(dist-100)<.1
# Numbered ledger avoids overlap, including closely clustered Fraser Valley municipalities.
tab.axis('off');tab.set_title('Nominal IT capacity (MW)',loc='left',fontsize=12,weight='bold');tab.text(.02,.94,'ID     Community                 MW',family='monospace',fontsize=10,weight='bold',transform=tab.transAxes)
for r in d.itertuples():
 y=.90-(r.id-1)*.043;tab.text(.02,y,f'{r.id:>2}    {r.display_name:<20} {r.IT_MW:>7.1f}',family='monospace',fontsize=10,color=colors[r.phase-1],transform=tab.transAxes)
tab.text(.02,.145,'Phase I: 1,820.3 MW  |  Phase II: 1,804.2 MW',fontsize=9,transform=tab.transAxes);tab.text(.02,.095,'Total: 3,624.5 MW   (787,934 residents)',fontsize=10,weight='bold',transform=tab.transAxes);tab.text(.02,.025,'Municipal proxies; links are conceptual, not surveyed.\nNo separately sized hydro anchors or terrain inferred.',fontsize=8,color='.3',transform=tab.transAxes)
fig.savefig(R/'V7_Figure_08_network_map.png',dpi=200);fig.savefig(R/'V7_Figure_08_network_map.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
print(f'Projected 100 km scale: geodesic {dist:.4f} km')
