from pathlib import Path
import pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,numpy as np
from PIL import Image
R=Path(__file__).resolve().parent
c=pd.read_csv(R/'V6_carbon_comparison.csv');c=c[(c['comparison']=='programme-specific')&(c['size']=='17-community')&(c.WV_heat_credit_fraction==1)]
fig,axes=plt.subplots(1,2,figsize=(11,4.7),sharey=True)
for ax,stress,title in zip(axes,['central','combined_adverse'],['A. Central supply','B. Adverse supply + gas firming']):
 d=c[(c.stress==stress)&(c.CCS_percent==100)].set_index('scenario').loc[['V5_no_EV','low','central','high']]
 x=np.arange(4);bars=ax.bar(x,d.DBC_Mt_y,color=['#687788','#D8A44D','#277F73','#155E75'],width=.63)
 ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9);ax.axhline(d.WV_Mt_y.iloc[0],color='#9A3434',linestyle='--',linewidth=1.6)
 ax.set_xticks(x,['V5\nreference','Low','Central','High']);ax.set_title(title,fontsize=12,weight='bold',pad=10);ax.set_ylim(0,2.18);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Conditional partial net emissions (Mt CO₂e/year)');fig.suptitle('17-community programme: comparison with idealised 100% CCS',fontsize=15,weight='bold',y=.98)
fig.legend(handles=[plt.Line2D([0],[0],color='#9A3434',linestyle='--',label='Wonder Valley, 100% CCS + full equivalent heat credit')],loc='lower center',bbox_to_anchor=(.5,.015),frameon=False,fontsize=10)
fig.subplots_adjust(left=.09,right=.98,bottom=.22,top=.81,wspace=.16)
fig.savefig(R/'V6_Figure_09_community_carbon.png',dpi=180);fig.savefig(R/'V6_Figure_09_community_carbon.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
