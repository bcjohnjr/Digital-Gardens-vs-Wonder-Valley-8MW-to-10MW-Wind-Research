from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import subprocess,sys
R=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 fig.savefig(R/(name+'.png'),dpi=200,bbox_inches='tight');fig.savefig(R/(name+'.tif'),dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
s=pd.read_csv(R/'V81_dispatch_summary.csv');c=pd.read_csv(R/'V81_comparisons.csv');fig,axs=plt.subplots(1,2,figsize=(11,4.6),sharey=True);fig.subplots_adjust(left=.085,right=.98,top=.88,bottom=.29,wspace=.12)
for ax,stress,title in zip(axs,['central','combined_adverse'],['A. Central supply','B. Adverse supply + gas firming']):
 b=s[s.stress==stress];e=b[b.schedule=='evening'];m=pd.concat([e[e.uptake==0],b[b.schedule=='managed']]).sort_values('uptake');ax.plot(e.uptake*100,e.DBC_net_Mt,'o-',color='#a36b1b',label='DBC evening charging');ax.plot(m.uptake*100,m.DBC_net_Mt,'o-',color='#19754d',label='DBC managed charging');q=c[(c.stress==stress)&(c.CCS==100)];q=pd.concat([q[(q.uptake==0)&(q.schedule=='evening')],q[q.schedule=='managed']]);
 for scheme,bg,label,color,ls in [('matched',1,'WV 100% CCS, matched services','#743c9b','--'),('programme-specific',0,'WV 100% CCS, no parallel programme','#a42f39','-.'),('independent transition',.5,'WV 100% CCS, 50% independent transition','#3e6e9a',':')]:
  p=q[(q.comparison==scheme)&(q.background_share==bg)].sort_values('uptake');ax.plot(p.uptake*100,p.WV_Mt,ls=ls,color=color,lw=2,label=label)
 ax.set_title(title);ax.set_xlabel('Eligible combustion vehicles replaced (%)');ax.set_xticks([0,25,50,75,100]);ax.grid(axis='y',alpha=.2);ax.set_ylim(-.35,1.85);ax.axhline(0,color="0.5",lw=.7)
axs[0].set_ylabel('Conditional partial net Mt CO₂e/year');handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,frameon=False,fontsize=9);save(fig,'V81_Figure_09_community_carbon')
