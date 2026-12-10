from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import subprocess,sys
R=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
 fig.savefig(R/(name+'.png'),dpi=200,bbox_inches='tight');fig.savefig(R/(name+'.tif'),dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained');x=np.arange(3);ax.bar(x-.18,[231.8,386.5,541.3],.36,label='Final in-kind value');ax.bar(x+.18,[593.595,633.319,684.640],.36,label='Historical selected costs');ax.scatter([1.18],[607.262],marker='D',s=60,color='black',label='Repriced central costs');ax.set(xticks=x,xticklabels=['Low','Central','High'],ylabel='C$ million/year',title='Community value is not cash revenue');ax.legend(fontsize=9,loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False);save(fig,'V7_Figure_03_native')
subprocess.run([sys.executable,str(R/'V7_map.py')],check=True)
s=pd.read_csv(R/'V7_dispatch_summary.csv');c=pd.read_csv(R/'V7_comparisons.csv');fig,axs=plt.subplots(1,2,figsize=(11,4.6),sharey=True);fig.subplots_adjust(left=.085,right=.98,top=.88,bottom=.29,wspace=.12)
for ax,stress,title in zip(axs,['central','combined_adverse'],['A. Central supply','B. Adverse supply + gas firming']):
 b=s[s.stress==stress];e=b[b.schedule=='evening'];m=pd.concat([e[e.uptake==0],b[b.schedule=='managed']]).sort_values('uptake');ax.plot(e.uptake*100,e.DBC_net_Mt,'o-',color='#a36b1b',label='DBC evening charging');ax.plot(m.uptake*100,m.DBC_net_Mt,'o-',color='#19754d',label='DBC managed charging');q=c[(c.stress==stress)&(c.CCS==100)];q=pd.concat([q[(q.uptake==0)&(q.schedule=='evening')],q[q.schedule=='managed']]);
 for scheme,bg,label,color,ls in [('matched',1,'WV 100% CCS, matched services','#743c9b','--'),('programme-specific',0,'WV 100% CCS, no parallel programme','#a42f39','-.'),('independent transition',.5,'WV 100% CCS, 50% independent transition','#3e6e9a',':')]:
  p=q[(q.comparison==scheme)&(q.background_share==bg)].sort_values('uptake');ax.plot(p.uptake*100,p.WV_Mt,ls=ls,color=color,lw=2,label=label)
 ax.set_title(title);ax.set_xlabel('Eligible combustion vehicles replaced (%)');ax.set_xticks([0,25,50,75,100]);ax.grid(axis='y',alpha=.2);ax.set_ylim(0,1.85)
axs[0].set_ylabel('Conditional partial net Mt CO₂e/year');handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.015),ncol=2,frameon=False,fontsize=9);save(fig,'V7_Figure_09_community_carbon')
