from pathlib import Path
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
def save(fig,n):
    name=f'V5_Figure_{n:02d}_'+('native' if n<6 else 'commercial')
    fig.savefig(P/(name+'.png'),dpi=200,bbox_inches='tight');fig.savefig(P/(name+'.tif'),dpi=600,bbox_inches='tight',pil_kwargs={'compression':'tiff_lzw'});plt.close(fig)
q=pd.read_csv(P/'V5_capture_sensitivity.csv').iloc[0];fig,ax=plt.subplots(2,1,figsize=(8,6.6),layout='constrained'); labs=['DBC','WV: no CCS','WV: 90% CCS','WV: 95% CCS','WV: 100% CCS'];x=np.arange(5);n=[q.DBC_net_Mt_y,q.WV_0_net_Mt_y,q.WV_90_net_Mt_y,q.WV_95_net_Mt_y,q.WV_100_net_Mt_y];g=np.array(n)+.496687328;ax[0].bar(x-.18,g,.36,label='Gross partial');ax[0].bar(x+.18,n,.36,label='Conditional net');ax[0].set_xticks(x,labs);ax[0].set_ylabel('Mt CO₂e/year');ax[0].legend();ax[0].set_title('A. Matched electricity and heat service');direct=[12.597,12.597*1.15*.10,12.597*1.15*.05,0];meth=g[1:]-direct;ax[1].bar(x[1:],direct,label='Direct gas CO₂');ax[1].bar(x[1:],meth,bottom=direct,label='Upstream methane proxy');ax[1].set_xticks(x[1:],labs[1:]);ax[1].set_ylabel('Mt CO₂e/year');ax[1].set_title('B. Wonder Valley gas and hypothetical capture scenarios');ax[1].legend();save(fig,1)
fig,ax=plt.subplots(figsize=(7,3.7),layout='constrained');ax.plot([.5,1,1.5,2],[4.9975,8.8891,9.995,9.995],marker='o');ax.axhline(9.995,ls='--',label='Target 9.995 TWh/year');ax.set(xlabel='Heat plant capacity / mean thermal demand',ylabel='Useful heat (TWh/year)',title='Symmetrical thermal sizing screen');ax.legend();save(fig,2)
fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained');x=np.arange(3);ax.bar(x-.18,[231.8,386.5,541.3],.36,label='Final in-kind value');ax.bar(x+.18,[593.595,633.319,684.640],.36,label='Historical selected costs');ax.scatter([1.18],[607.262],marker='D',s=60,color='black',label='Repriced central costs');ax.set(xticks=x,xticklabels=['Low','Central','High'],ylabel='C$ million/year',title='Community value is not cash revenue');ax.legend(fontsize=9);save(fig,3)
fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained');x=np.arange(5);ax.bar(x-.18,[15.7275,21.3824,95.5567,15.7677,109.9488],.36,label='DBC reference');ax.bar(x+.18,[0,0,4.2381,.6023,12.2911],.36,label='DBC enlarged');ax.set_xticks(x,['Central','Wind −10%','Grid ×0.5','Firm limit','Combined\nadverse']);ax.set_ylabel('Unserved TWh over 16 years');ax.set_title('Archived dispatch stress tests');ax.legend();save(fig,4)
fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained');x=np.arange(4);ax.plot(x,[1.7752,1.6436,1.5427,1.51985],marker='o',label='DBC');ax.plot(x,[2.26685,2.11677,2.00526,1.96669],marker='s',label='Wonder Valley / 95% CCS');ax.set_xticks(x,['No network','Half connected','Limited plant','Full service']);ax.set_ylabel('Conditional net Mt CO₂e/year');ax.set_title('Matched heat-service sensitivity');ax.legend();save(fig,5)
r=pd.read_csv(P/'V5_commercial_portfolio_results.csv');s=pd.read_csv(P/'V5_gpu_surcharge_scenarios.csv');port=['Core heat-linked','Farm-origin seafood extension','Farm plus purchased fish'];names=['Core heat-linked','Farm salmon added','Farm + purchased fish'];fig,ax=plt.subplots(figsize=(7.4,4.4),layout='constrained');x=np.arange(3)
for i,case in enumerate(['Downside','Central','Upside']):
 q=r[r.scenario==case].set_index('portfolio').loc[port];ax.bar(x+(i-1)*.25,q.net_CAD/1e6,.25,label=case)
ax.axhline(0,color='black',lw=.8);ax.set_xticks(x,names);ax.set_ylabel('Net contribution (C$ million/year)');ax.set_title('Core heat reuse and separate seafood sensitivities');ax.legend();save(fig,6)
# Panel A preserves tariff-based commercial recovery; panel B includes dispatch-reconciled core firming capital.
fig,axs=plt.subplots(2,1,figsize=(8,7.4),layout='constrained');ax=axs[0];q=s[(s.scenario=='Central')&(s.portfolio==port[0])];ax.plot(q.utilization*100,q.before_CAD_per_hour,ls=':',lw=2.2,label='Repriced payroll, no commercial offsets',color='black')
for j,p in enumerate(port):
 q=s[(s.scenario=='Central')&(s.portfolio==p)];ax.plot(q.utilization*100,q.surcharge_CAD_per_hour,marker=['o','s','^'][j],label=names[j])
ax.set(ylabel='C$ per paid GPU-equivalent hour',title='A. Tariff-based selected community cost recovery');ax.legend(fontsize=8);ax.set_xlabel('Paid GPU-equivalent utilization (%)')
ax=axs[1];f=pd.read_csv(P/'V5_firming_cost_sensitivity.csv');f=f[(f.scope=='historical IT commercial')&(f.portfolio==port[0])&(f.peak_basis=='historical baseline peak')]
for c,lab in [(0,'Dispatch-reconciled core, no firming'),(1250,'Add low firming capital charge'),(3000,'Add high firming capital charge')]:
 q=f[f.capex_CAD_per_kW==c];ax.plot(q.utilisation*100,q.surcharge_CAD_per_paid_GPUh,marker='o',label=lab)
ax.set(xlabel='Paid GPU-equivalent utilization (%)',ylabel='C$ per paid GPU-equivalent hour',title='B. Capital-only firming sensitivity (4.086 GW)');ax.legend(fontsize=8);save(fig,7)
