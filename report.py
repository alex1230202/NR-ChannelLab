"""Render plots and a self-contained viewer from published CSV and NPZ files."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT = Path('results')


def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))


def stress(rows):
    groups = {}
    for r in rows:
        group = groups.setdefault(r['profile'],{})
        group.setdefault(r['method'],[]).append(int(r['errors'])/int(r['bits']))
    return {p:{m:float(np.mean(a)) for m,a in g.items()} for p,g in groups.items()}


def overview(stats,hold):
    fig,(a,b) = plt.subplots(1,2,figsize=(11.4,5.25))
    fig.subplots_adjust(top=.68,bottom=.2,left=.065,right=.975,wspace=.21)
    fig.text(.064,.9,'NR-ChannelLab    /    When a channel prior goes wrong',
             color='#132d48',weight='bold',size=18)
    fig.text(.065,.825,'SISO   •   3.5 GHz   •   16-QAM   •   4 DM-RS symbols   •   20 dB   •   simulated slots',
             color='#405b73',size=11)
    x = np.arange(3)
    for i,(m,label,color) in enumerate([('LS','LS + linear','#4977b8'),('static','Static prior','#cf552f'),
                                        ('bank','Speed bank','#018477')]):
        y = [100*float(r['ber']) for r in stats if r['snr']=='20' and r['pilots']=='4' and r['method']==m]
        a.bar(x+(i-1)*.25,y,width=.23,color=color,label=label)
    a.set(xticks=x,xticklabels=['3 km/h','120 km/h','350 km/h'],ylabel='Uncoded BER (%)',ylim=(0,39))
    a.set_title('01    Changing mobility',loc='left',weight='bold',pad=12)
    for i,(m,label,color) in enumerate([('LS','LS + linear','#4977b8'),('bank','Speed bank','#018477'),
                                        ('broad','Broad delay prior','#7751ae')]):
        y = [100*g[m] for g in hold.values()]
        b.bar(x+(i-1)*.25,y,width=.23,color=color,label=label)
        for j,v in enumerate(y):
            b.text(j+(i-1)*.25,v+.32,f'{v:.1f}',ha='center',fontsize=8)
    b.set(xticks=x,xticklabels=['Nominal\n260 km/h','Shifted\n260 km/h','Fractional\n295 km/h'],
          ylabel='Uncoded BER (%)',ylim=(0,14))
    b.set_title('02    Changing path delays',loc='left',weight='bold',pad=12)
    for ax in (a,b):
        ax.spines[['top','right','left']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.22)
        ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.20),fontsize=8.8)
    fig.savefig(OUT/'overview.png',dpi=150)
    plt.close(fig)


def main():
    stats = read('summary.csv')
    hold = stress(read('holdout.csv'))
    overview(stats,hold)
    with np.load(OUT/'example.npz') as a:
        maps = {}
        for key in ['LS','static','bank','LMMSE','Q8','Q12','Q16']:
            vals = 20*np.log10(np.maximum(abs(a[key]-a['truth'][a['data']]),1e-6))
            maps[key] = np.rint(vals).astype(int).tolist()
    template = Path('template.html').read_text(encoding='utf8')
    payload = json.dumps([stats,hold,maps,read('paired.csv')],separators=(',',':'))
    Path('NR-ChannelLab.html').write_text(template.replace('/*EXPERIMENT*/',payload),encoding='utf8')


if __name__ == '__main__':
    main()
