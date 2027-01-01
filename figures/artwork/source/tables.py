"""Typeset unrounded, already estimated results. No fitting or statistical analysis."""
import csv
from pathlib import Path
src=Path(__file__).parent
out=Path('results/build')
out.mkdir(parents=True,exist_ok=True)
def read(prefix):
    with (src/(prefix+'.csv')).open(newline='') as h:
        return list(csv.DictReader(h))
def section(target,rows):
    name = 'rows' + target.replace('-','')
    (out/(target+'.tex')).write_text('\\newcommand{\\'+name+'}{%\n'+'\n'.join(rows)+'%\n}\n',encoding='ascii')
def cells(*values):
    return ' & '.join(str(v) for v in values)+r'\\'
def fmt(v,k=2,factor=1):
    return f'{float(v)*factor:.{k}f}'
def avg(row,k=2,factor=1):
    return fmt(row['mean'],k,factor)
def ci(row,k=2,factor=1):
    mid,lo,hi=[fmt(row[x],k,factor) for x in ('mean','lower','upper')]
    return f'$'+mid+r'\ ['+lo+','+hi+']$'
def pcnt(row):
    x=float(row['mean'])
    return '$>99.9$' if .9995<=x<1 else '100' if x==1 else fmt(x,1,100)
def bar(t,n):
    return r'\multicolumn{'+str(n)+r'}{@{}l}{\emph{'+t+r'}}\\'
families=(('grid','Grids'),('graph','Action graphs'))
agents={'cue_count':'Cue counts','cue_presence':'Cue presence','pair_count':'Pair counts',
        'pair_presence':'Pair presence','raw':'Indicators only',
        'shuffled_pair_count':'Shuffled counts',
        'shuffled_pair_count_matched':'Shuffled, fixed settings'}
others=('cue_count','cue_presence','pair_presence')
bkeys=('cue_presence','cue_count','pair_presence','pair_count')
def selected():
    m={(r['family'],r['arm'],r['metric']):r for r in read('selected-means') if r['episode']=='5000'}
    c={(r['family'],r['right'],r['metric']):r for r in read('selected-contrasts')
       if r['episode']=='5000' and r['left']=='pair_count'}
    means=[]; paired=[]
    for f,group in families:
        if f=='graph':
            means.append(r'\midrule')
        means.append(bar(group,5))
        for key,title in agents.items():
            means.append(cells(title,ci(m[f,key,'moves']),pcnt(m[f,key,'success']),
                    avg(m[f,key,'returns'],3),avg(m[f,key,'accuracy'],1,100)))
    for k,title in agents.items():
        if k=='pair_count':
            continue
        if k in ('raw','shuffled_pair_count_matched'):
            paired.append(r'\midrule')
        paired.append(cells(title,*(ci(c[f,k,'moves']) for f,_ in families)))
    section('new-means',means)
    section('new-contrasts',paired)
def crossed():
    values={(r['family'],r['block'],r['right']):r for r in read('crossed-contrasts')
       if r['episode']=='5000' and r['metric']=='moves'}
    content=[]
    for f,group in families:
        if f=='graph':
            content.append(r'\midrule')
        content.append(bar(group,4))
        for key,title in [(k,agents[k]) for k in bkeys]+[('equal','Equal weights'),('diagonal','Own settings')]:
            if key=='equal':
                content.append(r'\addlinespace[2pt]')
            content.append(cells(title,*(ci(values[f,key,o]) for o in others)))
    section('crossed-rows',content)
def transfer():
    m={(r['arm'],r['episode'],r['metric']):r for r in read('selected-means') if r['arm'].startswith('transfer_')}
    c={(r['episode'],r['metric']):r for r in read('selected-contrasts') if r['left'].startswith('transfer_')}
    keys=('transfer_learned_frozen','transfer_matched_random_frozen')
    section('transferred-rows',[cells(e,*(avg(m[k,e,'moves']) for k in keys),ci(c[e,'moves']),
              *(avg(m[k,e,'accuracy'],1,100) for k in keys),ci(c[e,'accuracy'],1,100))
                for e in ('200','500','1000','2500','5000')])
def timing():
    m={(r['family'],r['encoding'],r['access']):r for r in read('timing-means')
        if r['metric']=='moves' and r['episode']=='5000'}
    c={(r['family'],r['encoding'],r['contrast']):r for r in read('timing-contrasts')
        if r['metric']=='moves' and r['episode']=='5000'}
    content=[]
    for f,group in families:
        if f=='graph':
            content.append(r'\midrule')
        content.append(bar(group,6))
        for k in bkeys:
            row=[agents[k],avg(m[f,k,'delayed']),avg(m[f,k,'current']),ci(c[f,k,'current_minus_delayed'])]
            row+=([ci(c[f,k,'current']),ci(c[f,k,'change_in_pair_contrast'])] if k!='pair_count' else ['---','---'])
            content.append(cells(*row))
    section('timing-rows',content)
if __name__=='__main__':
    selected()
    crossed()
    transfer()
    if (src/'timing-means.csv').is_file():
        timing()
