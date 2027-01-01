"""Typeset the archived point estimates and bounds as vector graphics.

Only defines drawing primitives and positions from already reported values.
All descriptive and inferential estimates are computed in the study archive.
"""
import csv
from math import log
from typeset import (SOURCE,OUTPUT,BLUE,OCHRE,DARK,GRAY,line,label,marker,interval,
                     vertical_interval,path,axis,panel,side)

def read(name):
    with (SOURCE / (name+'.csv')).open(newline='') as h:
        return list(csv.DictReader(h))

def heading(x,y,title):
    return rf'\ptitle{{{x}}}{{{y}}}{{{title}}}'

def forecast():
    scores = {(v['encoding'], int(v['checkpoint'])): v for v in read('transfer-curves')
              if v['condition']=='source'}
    steps = (20,160,500,1250,2500)
    ticks = (20,160,500,1250,2500)
    # Both panels use the same test walks and the same indicator baseline.
    for j,(key,title) in enumerate([('cue',r'(a) \enspace Observation key, $L=5$'),
                                   ('pair',r'(b) \enspace Observation--action key, $L=25$')]):
        start=32+248*j
        yield heading(start-28,188,title)
        X,Y=yield from axis(start,35,147,135,(17,2940),(0,100),ticks,
                            (0,20,40,60,80,100),'',r'Accuracy (\%)' if not j else '',ygap=25,logx=True)
        for t in (20,40,60,80,100):
            yield line(start,Y(t),start+147,Y(t),'.84 .87 .89',.43)
        profiles = [
            ('raw','Indicators',GRAY,'open_square','[2 2]',50),
            (key+'_presence','Presence',OCHRE,'open','[4 2]',83 if j==0 else 82),
            (key+'_count','Counts',BLUE,'circle','[]',68 if j==0 else 97)]
        for arm,caption,col,symbol,dash,at in profiles:
            rows = [scores[arm,k] for k in steps]
            yscore = lambda v:Y(100*float(v))
            pts = [(X(k),yscore(v['mean'])) for k,v in zip(steps,rows)]
            yield path(pts,f'{col} RG 1.15 w 1 j {dash} 0 d','S')
            for (x,y),row in zip(pts,rows):
                yield from vertical_interval(x,row,yscore,col,radius=2.65,stroke=.7)
                yield marker(x,y,symbol,col,.86 if symbol=='circle' else .94)
            x,y = pts[-1]
            yield line(x+3,y,x+12,Y(at),col,.66)
            name = ('navy' if col==BLUE else 'rust' if col==OCHRE else 'quiet')
            yield label(x+15,Y(at)+4,r'\color{'+name+'}'+caption,'fromleft')
            yield label(x+15,Y(at)-6,rf'{float(rows[-1]["mean"])*100:.1f}\%','fromleft','minor')
    yield label(246,8,'Training walks (log scale)')


def transfer():
    prior={r['condition']:r for r in read('transfer') if r['measure']=='accuracy_fraction'}
    arms=[('random_frozen','Fresh'),('learned_frozen','Learned'),('norm_matched_random_frozen','Rescaled'),('fresh_plastic','Plastic')]
    diff={(r['metric'],int(r['episode'])):r for r in read('selected-contrasts') if r['left']=='transfer_learned_frozen'}
    yield heading(1,164,r'(a) \enspace Forecast transfer')
    yield heading(166,164,r'(b) \enspace Navigation')
    yield heading(337,164,r'(c) \enspace Accuracy on separate probes')
    yield label(80,148,'After 2,500 target walks',face='minor')
    yield label(335,148,r'Learned $-$ rescaled recurrence on target grids',face='minor')
    X,Y=yield from axis(48,31,97,103,(0,100),(-.5,3.5),(0,25,50,75,100),(),
                     r'Accuracy (\%)','')
    for i,(arm,caption) in enumerate(arms):
        y=Y(3-i)
        yield label(43,y,caption,'fromright','minor')
        row=prior[arm]
        col=BLUE if i==1 else OCHRE if i==2 else GRAY
        yield line(X(0),y,X(100),y,'.86 .88 .9',.48)
        yield from interval(y,row,lambda v:X(100*v),['open','circle','square','open_square'][i],col)
        mid=float(row['mean'])*100
        yield label(X(mid),y+9,f'{mid:.1f}',face='minor')
    episodes=(200,500,1000,2500,5000)
    ticks=[(200,'0.2'),(500,'0.5'),(1000,'1'),(2500,'2.5'),(5000,'5')]
    for j,(metric,lim,yticks,scale,ylabel) in enumerate([
          ('moves',(-3,12),(-3,0,3,6,9,12),1,'Mean moves'),
          ('accuracy',(-1.6,2),(-1,0,1,2),100,'Accuracy (percentage points)')]):
        start=195+j*175
        X,Y=yield from axis(start,31,117,103,(165,5950),lim,ticks,yticks,
                      '','',logx=True)
        yield side(start-23,82,ylabel)
        positions=[(X(ep),Y(float(diff[metric,ep]['mean'])*scale)) for ep in episodes]
        yield path(positions,'.4 .47 .51 RG .7 w 1 j','S')
        for i,ep in enumerate(episodes):
            row=diff[metric,ep]
            yield from vertical_interval(X(ep),row,lambda v:Y(float(v)*scale),BLUE,radius=2.8,stroke=.9)
            yield marker(*positions[i],'open' if i==0 else 'circle',BLUE,1.04)
    yield label(340,8,'Target training episodes (thousands, log scale)')

def crossed():
    values={(r['family'],r['block'],r['encoding']):r for r in read('crossed-means')
            if r['episode']=='5000' and r['metric']=='moves'}
    codes=[('cue_presence','Cue presence','open_square',OCHRE,3),
           ('cue_count','Cue counts','square',OCHRE,5),
           ('pair_presence','Pair presence','open',BLUE,25),
           ('pair_count','Pair counts','circle',BLUE,25)]
    for x,(_,title,sym,col,_) in zip((86,177,260,353),codes):
        yield marker(x,189,sym,col,1.08)
        yield label(x+7,189,title,'fromleft')
    for j,(family,name,lim,ticks) in enumerate([
            ('grid','Grids',(8,18.3),(8,10,12,14,16,18)),
            ('graph','Action graphs',(7,11.3),(7,8,9,10,11))]):
        left=31+254*j
        yield heading(left-29,169,'('+('a' if j==0 else 'b')+r') \enspace '+name)
        X,Y=yield from axis(left,45,208,112,(-.5,3.5),lim,(),ticks,'','Moves per trip',ygap=24)
        for t in ticks[1:]:
            yield line(left,Y(t),left+208,Y(t),'.86 .88 .9',.44)
        for b,(block,title,_,_,window) in enumerate(codes):
            prefix,word=title.split()
            yield label(X(b),35,prefix+' '+word,face='minor')
            yield label(X(b),24,'$L='+str(window)+'$',face='minor')
            for offset,(e,_,sym,col,_) in zip((-14,-5,5,14),codes):
                x=X(b)+offset
                row=values[family,block,e]
                yield from vertical_interval(x,row,Y,col,radius=2.4,stroke=.92)
                yield marker(x,Y(row['mean']),sym,col,1.07)
        yield label(left+104,8,'Settings selected for')
    
def render(stem,fn):
    (OUTPUT/(stem+'.tex')).write_text('\n'.join(fn())+'\n',encoding='ascii')

if __name__=='__main__':
    render('forecast',forecast)
    render('crossed',crossed)
    render('recurrent-transfer',transfer)
