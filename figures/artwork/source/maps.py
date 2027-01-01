"""Render the four stored cue matrices. Colour encodes probability on one scale."""
from typeset import SOURCE, OUTPUT, label, side, line
import csv


def shade(t):
    # A monotone sequential scale with extra colour contrast below p=.1.
    palette = ((0., (.992,.987,.952)), (.1,(.598,.820,.819)),
               (.2,(.247,.622,.708)), (.3,(.103,.424,.595)),
               (.4,(.088,.235,.414)), (.5,(.041,.098,.207)))
    for (low, a), (high, b) in zip(palette, palette[1:]):
        if low <= t <= high:
            frac = (t-low)/(high-low)
            return " ".join(f"{u*(1-frac)+v*frac:.4f}" for u,v in zip(a,b))
    raise ValueError(f'Colour axis does not cover {t}')


def matrices():
    with (SOURCE/'maps.csv').open(newline='') as h:
        table = {(v['series'],int(v['current_cue'])): v for v in csv.DictReader(h)}
    tiles = [('count',r'(a) \enspace Counts'),
             ('target08',r'(b) \enspace Target, $\gamma=0.8$'),
             ('target09',r'(c) \enspace Target, $\gamma=0.9$'),
             ('presence',r'(d) \enspace Presence')]
    y, width = 218, 91
    step=width/10
    for i, (name, title) in enumerate(tiles):
        x=30+107*i
        yield rf'\ptitle{{{x-1}}}{{322}}{{{title}}}'
        for j in range(10):
            row = table[name,j]
            for k in range(10):
                value=shade(float(row[f'cue_{k}']))
                yield rf'\stroke{{{value} rg {x+step*k:.3f} {y+step*(9-j):.3f} {step+.015} {step+.015} re f}}'
        for t in (0,3,6,9):
            pt=x+step*(t+.5)
            yield line(pt,y,pt,y-2.2,'.12 .18 .21')
            yield label(pt,y-8,str(t),face='minor')
            if i==0:
                py=y+step*(9.5-t)
                yield line(x-2,py,x,py,'.12 .18 .21')
                yield label(x-5,py,str(t),'fromright','minor')
        yield rf'\stroke{{.30 .38 .4 RG .38 w {x} {y} {width} {width} re S}}'
    yield side(7,y+width/2,'Current cue')
    yield label(236,196,'Cue at the sampled delay')
    x=457
    for j in range(150):
        yield rf'\stroke{{{shade(j/300)} rg {x} {y+j*width/150:.3f} 8 {width/150+.022:.3f} re f}}'
    for k in range(6):
        yy=y+k*width/5
        yield line(x+8,yy,x+10.2,yy,'.12 .18 .21')
        yield label(x+12,yy,'0' if k==0 else f'0.{k}','fromleft','minor')
    yield side(492,y+width/2,'Probability')


if __name__ == '__main__':
    (OUTPUT/'maps.tex').write_text('\n'.join(matrices())+'\n',encoding='ascii')
