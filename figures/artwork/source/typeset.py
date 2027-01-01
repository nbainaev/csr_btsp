"""Draw publication figures from unrounded table entries.

Rows, interval limits and layout values are precomputed in the source files.
The only transforms here are chart coordinates and the placement of labels.
No statistical calculation or reconstruction of individual responses is used.
"""
from pathlib import Path
import csv
from math import log

SOURCE = Path(__file__).parent
OUTPUT = Path("results/build")
OUTPUT.mkdir(parents=True, exist_ok=True)
BLUE = ".125 .337 .478"
OCHRE = ".655 .263 .075"
DARK = ".067 .067 .067"
GRAY = ".37 .37 .37"
PALE = ".72 .72 .72"

def line(x1, y1, x2, y2, colour=".82 .85 .86", w=.45):
    return rf"\stroke{{{colour} RG {w} w {x1:.3f} {y1:.3f} m {x2:.3f} {y2:.3f} l S}}"

def label(x, y, value, align="place", face="pointtext"):
    return rf"\{align}{{{x:.3f}}}{{{y:.3f}}}{{\{face}{{{value}}}}}"

def marker(x, y, symbol, colour, factor=1):
    path = {
        "open": ("1 g 1.05 w 2.4 0 m 2.4 1.326 1.326 2.4 0 2.4 c "
                 "-1.326 2.4 -2.4 1.326 -2.4 0 c -2.4 -1.326 -1.326 -2.4 0 -2.4 c "
                 "1.326 -2.4 2.4 -1.326 2.4 0 c B"),
        "open_square": "1 g .94 w -2.04 -2.04 4.08 4.08 re B",
        "square": "-2.17 -2.17 4.34 4.34 re f",
        "diamond": "0 3.2 m 3.2 0 l 0 -3.2 l -3.2 0 l h f",
        "circle": ("2.4 0 m 2.4 1.326 1.326 2.4 0 2.4 c "
                   "-1.326 2.4 -2.4 1.326 -2.4 0 c -2.4 -1.326 -1.326 -2.4 0 -2.4 c "
                   "1.326 -2.4 2.4 -1.326 2.4 0 c f"),
    }[symbol]
    return (rf"\stroke{{{colour} RG {colour} rg {factor} 0 0 {factor} "
            rf"{x:.3f} {y:.3f} cm {path}}}")

def interval(y, row, scale, symbol, colour):
    low, middle, high = (scale(float(row[k])) for k in ("lower", "mean", "upper"))
    yield line(low, y, high, y, colour, 1.15)
    for x in low, high:
        yield line(x, y - 2.45, x, y + 2.45, colour, .75)
    yield marker(middle, y, symbol, colour)

def path(points, style, final):
    commands = " ".join(f"{x:.3f} {y:.3f} " + ("l" if i else "m")
                        for i, (x, y) in enumerate(points))
    return rf"\stroke{{{style} {commands} {final}}}"

def vertical_interval(x, row, scale, colour, *, radius=2.2, stroke=.7):
    lo, hi = (scale(row[key]) for key in ("lower", "upper"))
    yield line(x, lo, x, hi, colour, stroke)
    for y in (lo, hi):
        yield line(x - radius, y, x + radius, y, colour, stroke)

def side(x,y,text):
    return label(x,y,r"\rotatebox{90}{"+text+r"}")

def panel(x,y,name):
    return rf"\panel{{{x}}}{{{y}}}{{{name}}}"

def axis(left, bottom, width, height, xlim, ylim, xticks, yticks, 
         xlabel, ylabel, fmt="g", ygap=28, *, logx=False, yvalues=True):
    """Place unrounded scores on linear axes, with optional log scaling for path counts."""
    X = lambda v: left + (float(v)-xlim[0])*width/(xlim[1]-xlim[0])
    if logx:
        X = lambda v: left + width*log(float(v)/xlim[0])/log(xlim[1]/xlim[0])
    Y = lambda v: bottom + (float(v)-ylim[0])*height/(ylim[1]-ylim[0])
    yield line(left, bottom, left+width, bottom, DARK, .63)
    yield line(left, bottom, left, bottom+height, DARK, .63)
    if ylim[0]<0<ylim[1]:
        yield line(left, Y(0), left+width, Y(0), GRAY, .45)
    for tick in xticks:
        val, text = tick if type(tick)==tuple else (tick, rf"\({tick:g}\)")
        x = X(val)
        yield line(x, bottom, x, bottom-2.6, DARK)
        if text:
            yield label(x, bottom-9.3, text, face="minor")
    for tick in yticks:
        v = format(tick,fmt) if tick!=0 else "0"
        yield line(left, Y(tick), left-2.5, Y(tick), DARK)
        if yvalues:
            yield label(left-5,Y(tick),rf"\({v}\)", "fromright", "minor")
    if xlabel:
        yield label(left+width/2,bottom-23,xlabel)
    if ylabel:
        yield side(left-ygap,bottom+height/2,ylabel)
    return X,Y

def curve(rows, colour, X, Y, dashed=False, ribbon=True, marks=()):
    if ribbon:
        top = [(X(x),Y(row["upper"])) for x,row in rows]
        bot = [(X(x),Y(row["lower"])) for x,row in reversed(rows)]
        yield path(top+bot, (".93 .832 .774 rg" if colour==OCHRE else ".765 .863 .926 rg" if colour==BLUE else ".84 g"), "h f")
    dash = "[3 1.8] 0 d" if dashed else ""
    yield path([(X(x),Y(row["mean"])) for x,row in rows],f"{colour} RG .99 w 1 j {dash}", "S")
    for i, row in rows:
        if i in marks:
            if not ribbon:
                yield from vertical_interval(X(i),row,Y,colour,radius=2.1,stroke=.6)
            yield marker(X(i),Y(row["mean"]), "open" if dashed else "circle",colour,.92)

def occupancy():
    with (SOURCE / "occupancy.csv").open(newline="") as stream:
        values = {(int(r["window"]), r["series"]): r for r in csv.DictReader(stream)}
    yield panel(9,161,"e")
    yield panel(170,161,"f")
    yield panel(347,161,"g")
    # Panel (e) is an illustration of the five-position weighting in the text.
    # The five coefficients and remaining mass are the same as the prior worked example.
    X,Y = yield from axis(31,30,118,107,(-.55,6.27),(0,.4),
                           (0,1,2,3,4,(5.72,r"\(\ge 5\)")),(0,.1,.2,.3,.4),
                           "Delay (steps)", "Probability", ygap=24)
    for k,(cnt,disc) in enumerate(zip((.20,.32,.24,.16,.08,0),(.20,.16,.128,.1024,.08192,.32768))):
        # A small gap separates the pooled tail from the single-delay bars.
        x = X(5.72 if k == 5 else k)
        if cnt:
            yield rf"\stroke{{{BLUE} rg {x-5.8:.3f} 30 5.2 {Y(cnt)-30:.3f} re f}}"
        offset = .6 if k < 5 else -2.6
        yield rf"\stroke{{.67 w {x+offset:.3f} 30 5.2 {Y(disc)-30:.3f} re S}}"
    yield rf"\stroke{{{BLUE} rg 30 157 6 6 re f .65 w 30 146 6 6 re S}}"
    yield label(40,160,r"Counts, \(L=5\)", "fromleft", "minor")
    yield label(40,149,r"Target \(=\) corrected rule, \(\gamma=0.8\)", "fromleft", "minor")
    yield label(X(5.72),128,"Tail",face="minor")
    X,Y = yield from axis(201,30,123,107,(3,20),(-.36,.36),(3,5,10,15,20),
                     (-.3,-.2,-.1,0,.1,.2,.3),"Window length (observations)","Error (counts $-$ presence)",ygap=28)
    yield path([(X(5),30),(X(5),137)], ".4 w .23 G [1.5 2] 0 d", "S")
    for key, col, dash in (("fixed_0.8",BLUE,False),("fixed_0.9",OCHRE,True)):
        yield from curve([(k,values[k,key]) for k in range(3,21)], col, X,Y,dash,marks=(5,))
    yield label(268,129,r"\color{rust}\(\gamma=0.9\)")
    yield label(239,58,r"\color{accent}\(\gamma=0.8\)")
    X,Y = yield from axis(371,30,120,107,(3,50),(0,.30),(3,10,20,30,40,50),
                      (0,.1,.2,.3),"Window length (observations)","Frobenius error",ygap=24)
    for key,col,dash in (("count",BLUE,False),("binary",OCHRE,True)):
        yield from curve([(k,values[k,key]) for k in range(3,51)],col,X,Y,dash)
    yield label(430,154,r"\(\gamma=1-1/L\)")
    yield label(436,110,r"\color{rust}Presence")
    yield label(436,50,r"\color{accent}Counts")

def stride():
    with (SOURCE / "stride.csv").open(newline="") as stream:
        values = list(csv.DictReader(stream))
    yield panel(9,148,"a")
    X,Y = yield from axis(39,30,125,105,(3,50),(-.04,.10),(3,10,20,30,40,50),
                           (-.04,-.02,0,.02,.04,.06,.08,.10),"Window length (observations)",
                           r"Fitted $\gamma$ $-$ reference", ygap=32)
    for code,colour,dashed in (("count",BLUE,False),("binary",OCHRE,True)):
        rows = [(int(r["window"]),r) for r in values if r["series"]=="fit" and r["code"]==code]
        yield from curve(rows,colour,X,Y,dashed)
    yield label(120,98,"Presence")
    yield label(126,36,r"\color{accent}Counts")
    for x,letter,length in ((205,"b",5),(364,"c",25)):
        yield panel(x-21,148,letter)
        yield label(x+62,148,rf"\(L={length}\)")
        X,Y = yield from axis(x,30,123,105,(0,21),(-.01,.07),
                               (1,(2,""),5,10,15,20),(0,.02,.04,.06),
                               "Stride","Change in error" if length==5 else "", ygap=28)
        for n,col,dash in (("50",DARK,True),("100",BLUE,False)):
            rows = [(int(r["stride"]),r) for r in values
                    if r["series"]=="stride" and r["window"]==str(length) and r["paths"]==n]
            yield from curve(rows,col,X,Y,dash,ribbon=False,marks=(1,2,5,10,15,20))
    for yy,col,dash,paths in ((111,DARK,True,50),(94,BLUE,False,100)):
        yield path([(379,yy),(402,yy)], f"{col} RG .99 w "+("[3 1.8] 0 d" if dash else ""), "S")
        yield marker(390.5,yy,"open" if dash else "circle",col,.92)
        yield label(409,yy,str(paths)+" paths","fromleft")

ARMS = (("raw","Indicators"),("cue_presence","Cue presence"), ("cue_count","Cue counts"),
        ("pair_presence","Pair presence"),("pair_count","Pair counts"))

def learning():
    with (SOURCE / "navigation.csv").open(newline="") as stream:
        values = {(r["endpoint"],r["arm"],r["checkpoint"]): r for r in csv.DictReader(stream)}
    steps = ("200","500","1000","2500","5000")
    ticks = ((200,"0.2"),(500,""),(1000,"1"),(2500,""),(5000,"5"))
    for y,letter,endpoint,title in ((169,"a","next_cue_accuracy_pp",r"Accuracy (\%)"),
                                     (31,"b","mean_capped_steps","Moves per trip")):
        yield panel(9,y+104,letter)
        for j,(arm,name) in enumerate(ARMS):
            left=36+93*j
            if letter=="a":
                yield label(left+37,y+104,name,face="heading")
            X,Y = yield from axis(left,y,65,90,(170,5800),(0,100),ticks,
                                   (0,25,50,75,100),"",title if j==0 else "",
                                   logx=True,yvalues=(j==0),ygap=28)
            rows = [values[endpoint,arm+"__joint",t] for t in steps]
            for seed in range(9910,9926):
                pts=[(X(t),Y(r[str(seed)])) for t,r in zip(steps,rows)]
                yield path(pts,".43 G .45 w 1 j","S")
                for x,z in pts:
                    yield marker(x,z,"circle",GRAY,.34)
            yield from vertical_interval(left+71,rows[-1],Y,BLUE,radius=3.1,stroke=.82)
            yield marker(left+71,Y(rows[-1]["mean"]),"diamond",BLUE,.71)
    yield label(258,7,"Training episodes (thousands, log scale)")

def transfer():
    with (SOURCE / "transfer-curves.csv").open(newline="") as stream:
        values = {(r["encoding"],r["condition"],r["checkpoint"]): r for r in csv.DictReader(stream)}
    steps=("20","160","500","1250","2500")
    ticks=(20,(160,""),500,(1250,""),2500)
    target = [("pair_count","fresh_plastic","All weights trained"),
              ("pair_count","random_frozen","Fresh draw"),
              ("pair_count","norm_matched_random_frozen","Rescaled draw"),
              ("pair_count","learned_frozen","Transferred")]
    for y,letter,conditions,title in ((137,"a",target,r"Target accuracy (\%)"),):
        yield panel(9,y+105,letter)
        for j,(arm,condition,name) in enumerate(conditions):
            left=36+93*j
            yield label(left+38,y+105,name,face="heading")
            X,Y = yield from axis(left,y,76,90,(15,3300),(0,100),ticks,(0,25,50,75,100),
                                 "",title if j==0 else "",logx=True,yvalues=(j==0),ygap=28)
            # Convert a stored proportion to the plotted percentage unit.
            Ypct=lambda v:Y(100*float(v))
            rows=[values[arm,condition,t] for t in steps]
            points=[(X(t),Ypct(r["mean"])) for t,r in zip(steps,rows)]
            yield path(points,f"{BLUE} RG 1.05 w 1 j","S")
            for (x,z),r in zip(points,rows):
                yield marker(x,z,"circle","1 1 1",1.24)
                yield from vertical_interval(x,r,Ypct,DARK,radius=2.65,stroke=.49)
                yield marker(x,z,"circle",BLUE,.37)
    yield label(209,112,"Training paths (log scale)")
    yield from vertical_interval(445,{"lower":188,"upper":206},float,DARK,radius=3.1)
    yield marker(445,197,"circle",BLUE,.78)
    yield label(445,175,r"Mean and 95\% interval")
    with (SOURCE / "transfer.csv").open(newline="") as stream:
        changes = {(r["measure"],r["condition"]):r for r in csv.DictReader(stream)}
    for left,letter,heading,key,lim,ticks,names in (
        (76,"b","Transferred $-$ initial","difference_pp",(-5,36),(-5,0,10,20,30,35),
         (("D","Fresh draw"),("Dn","Rescaled draw"))),
        (335,"c","Intact $-$ shuffled","interaction_pp",(-2,3),(-2,-1,0,1,2,3),
         (("learned_frozen","Transferred"),("Dn","Gain over rescaled")))):
        yield panel(left-67,83,letter)
        yield label(left+75,83,heading,face="heading")
        scale=lambda v:left+(float(v)-lim[0])*150/(lim[1]-lim[0])
        if letter=="c":
            yield rf"\stroke{{.91 g {scale(-1):.3f} 30 60 43 re f}}"
        yield line(left,30,left+150,30,DARK,.62)
        yield line(scale(0),30,scale(0),73,GRAY,.54)
        for v in ticks:
            yield line(scale(v),30,scale(v),27,DARK,.49)
            yield label(scale(v),20,rf"\({v}\)",face="minor")
        for j,(token,text) in enumerate(names):
            yield label(left-7,62-21*j,text,"fromright")
            yield from interval(62-21*j,changes[key,token],scale,"diamond",BLUE)
        yield label(left+75,7,r"Difference (percentage points)")

if __name__ == "__main__":
    for name, artwork in [("occupancy-curves", occupancy),
                          ("sensitivity", stride), ("navigation-curves",learning),
                          ("transfer-graphs",transfer)]:
        (OUTPUT / (name + ".tex")).write_text("\n".join(artwork()) + "\n", encoding="ascii")
