"""Fixed 16-root decisions and paired intervals from the independent replay only."""
import csv, json, statistics, math, sys, hashlib
from pathlib import Path
from collections import defaultdict

N=16
# Student distribution, 97.5th percentile, 15 degrees of freedom.
T=2.131449545559323
CRITERIA=['cue_count','cue_presence','pair_presence']
RANDOM=['gaussian_norm_matched','gaussian_norm_matched_pair_settings']
TRANSFER=['transfer_learned_frozen','transfer_matched_random_frozen']
METRICS=('moves','success','returns','collisions','accuracy','nll')
PHASES=(200,500,1000,2500,5000)

def stats(x):
    if len(x)!=N or not all(map(math.isfinite,x)):
        raise ValueError('incomplete sample')
    m=statistics.fmean(x)
    sd=statistics.stdev(x)
    half=T*sd/math.sqrt(N)
    return dict(n=N,mean=m,lower=m-half,upper=m+half,sd=sd)

def write(path,rows):
    with path.open('x') as h:
        wr=csv.DictWriter(h,fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)

def main(path,out):
    audit=json.loads((path/'audit.json').read_text())
    if not (audit['status']=='PASS' and audit['mode']=='production' and
            audit['scores_sha256']==hashlib.sha256((path/'scores.csv').read_bytes()).hexdigest()):
        raise RuntimeError('invalid receipt')
    with (path/'scores.csv').open() as h:
        tab=list(csv.DictReader(h))
    data=defaultdict(dict)
    for row in tab:
        k=row['family'],int(row['episode']),row['arm']
        seed=int(row['seed'])
        if seed in data[k]:
            raise RuntimeError('duplicate')
        data[k][seed]={var:float(row[var]) for var in METRICS}
    if len(data)!=110 or len(tab)!=1760:
        raise RuntimeError('incomplete')
    means,contrasts,by_seed,results=[],[],[],{}
    for task,lo in [('grid',67100),('graph',67200)]:
        seeds=list(range(lo,lo+N))
        arms=sorted(k[2] for k in data if k[:2]==(task,5000))
        pairs=[('pair_count',arm) for arm in arms if arm!='pair_count' and arm not in TRANSFER]
        if task=='grid':
            pairs.append(tuple(TRANSFER))
        for ep in PHASES:
            for arm in arms:
                values=data[task,ep,arm]
                if sorted(values)!=seeds:
                    raise RuntimeError((task,ep,arm))
                for metric in METRICS:
                    means.append(dict(family=task,episode=ep,arm=arm,metric=metric,
                                      **stats([values[s][metric] for s in seeds])))
            for a,b in pairs:
                for metric in METRICS:
                    desc=dict(family=task,episode=ep,left=a,right=b,metric=metric)
                    diff=[data[task,ep,a][s][metric]-data[task,ep,b][s][metric] for s in seeds]
                    contrasts.append(dict(**desc,**stats(diff),
                                          negative=sum(x<0 for x in diff),positive=sum(x>0 for x in diff)))
                    by_seed.extend(dict(**desc,seed=s,difference=x) for s,x in zip(seeds,diff,strict=True))
        primary={r['right']:r['upper'] for r in contrasts if
                 r['family']==task and r['episode']==5000 and r['left']=='pair_count' and r['metric']=='moves'}
        results[task]=dict(three_way_advantage=all(primary[k]<0 for k in CRITERIA),
                           beats_both_direction_controls=all(primary[k]<0 for k in RANDOM),
                           upper_endpoints=primary)
    results['both_families']=results['grid']['three_way_advantage'] and results['graph']['three_way_advantage']
    results['analysis_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    results['source_scores']=audit['scores_sha256']
    out.mkdir(exist_ok=False)
    write(out/'means.csv',means)
    write(out/'contrasts.csv',contrasts)
    write(out/'paired.csv',by_seed)
    (out/'decision.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
