"""Audit and summarize the control timing intervention from saved actions and probes."""
from pathlib import Path
import sys, csv, json, statistics, hashlib, itertools
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import replay
from replay import loadj,require,close,receipt,digest
from reduce import stats,write,PHASES,METRICS

CODES=('cue_count','cue_presence','pair_count','pair_presence')
TIMING=('delayed','current')
PC='pair_count'
SOL=Path(__file__).resolve().parents[1]/'sol'
def audit(path,fixture):
    expected=([('grid',69001),('graph',69002)] if fixture else
              [('grid',i) for i in range(69100,69116)]+[('graph',i) for i in range(69200,69216)])
    checkpoints=[4,29] if fixture else list(PHASES)
    m=loadj(path/'manifest.json')
    done=loadj(path/'finished.json')
    require(sorted((r['task'],r['seed']) for r in done['completed'])==sorted(expected),'incomplete')
    require(m['roots']==[list(r) for r in expected] and m['checkpoints']==checkpoints,'different sample')
    settings={i:loadj(SOL/'selections'/i/'selection.json')['params'] for i in CODES}
    rows=[]
    for task,seed in expected:
        base=path/task/f'seed_{seed}'
        table,starts=replay.check_data(base,task,seed)
        arms=[f'{e}__{b}' for e,b in itertools.product(CODES,TIMING)]
        require(sorted(loadj(base/'finished.json')['arms'])==sorted(arms),base)
        initial=None
        records={}
        for arm in arms:
            e,b=arm.split('__')
            rec=loadj(base/arm/'result.json')
            require(rec['config']==settings[e] and rec['checkpoints']==checkpoints,arm)
            require(rec['encoder']==e and rec['arm']==arm and not rec['frozen_recurrent'],arm)
            require(rec['training']['all']['episodes']==checkpoints[-1] and rec['training']['warmup']['episodes']==checkpoints[0],arm)
            if initial is None:
                initial=rec['initial_weight_hashes']
            require(initial==rec['initial_weight_hashes'],arm)
            aa=receipt(base/arm/'evaluation.npz',rec['evaluation_receipt'])
            f=aa['feature_table']
            require(f.shape==(10,4,78), arm)
            close(f[:,:,64:74],np.eye(10)[np.repeat(np.arange(10),4).reshape(10,4)])
            close(f[:,:,74:],np.tile(np.eye(4),(10,1,1)))
            records[e,b]=rec
            for ep in checkpoints:
                scores=replay.replay(table,starts,aa,ep,rec)
                require(task=='grid' or scores['collisions']==0,arm)
                rows.append(dict(family=task,seed=seed,encoding=e,access=b,episode=ep,**scores))
        cp=str(checkpoints[0])
        for e in CODES:
            a,b=(records[e,t] for t in TIMING)
            require(a['training']['warmup']==b['training']['warmup'],e)
            require(a['checkpoint_weight_hashes'][cp]==b['checkpoint_weight_hashes'][cp],e)
            require(a['scores'][cp]==b['scores'][cp],e)
            hashes=[r['evaluation_receipt']['array_hashes'] for r in (a,b)]
            for k,v in hashes[0].items():
                if k=='feature_table' or k.startswith('checkpoint_'+cp+'_'):
                    require(v==hashes[1][k],(e,k))
    require(len(rows)==(32 if fixture else 1280),'row count')
    return rows

def analyze(rows,out):
    values={(r['family'],r['episode'],r['seed'],r['encoding'],r['access']):r for r in rows}
    require(len(values)==1280,'duplicate scores')
    estimates,contrasts,per_layout,decision=[],[],[],{}
    for task,lo in [('grid',69100),('graph',69200)]:
        keys=range(lo,lo+16)
        for ep in PHASES:
            for metric in METRICS:
                header=dict(family=task,episode=ep,metric=metric)
                delta={}
                for b in TIMING:
                    for e in CODES:
                        x=[values[task,ep,i,e,b][metric] for i in keys]
                        estimates.append(dict(**header,access=b,encoding=e,**stats(x)))
                        if e!=PC:
                            delta[b,e]=[values[task,ep,i,PC,b][metric]-values[task,ep,i,e,b][metric] for i in keys]
                for e in CODES:
                    d=[values[task,ep,i,e,'current'][metric]-values[task,ep,i,e,'delayed'][metric] for i in keys]
                    delta['current_minus_delayed',e]=d
                    if e!=PC:
                        delta['change_in_pair_contrast',e]=[x-y for x,y in zip(delta['current',e],delta['delayed',e],strict=True)]
                for (contrast,e),d in delta.items():
                    desc=dict(**header,contrast=contrast,encoding=e)
                    contrasts.append(dict(**desc,**stats(d),negative=sum(x<0 for x in d),positive=sum(x>0 for x in d)))
                    per_layout.extend(dict(**desc,seed=i,difference=v) for i,v in zip(keys,d,strict=True))
        bounds={r['encoding']:r['upper'] for r in contrasts if r['family']==task and
                r['metric']=='moves' and r['episode']==5000 and r['contrast']=='current'}
        require(len(bounds)==3,'incomplete decision')
        decision[task]=dict(upper_endpoints=bounds,conjunction=all(z<0 for z in bounds.values()))
    decision['both_families']=all(decision[t]['conjunction'] for t in ('grid','graph'))
    write(out/'means.csv',estimates)
    write(out/'contrasts.csv',contrasts)
    write(out/'paired.csv',per_layout)
    (out/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(json.dumps(decision,indent=2))

def main(path,out):
    fixture=path.name=='fixture'
    rows=audit(path,fixture)
    out.mkdir(exist_ok=False)
    write(out/'scores.csv',rows)
    if not fixture:
        analyze(rows,out)
    summary=dict(mode=path.name,roots=2 if fixture else 32,arms=16 if fixture else 256,arm_checkpoints=len(rows),
                 test_trips_reconstructed=len(rows)*198,probe_path_summaries_checked=len(rows)*48,
                 scores_sha256=digest(out/'scores.csv'),audit_sha256=digest(Path(__file__)),
                 replay_sha256=digest(Path(replay.__file__)),status='PASS')
    (out/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
