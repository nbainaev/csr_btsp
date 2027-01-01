"""Audit and summarize the crossed comparison. Never optimize over setting blocks."""
from pathlib import Path
import sys, csv, json, statistics, hashlib, itertools
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import replay
from replay import loadj,require,close,receipt,digest
from reduce import stats,write,PHASES,METRICS

CODES=('cue_count','cue_presence','pair_count','pair_presence')
PC='pair_count'
SOL=Path(__file__).resolve().parents[1]/'sol'
def audit(path,fixture):
    expected=([('grid',68001),('graph',68002)] if fixture else
              [('grid',i) for i in range(68100,68116)]+[('graph',i) for i in range(68200,68216)])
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
        arms=[f'{e}__{b}' for e,b in itertools.product(CODES,CODES)]
        require(sorted(loadj(base/'finished.json')['arms'])==sorted(arms),base)
        initial=None
        feat={}
        for arm in arms:
            e,b=arm.split('__')
            rec=loadj(base/arm/'result.json')
            require(rec['config']==settings[b] and rec['checkpoints']==checkpoints,arm)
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
            z=f[:,:,:64]
            if e.startswith('cue_'):
                close(z,np.repeat(z[:,:1,:],4,axis=1))
            else:
                require(not np.allclose(z,np.repeat(z[:,:1,:],4,axis=1)),arm)
            key=e,settings[b]['window_length']
            if key in feat:
                np.testing.assert_array_equal(feat[key],z)
            feat[key]=z
            for ep in checkpoints:
                scores=replay.replay(table,starts,aa,ep,rec)
                require(task=='grid' or scores['collisions']==0,arm)
                rows.append(dict(family=task,seed=seed,encoding=e,block=b,episode=ep,**scores))
        for window in (3,5,25):
            # Under shared projection the observation counts equal the sum of pair counts.
            close(feat['cue_count',window][:,0,:],feat['pair_count',window].sum(axis=1))
            for a,b in [('cue_presence','cue_count'),('pair_presence','pair_count')]:
                require(not np.allclose(feat[a,window],feat[b,window]),'collapsed entries')
    require(len(rows)==(64 if fixture else 2560),'row count')
    return rows

def analyze(rows,out):
    values={(r['family'],r['episode'],r['seed'],r['encoding'],r['block']):r for r in rows}
    require(len(values)==2560,'duplicate scores')
    estimates,contrasts,per_layout,decision=[],[],[],{}
    for task,lo in [('grid',68100),('graph',68200)]:
        keys=range(lo,lo+16)
        for ep in PHASES:
            for metric in METRICS:
                for block in (*CODES,'equal','diagonal'):
                    header=dict(family=task,episode=ep,metric=metric,block=block)
                    vs={}
                    for e in CODES:
                        bs=CODES if block=='equal' else ((e,) if block=='diagonal' else (block,))
                        vs[e]=[statistics.fmean(values[task,ep,i,e,b][metric] for b in bs) for i in keys]
                        estimates.append(dict(**header,encoding=e,**stats(vs[e])))
                    for other in CODES:
                        if other==PC:
                            continue
                        delta=[x-y for x,y in zip(vs[PC],vs[other],strict=True)]
                        contrasts.append(dict(**header,left=PC,right=other,**stats(delta),
                                              negative=sum(x<0 for x in delta),positive=sum(x>0 for x in delta)))
                        per_layout.extend(dict(**header,left=PC,right=other,seed=i,difference=d)
                                          for i,d in zip(keys,delta,strict=True))
        bounds={r['right']:r['upper'] for r in contrasts if r['family']==task and
                r['metric']=='moves' and r['episode']==5000 and r['block']=='equal'}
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
    summary=dict(mode=path.name,roots=2 if fixture else 32,arms=32 if fixture else 512,arm_checkpoints=len(rows),
                 test_trips_reconstructed=len(rows)*198,probe_path_summaries_checked=len(rows)*48,
                 scores_sha256=digest(out/'scores.csv'),audit_sha256=digest(Path(__file__)),
                 replay_sha256=digest(Path(replay.__file__)),status='PASS')
    (out/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
