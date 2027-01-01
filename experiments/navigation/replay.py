"""Audit the archived fits directly from evaluation receipts, independent of study imports."""
from pathlib import Path
import sys, hashlib, json, csv, math
import numpy as np

def loadj(path):
    return json.loads(path.read_text())

def require(ok, why):
    if not ok:
        raise RuntimeError(why)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def close(x, y):
    np.testing.assert_allclose(x, y, rtol=2e-13, atol=1e-13)

def receipt(path, r):
    require(digest(path) == r['sha256'], path)
    with np.load(path,allow_pickle=False) as z:
        a = dict(z)
    require({k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in a.items()} == r['array_hashes'], path)
    require(all(np.isfinite(v).all() for v in a.values()), path)
    return a

def check_data(base, task, seed):
    data = loadj(base/'data.json')
    d = receipt(base/'data.npz',data['data_receipt'])
    table, labels = d['destinations'], d['layout']
    require((data['task'],data['seed']) == (task,seed) and table.shape==(100,4), base)
    require(labels.shape==(100,) and np.all(np.bincount(labels)==10), base)
    states = np.arange(100)
    if task=='grid':
        r,c = divmod(states,10)
        expected = np.array([states-(c>0),states+(c<9),states-10*(r>0),states+10*(r<9)]).T
        np.testing.assert_array_equal(expected,table)
    else:
        require(np.all(np.diff(np.sort(table,axis=1),axis=1)>0) and np.all(table!=states[:,None]), base)
        for i,k in enumerate(['cycle_1','cycle_2']):
            order = np.array(data['topology'][k])
            np.testing.assert_array_equal(np.sort(order),states)
            np.testing.assert_array_equal(table[order,2*i], np.roll(order,-1))
            np.testing.assert_array_equal(table[order,2*i+1],np.roll(order,1))
    np.testing.assert_array_equal(np.sort(d['evaluation_starts']),np.repeat(states[states!=54],2))
    for k in ('probe','encoder'):
        s,o,a = [d[k+'_'+field] for field in ('states','cues','actions')]
        np.testing.assert_array_equal(s[:,1:],table[s[:,:-1],a])
        np.testing.assert_array_equal(o,labels[s])
    require(d['probe_actions'].shape==(48,100),base)
    return table, d['evaluation_starts']

def replay(t, starts, aa, ep, result):
    tapes = {k:aa[f'checkpoint_{ep}_{k}'] for k in ('actions','hits','steps','returns','collisions','probe_totals')}
    actions = tapes['actions']
    require(actions.shape==(198,100) and starts.shape==(198,), 'bad shape')
    loc=starts.copy()
    reward=np.zeros(198)
    collisions=np.zeros(198,dtype=int)
    steps=np.zeros_like(collisions)
    for k in range(100):
        a=actions[:,k]
        live=loc!=54
        require(np.all(a[live]<4) and np.all(a[~live]==255),'terminal or padding')
        new=t[loc[live],a[live]]
        wall=new==loc[live]
        collisions[live]+=wall
        reward[live]+=(.99**k)*((new==54).astype(float)-.02-.1*wall)
        steps[live]+=1
        loc[live]=new
    hits=loc==54
    for name,value in [('steps',steps),('hits',hits),('collisions',collisions),('returns',reward)]:
        close(tapes[name],value)
    p=tapes['probe_totals']
    require(p.shape==(48,2) and np.all(p>=0) and np.all(p[:,1]<=100) and np.all(p[:,1]==np.floor(p[:,1])),'probes')
    nll,accuracy=p.sum(axis=0)/4800
    recorded=result['scores'][str(ep)]
    for key,v in dict(mean_steps=steps.mean(),success=hits.mean(),discounted_return=reward.mean(),mean_collisions=collisions.mean(),hits=hits.sum(),transitions=steps.sum(),episodes=198).items():
        close(recorded['control'][key],v)
    for key,v in dict(nll=nll,accuracy=accuracy,transitions=4800).items():
        close(recorded['prediction'][key],v)
    return dict(moves=steps.mean(),success=hits.mean(),returns=reward.mean(),collisions=collisions.mean(),accuracy=accuracy,nll=nll)

def main(path,out):
    fixture=path.name=='fixture'
    expected=([('grid',67001),('graph',67002)] if fixture else
              [('grid',i) for i in range(67100,67116)]+[('graph',i) for i in range(67200,67216)])
    checkpoints=[4,29] if fixture else [200,500,1000,2500,5000]
    m=loadj(path/'manifest.json')
    end=loadj(path/'finished.json')
    require(end['source_manifest_sha']==m['source_manifest']['sha256']==digest(Path('sol/SOURCE.sha256')),'source hash')
    require(sorted((r['task'],r['seed']) for r in end['completed'])==sorted(expected),'incomplete')
    require(m['roots']==[list(r) for r in expected] and m['checkpoints']==checkpoints,'different sample')
    selected={p.parent.name:loadj(p)['params'] for p in Path('sol/selections').glob('*/selection.json')}
    require(len(selected)==8 and selected==m['selected_configs'],'settings')
    matched=['shuffled_pair_count_matched','gaussian_norm_matched_pair_settings']
    learners=['transfer_learned_frozen','transfer_matched_random_frozen']
    rows=[]
    for task,seed in expected:
        base=path/task/f'seed_{seed}'
        table,starts=check_data(base,task,seed)
        arms=list(selected)+matched+(learners if task=='grid' else [])
        require(sorted(loadj(base/'finished.json')['arms'])==sorted(arms),base)
        records,features={},{}
        for arm in arms:
            rec=loadj(base/arm/'result.json')
            require(rec['config']==selected.get(arm,selected['pair_count']) and rec['checkpoints']==checkpoints,arm)
            require(rec['arm']==arm and rec['frozen_recurrent']==(arm in learners),arm)
            require(rec['training']['all']['episodes']==checkpoints[-1] and rec['training']['warmup']['episodes']==checkpoints[0],arm)
            aa=receipt(base/arm/'evaluation.npz',rec['evaluation_receipt'])
            f=aa['feature_table']
            require(f.shape==(10,4,78), arm)
            close(f[:,:,64:74],np.eye(10)[np.repeat(np.arange(10),4).reshape(10,4)])
            close(f[:,:,74:],np.tile(np.eye(4),(10,1,1)))
            records[arm],features[arm]=rec,f[:,:,:64]
            for ep in checkpoints:
                scores=replay(table,starts,aa,ep,rec)
                require(task=='grid' or scores['collisions']==0,arm)
                rows.append(dict(family=task,seed=seed,arm=arm,episode=ep,**scores))
        pc=records['pair_count']['initial_weight_hashes']
        for arm in arms:
            ini=records[arm]['initial_weight_hashes']
            require(ini['actor']==pc['actor'] and ini['critic']==pc['critic'],arm)
            for k,v in pc['rnn'].items():
                if k!='Wh' or arm not in learners:
                    require(ini['rnn'][k]==v,arm)
        close(features['raw'],np.zeros((10,4,64)))
        for arm in ('cue_presence','cue_count'):
            close(features[arm],np.repeat(features[arm][:,:1,:],4,axis=1))
        close(np.linalg.norm(features[matched[1]],axis=2),np.linalg.norm(features['pair_count'],axis=2))
        for arm in matched:
            require(not np.allclose(features[arm],features['pair_count']),arm)
        if task=='grid':
            donor=loadj(base/'donor.json')
            require(donor['seed']==seed+30000 and donor['paths']==(8 if fixture else 2500), 'donor')
            hashes=[]
            for arm in learners:
                rec=records[arm]
                close(features[arm],features['pair_count'])
                hashes.append(rec['initial_weight_hashes']['rnn']['Wh'])
                require(all(rec['checkpoint_weight_hashes'][str(ep)]['rnn']['Wh']==hashes[-1] for ep in checkpoints),arm)
                close(rec['initial_recurrent_norm'],rec['final_recurrent_norm'])
            require(hashes[0]==donor['final_parameter_hashes']['Wh'] and hashes[0]!=hashes[1],'core')
            close(*(records[a]['initial_recurrent_norm'] for a in learners))
    require(len(rows)==(44 if fixture else 1760),'row count')
    out.mkdir(exist_ok=False)
    with (out/'scores.csv').open('x') as h:
        writer=csv.DictWriter(h,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary=dict(mode=path.name,roots=len(expected),arms=len(rows)//len(checkpoints),arm_checkpoints=len(rows),
                 test_trips_reconstructed=len(rows)*198,probe_path_summaries_checked=len(rows)*48,
                 scores_sha256=digest(out/'scores.csv'),audit_sha256=digest(Path(__file__)),
                 source_sha256=end['source_manifest_sha'],status='PASS')
    (out/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
