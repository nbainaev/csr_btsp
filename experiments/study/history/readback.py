"""Independent enumeration of test pairs, using the released predictions only."""
import hashlib
import json
from pathlib import Path
import statistics
import sys
import numpy as np


def score(path):
    with np.load(path,allow_pickle=False) as data:
        cells = data["test_cells"].astype(int)
        acts = data["test_actions"].astype(int)
        cues = data["layout"].reshape(-1)[cells]
        train = data["fit_cells"].astype(int)
        train_actions = data["fit_actions"].astype(int)
        assert not set(map(tuple,np.c_[cells[:,0],acts])).intersection(
            map(tuple,np.c_[train[:,0],train_actions]))
        for s,a in [(cells,acts),(train,train_actions)]:
            assert s.shape == (len(a),13) and a.shape[1]==12 and (s!=54).all()
            assert (a>=0).all() and (a<4).all() and (s>=0).all() and (s<100).all()
            row = (s[:,:-1]//10 + (a==3) - (a==2)).clip(0,9)
            col = (s[:,:-1]%10 + (a==1) - (a==0)).clip(0,9)
            np.testing.assert_array_equal(row*10+col,s[:,1:])
        x,y = cells[:,-1]%10,cells[:,-1]//10
        good = np.column_stack((x>4,x<4,y>5,y<5))
        np.testing.assert_array_equal(good,data["test_optimal"])
        arms = data["arm_names"].tolist()
        assert len(set(arms))==len(arms)==4
        actor = data["actor_probability"]
        assert np.isfinite(actor).all() and (actor>=0).all()
        np.testing.assert_allclose(actor.sum(axis=2),1,atol=2e-14,rtol=0)
        probabilities = np.concatenate([actor,
            np.eye(4)[data["decoder_hidden_action"]],
            np.eye(4)[data["decoder_hidden_cue_action"]]],axis=0)
        accuracy = (data["cue_prediction"] == cues[None,:,-1]).mean(axis=1)*100
    out = {arm:{"cue_accuracy": float(accuracy[m])} for m,arm in enumerate(arms)}
    # Within each cue and last action, compare both possible assignments of
    # every eligible pair of histories to their two landing cells.
    sums = np.zeros((2,len(probabilities)))
    sizes = [0,0]
    for cue in range(10):
        for move in range(4):
            rows = np.flatnonzero((cues[:,-2]==cue) & (acts[:,-1]==move))
            first,second = [rows[k] for k in np.triu_indices(len(rows),1)]
            disjoint = ~np.any(good[first] & good[second],axis=1)
            i,j = first[disjoint],second[disjoint]
            same = cues[i,-1]==cues[j,-1]
            sizes[0] += len(i)
            sizes[1] += int(same.sum())
            changes = good[i].astype(float) - good[j]
            for k,p in enumerate(probabilities):
                margins = ((p[i]-p[j])*changes).sum(axis=1)
                sums[0,k] += margins.sum()
                sums[1,k] += margins[same].sum()
    assert sizes[0]>=sizes[1]>0
    for b,subset in enumerate(["last_token","last_token_current_cue"]):
        for k,mode in enumerate(["actor","decoder_hidden","decoder_hidden_cue"]):
            for m,arm in enumerate(arms):
                out[arm][subset+"/"+mode]=float(sums[b,k*4+m]*50/sizes[b])
    return out, sizes

def main(folder):
    data = json.loads((folder/"results.json").read_text())
    full = data["design"]=="full"
    seeds = list(range(9910,9926)) if full else [9900]
    assert [r["seed"] for r in data["results"]]==seeds
    contrasts = {}
    errors = []
    sizes = []
    for r in data["results"]:
        path = folder / (str(r["seed"])+".npz")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r["audit_sha256"]
        arms,n = score(path)
        assert [r["pairs"][s] for s in ("last_token","last_token_current_cue")]==n
        sizes.append(n)
        for arm,values in arms.items():
            for measure,observed in values.items():
                errors.append(abs(observed-r["arms"][arm][measure]))
        for regimen in ("frozen","joint"):
            for measure,x in arms["pair_count__"+regimen].items():
                diff = x-arms["cue_count__"+regimen][measure]
                errors.append(abs(diff-r["pair_minus_cue"][regimen][measure]))
                contrasts.setdefault((regimen,measure),[]).append(diff)
    for (regimen,measure),values in contrasts.items():
        reported = data["paired_summary"][regimen][measure]
        mean = statistics.mean(values)
        errors.append(abs(mean-reported["mean"]))
        if full:
            half_width = 2.131449545559323*statistics.stdev(values)/4
            errors.extend([abs(mean-half_width-reported["ci95"][0]),
                           abs(mean+half_width-reported["ci95"][1])])
    assert max(errors)<1e-10
    print(json.dumps(dict(units=len(seeds),checks=len(errors),max_abs_error=max(errors),
                          pairs_by_seed=sizes),indent=2))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions for the independent readback")
    main(Path(sys.argv[1]))

