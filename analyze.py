import json, numpy as np, collections, sys
from scipy.stats import wilcoxon
def load(n): return json.load(open(f'{n}.json'))
def grp(rs, key):
    d=collections.defaultdict(list)
    for x in rs: d[key(x)].append(x)
    return d
def ms(xs,k): v=np.array([x[k] for x in xs],float); return v.mean(), v.std(ddof=1) if len(v)>1 else 0
if __name__=='__main__':
    which=sys.argv[1]
    if which=='ablation':
        d=grp(load('ablation'), lambda x:(x['method'], x.get('variant','')))
        for k,xs in d.items(): print(k, *(f"{m}={ms(xs,m)[0]:.3f}" for m in ['throughput','conf_per_1k','miscoverage','stuck','gridlocked_end','max_wait']))
    if which=='sens':
        r=load('sensitivity')
        d=grp([x for x in r if 'alpha' in x], lambda x:(x['method'],x['alpha']))
        for k in sorted(d): print(k, *(f"{m}={ms(d[k],m)[0]:.4f}" for m in ['throughput','conf_per_1k','miscoverage','guard_mean']))
        d=grp([x for x in r if 'gfix' in x], lambda x:x['gfix'])
        for k in sorted(d): print('fix',k, *(f"{m}={ms(d[k],m)[0]:.4f}" for m in ['throughput','conf_per_1k','miscoverage']))
        for p in ['gamma','window']:
            d=grp([x for x in r if p in x], lambda x:x[p])
            for k in sorted(d): print(p,k, *(f"{m}={ms(d[k],m)[0]:.4f}" for m in ['throughput','conf_per_1k','miscoverage']))
    if which=='rob':
        r=load('robustness')
        for p in ['severity','burst_rate','n_humans','drift']:
            d=grp([x for x in r if p in x], lambda x:(x[p],x['method']))
            for k in sorted(d, key=str): print(p,k, *(f"{m}={ms(d[k],m)[0]:.4f}" for m in ['throughput','conf_per_1k','miscoverage','stuck']))
    if which=='B':
        d=grp(load('layoutB'), lambda x:(x['cfg']['N'],x['method']))
        for k in sorted(d): print(k, *(f"{m}={ms(d[k],m)[0]:.4f}" for m in ['throughput','conf_per_1k','miscoverage','stuck']))
    if which=='priv':
        d=grp(load('privacy'), lambda x:x['sigma_dp'])
        for k in sorted(d): print(k, d[k][0]['eps'], *(f"{m}={ms(d[k],m)[0]:.4f}" for m in ['throughput','conf_per_1k','miscoverage']))
    if which=='cold':
        d=grp(load('coldstart'), lambda x:x['method'])
        for k in d: print(k, *(f"{m}={ms(d[k],m)[0]:.4f}" for m in ['throughput','conf_per_1k','v5_conf_per_1k','guard_mean']))
