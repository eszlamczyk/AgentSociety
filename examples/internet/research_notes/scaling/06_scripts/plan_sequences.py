"""Plan sequences per agent from plan_logs.jsonl: repeated targets, time between
consecutive plans by need, emotion-word distribution at plan start, plans with
a sleep step per agent, plans started per hour.

Usage: python3 plan_sequences.py logs/<run>/plan_logs/plan_logs.jsonl
"""
import json,collections,sys,re,math
f=sys.argv[1]
rows=[json.loads(l) for l in open(f)]
rows.sort(key=lambda r:r['timestamp'])
norm=lambda s: re.sub(r'[^a-z0-9 ]','',str(s).lower()).strip()
print('plans',len(rows),'keys',list(rows[0].keys()))
by=collections.defaultdict(list)
for r in rows: by[r['agent_id']].append(r)
def tmin(s):
    m=re.match(r'day(\d+) (\d+):(\d+):(\d+)',s); return int(m.group(1))*1440+int(m.group(2))*60+int(m.group(3))
same_t=same_need=same_plan=pairs=0
gaps=collections.defaultdict(list)
emo=collections.Counter(); emo_change=0
need=collections.Counter(); nsteps=collections.Counter()
for a,v in by.items():
    for r in v:
        emo[r.get('emotion')]+=1; need[r.get('need')]+=1; nsteps[r.get('n_steps')]+=1
    for p,q in zip(v,v[1:]):
        pairs+=1
        if norm(p['plan_target'])==norm(q['plan_target']): same_t+=1
        if p['need']==q['need']: same_need+=1
        if norm(p['plan_target'])==norm(q['plan_target']) and [norm(s['intention']) for s in p['steps']]==[norm(s['intention']) for s in q['steps']]: same_plan+=1
        if p.get('emotion')!=q.get('emotion'): emo_change+=1
        gaps[p['need']].append(tmin(q['sim_time'])-tmin(p['sim_time']))
print('consecutive pairs',pairs,'same target',f'{same_t/pairs:.1%}','same need',f'{same_need/pairs:.1%}','identical plan',f'{same_plan/pairs:.1%}')
print('needs',need.most_common())
print('n_steps',sorted(nsteps.items()))
tot=sum(emo.values()); H=-sum(v/tot*math.log2(v/tot) for v in emo.values())
print('emotion at plan start:',[(k,f'{v/tot:.0%}') for k,v in emo.most_common(8)],'distinct',len(emo),f'entropy {H:.2f} bits (max for 21 words 4.39)')
print('emotion word differs from previous plan of same agent:',f'{emo_change/pairs:.1%}')
import statistics
for k,g in gaps.items():
    g=sorted(g); print('  need',k,'n',len(g),'plan-to-next-plan minutes: median',statistics.median(g),'p25',g[len(g)//4],'p75',g[3*len(g)//4],'share<=10min',f'{sum(x<=10 for x in g)/len(g):.0%}')
# sleep fragmentation: plans whose target mentions sleep/rest per agent
sl=collections.Counter()
for a,v in by.items():
    n=sum(1 for r in v if 'sleep' in norm(r['plan_target']) or any('sleep' in norm(s['intention']) for s in r['steps']))
    sl[n]+=1
print('plans containing a sleep step per agent (count of agents):',sorted(sl.items()))
# by hour: plans started
hr=collections.Counter(tmin(r['sim_time'])%1440//60 for r in rows)
print('plans started per hour:',[hr.get(h,0) for h in range(24)])
