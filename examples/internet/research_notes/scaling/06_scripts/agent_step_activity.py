"""Share of agent-steps that make any LLM call, calls per active agent-step,
and sample per-agent call sequences as (input, output) token pairs.

Usage: python3 agent_step_activity.py logs/throughput/<run>/requests.jsonl <n_agents> <n_steps>
"""
import json,collections,sys
f=sys.argv[1]; nag=int(sys.argv[2]); nst=int(sys.argv[3])
rows=[json.loads(l) for l in open(f)]
print('requests',len(rows),'in tok',sum(r['input_tokens'] for r in rows),'out',sum(r['output_tokens'] for r in rows))
by=collections.defaultdict(list)
for r in rows: by[(r['step'],r['agent_id'])].append(r)
print('agent-steps with >=1 call',len(by),'of',nag*nst, f'{len(by)/(nag*nst):.1%}')
c=collections.Counter(len(v) for v in by.values())
print('calls per active agent-step:',sorted(c.items())[:25])
# excluding step 0
by1={k:v for k,v in by.items() if k[0]>0}
print('excluding step0: active',len(by1),'of',nag*(nst-1),f'{len(by1)/(nag*(nst-1)):.1%}','calls',sum(len(v) for v in by1.values()))
# input-token histogram around 400-520
h=collections.Counter()
for r in rows:
    if 430<=r['input_tokens']<=560: h[(r['input_tokens']//10*10, min(r['output_tokens']//10*10,120))]+=1
for k in sorted(h): 
    if h[k]>40: print(k,h[k])
# sample sequences
import random
random.seed(1)
ks=[k for k in by1 if len(by1[k])>=6]
for k in random.sample(ks,6):
    v=sorted(by1[k],key=lambda r:r['start'])
    print(k,[(r['input_tokens'],r['output_tokens']) for r in v])
