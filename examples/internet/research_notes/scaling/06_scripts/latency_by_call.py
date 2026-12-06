"""Latency per call class and a linear fit of latency against output tokens.

Usage: python3 latency_by_call.py logs/throughput/<run>/requests.jsonl
"""
import json,sys,collections,statistics
rows=[json.loads(l) for l in open(sys.argv[1])]
def cls(r):
    i,o=r['input_tokens'],r['output_tokens']
    if i>=1950: return 'plan_detail'
    if i>=1000: return 'chat_reply'
    if 362<=i<=392 and o>=85: return 'guidance'
    if 458<=i<=470: return 'dispatch_top'
    if 120<=i<=200 and o>=30: return 'dispatch_sub'
    if o<=20: return 'short-answer (website/place/radius/duration)'
    return 'emotion/needs/other'
lat=collections.defaultdict(list); out=collections.Counter()
for r in rows: lat[cls(r)].append(r['latency_s']); out[cls(r)]+=r['output_tokens']
T=sum(sum(v) for v in lat.values())
for k,v in sorted(lat.items(),key=lambda kv:-sum(kv[1])):
    print(f'{k:46s} n={len(v):6d} mean {statistics.mean(v):6.2f}s median {statistics.median(v):6.2f}s  share of summed latency {sum(v)/T:5.1%}  out tok/call {out[k]/len(v):5.0f}')
# linear fit latency ~ a + b*out
xs=[r['output_tokens'] for r in rows]; ys=[r['latency_s'] for r in rows]
mx,my=statistics.mean(xs),statistics.mean(ys)
b=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs); a=my-b*mx
print(f'latency ~ {a:.2f}s + {b*1000:.0f} ms per output token (all calls)')
print('errors field nonzero:',sum(1 for r in rows if r.get('errors')))
