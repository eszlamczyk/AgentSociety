"""Call mix of a run from requests.jsonl (which has no prompt text).

Requests are labelled from (input, output) token sizes plus their position in
each agent's call sequence: needs_eval is the call before guidance -> plan, the
plan-completion emotion update the one before that, the message emotion update
the one before a chat reply. Labels are approximate ("?" = unclassified, mostly
message-triggered emotion updates, which run in a separate wave).

Usage: python3 call_mix.py logs/throughput/<run>/requests.jsonl
"""
import json,collections,sys
f=sys.argv[1]
rows=[json.loads(l) for l in open(f)]
by=collections.defaultdict(list)
for r in rows: by[r['agent_id']].append(r)
def base(r):
    i,o=r['input_tokens'],r['output_tokens']
    if i>=1950: return 'plan_detail'
    if 1000<=i<1950: return 'chat_reply'
    if r['step']==0 and 380<=i<=392 and o>=50: return 'initial_needs'
    if 362<=i<=392 and o>=85: return 'guidance'
    if 458<=i<=470: return 'dispatch_top'
    if 120<=i<=200 and o>=30: return 'dispatch_sub'
    if 325<=i<=365 and o<=12: return 'time_est'
    if i<330 and o<=20: return 'small(website/place/radius)'
    return '?'
tot=collections.Counter(); tin=collections.Counter(); tout=collections.Counter()
for a,v in by.items():
    v.sort(key=lambda r:r['start'])
    lab=[base(r) for r in v]
    for k in range(len(v)):
        if lab[k]=='guidance' and k+1<len(v) and lab[k+1]=='plan_detail':
            if k>=1 and lab[k-1]=='?' and v[k-1]['step']==v[k]['step']:
                lab[k-1]='needs_eval'
                if k>=2 and lab[k-2] in('?','dispatch_top') and v[k-2]['step']==v[k]['step'] and v[k-2]['output_tokens']>=35 and v[k-2]['input_tokens']>=440:
                    lab[k-2]='emotion_plan'
        if lab[k]=='chat_reply' and k>=1 and lab[k-1] in('?','dispatch_top') and v[k-1]['input_tokens']>=430:
            lab[k-1]='emotion_msg'
    for r,l in zip(v,lab):
        tot[l]+=1; tin[l]+=r['input_tokens']; tout[l]+=r['output_tokens']
N=len(rows); I=sum(tin.values()); O=sum(tout.values())
print(f'{"type":30s} {"calls":>6s} {"%calls":>6s} {"%in":>6s} {"%out":>6s} {"in/call":>7s} {"out/call":>8s}')
for l,n in tot.most_common():
    print(f'{l:30s} {n:6d} {n/N:6.1%} {tin[l]/I:6.1%} {tout[l]/O:6.1%} {tin[l]/n:7.0f} {tout[l]/n:8.0f}')
print('total',N,I,O)
