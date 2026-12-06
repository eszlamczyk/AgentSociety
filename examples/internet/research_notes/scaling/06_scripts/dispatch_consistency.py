"""Top-level dispatch and place analysis from a run log ($DEBUG$ lines):
agreement with the planner's step type, and how far the answer is fixed by the
intention text (majority-answer share and conditional entropy for intentions
seen at least five times). Also counts no-op moves and failed-step skips.

Usage: python3 dispatch_consistency.py logs/throughput/<run>.log
"""
import re,collections,sys,math
f=sys.argv[1]
pat=re.compile(r"top-level dispatch for (\S+): step_type='?([^' ]*)'? intention=(.*) -> (\S+)")
pa=re.compile(r"MoveBlock place-analysis \(agent (\d+), intention=(.*)\) -> '([^']*)'")
norm=lambda s: re.sub(r'[^a-z0-9 ]','',s.lower()).strip()
T={'mobility':'MobilityBlock','social':'SocialBlock','economy':'EconomyBlock','other':'OtherBlock'}
conf=collections.Counter(); per=collections.defaultdict(collections.Counter); n=0
pper=collections.defaultdict(collections.Counter); pn=0
noop=0; distrust=0; failed=collections.Counter()
for line in open(f,errors='replace'):
    m=pat.search(line)
    if m:
        n+=1; t,i,b=m.group(2),norm(m.group(3)),m.group(4)
        conf[(t,b)]+=1; per[i][b]+=1; continue
    m=pa.search(line)
    if m:
        pn+=1; pper[norm(m.group(2))][m.group(3)]+=1; continue
    if 'NO-OP' in line: noop+=1
    if 'distrusting no-op' in line: distrust+=1
    if 'skipping instead of aborting' in line: failed[1]+=1
print('dispatches',n)
agree=sum(v for (t,b),v in conf.items() if T.get(t)==b)
print('agree with plan type',agree,f'{agree/n:.1%}')
for k,v in conf.most_common(16): print('  ',k,v)
def consist(per,label):
    tot=sum(sum(c.values()) for c in per.values())
    maj=sum(max(c.values()) for c in per.values())
    rep={k:c for k,c in per.items() if sum(c.values())>=5}
    rt=sum(sum(c.values()) for c in rep.values()); rm=sum(max(c.values()) for c in rep.values())
    # conditional entropy H(out|intention) vs H(out)
    allc=collections.Counter()
    for c in per.values(): allc.update(c)
    H=lambda c: -sum(v/sum(c.values())*math.log2(v/sum(c.values())) for v in c.values())
    Hc=sum(sum(c.values())/rt*H(c) for c in rep.values())
    print(label,'distinct intentions',len(per),'| intentions seen>=5:',len(rep),'covering',rt,f'({rt/tot:.0%}) of calls; majority-answer share among them {rm/rt:.1%}; H(out)={H(allc):.2f} bits, H(out|intention, repeated)={Hc:.2f} bits')
    mixed=sorted(rep.items(),key=lambda kv:-(sum(kv[1].values())-max(kv[1].values())))[:8]
    for k,c in mixed: print('    ',k,dict(c))
consist(per,'DISPATCH')
if pn: consist(pper,'PLACE-ANALYSIS')
print('noop',noop,'distrust',distrust,'failed-step skips',failed[1])
