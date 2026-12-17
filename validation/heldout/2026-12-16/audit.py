"""After the first run only. Read saved files. Never execute the port."""
from verdict import *
import math
def header(fs):
    # The released mode marker pads "mode" with two spaces; the frozen parser expected one.
    # Adjust only the documented marker and require exactly one occurrence for default logs.
    result={}
    for key,b in fs.items():
        if key.endswith('.log.txt'):
            b=b.replace(b'## gemma_fast mode  = default,',b'## gemma_fast mode = default,')
        result[key]=b
    return result
def changes(a,b):
    # Printed table deltas; use relative differences except beta scaled by reported se.
    r=[]
    for path in sorted(a.keys()&b.keys()):
        if not path.endswith('.assoc.txt') or a[path]==b[path]:continue
        l=a[path].splitlines()
        q=b[path].splitlines()
        if not l or not q or len(q)!=len(l) or l[0]!=q[0]:
            r.append((path,'shape',len(l),len(q)))
            continue
        fields=[asstr(x) for x in l[0].split(b'\t')]
        for i,(x,y) in enumerate(zip(l,q),1):
            if x==y:continue
            xs,ys=x.split(b'\t'),y.split(b'\t')
            if len(xs)!=len(ys) or len(xs)!=len(fields):
                r.append((path,'fields',i,len(xs),len(ys)))
                continue
            for key,old,new in zip(fields,xs,ys):
                if old==new:continue
                try:
                    f,g=float(old),float(new)
                    denom=float(xs[fields.index('se')]) if key=='beta' and 'se' in fields else f
                    d=abs((f-g)/denom) if denom and all(map(math.isfinite,[f,g,denom])) else None
                    cross=[t for t in (5e-8,0.05) if key.startswith('p_') and (f<t)!=(g<t)]
                except (ValueError,OverflowError):
                    d=None;cross=[]
                r.append((path,key,i,asstr(xs[1]),asstr(old),asstr(new),d,cross))
    return r
def explain(m):
    first=load('first.json')
    mode={}
    ds={}
    hist=collections.Counter()
    for category,group in [('calls',m['case_order']),('batch',[b['name'] for b in m['batches']])]:
        for name in group:
            x=files(P('exact')/name)
            y=files(P('default')/name)
            assert differences(x,y,True)==first[category][name]['default_vs_exact']
            for f,z in y.items():
                if f.endswith('.log.txt'):
                    hist.update([line.decode() for line in z.splitlines() if line.startswith(b'## gemma_fast mode')])
            clean=header(y)
            r=differences(x,clean,True)
            if r:
                mode[name]=r
                ds[name]=changes(x,clean)
    P('mode-audit.json').write_text(json.dumps(mode,indent=1))
    P('table-deltas.json').write_text(json.dumps(ds,indent=1))
    print('Default headers',hist)
    rows=[(s,n,first[s][n],mode.get(n,{})) for s in first for n in first[s]]
    with P('first-differences.tsv').open('w') as out:
        wr=csv.writer(out,delimiter='\t')
        wr.writerow(['category','case','exact vs GEMMA','default vs exact as recorded','default vs exact excluding documented header','default vs GEMMA as recorded'])
        def short(d):return next((k+' '+v for k,v in d.items()),'identical')
        wr.writerows((s,n,short(r['exact']),short(r['default_vs_exact']),short(f),short(r['default_vs_gemma'])) for s,n,r,f in rows)
    for s in first:
        print(s,'exact vs GEMMA',sum(bool(r['exact']) for r in first[s].values()),'raw default vs exact',sum(bool(r['default_vs_exact']) for r in first[s].values()),'without mode line', sum(n in mode for n in first[s]))
    print('Delta columns',collections.Counter(t[1] for l in ds.values() for t in l))
    print('Threshold changes',sum(1 for l in ds.values() for t in l if len(t)==8 and t[-1]))
if __name__=='__main__':explain(load('manifest.json'))
