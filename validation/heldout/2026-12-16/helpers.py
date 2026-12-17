"""Independent review helpers. No port code or answer-key code used."""
import hashlib, json, os, re, sys
from pathlib import Path as P
def digest(b):return hashlib.sha256(b).hexdigest()
def sha(p):return digest(P(p).read_bytes())
def load(path):return json.loads(P(path).read_text())
def stable(raw):
    # Keep the labels of the elapsed time lines. Mask volatile values only.
    raw=re.sub(rb'(?m)^## Date = .+$',b'## Date = <volatile>',raw)
    return re.sub(rb'(?m)^(## +(?:total computation time|time on [^=\n]+?) = )[^ \n]+( min *)$',rb'\1<elapsed>\2',raw)
def norm(path,raw,default=False):
    if not path.endswith('.log.txt'):return raw
    raw=stable(raw)
    raw=re.sub(rb'(?m)^## (?:Build profile|GCC version|OpenBlas|  arch|  threads|  parallel type) +.*\n',b'',raw)
    raw=re.sub(rb'(?m)^(## Command Line Input = )\S+',rb'\1gemma',raw)
    if default:
        raw=re.sub(rb'(?m)^## gemma_fast mode = default[^\n]*\n',b'',raw,count=1)
    return raw
def files(root):
    return {str(p.relative_to(root)):p.read_bytes() for p in sorted(root.rglob('*')) if not p.is_symlink() and p.is_file()}
def first(a,b):
    if a==b:return None
    if a is None:return 'unexpected output, %d bytes'%len(b)
    if b is None:return 'absent, expected %d bytes'%len(a)
    i=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
    line=a.count(b'\n',0,i)+1
    col=i-a.rfind(b'\n',0,i)
    def window(x):return repr(x[max(0,i-15):i+25])[2:-1]
    return f'byte {i+1} (line {line}, column {col}): {window(a)!r} -> {window(b)!r}'
def differences(left,right,default=False):
    diff={}
    paths=set(left)|set(right)
    for f in sorted(paths,key=lambda f:(['exit','stdout','stderr'].index(f) if f in ('exit','stdout','stderr') else 3,f)):
        a=norm(f,left[f]) if f in left else None
        b=norm(f,right[f],default) if f in right else None
        if a!=b:diff[f]=first(a,b)
        elif default and f.endswith('.log.txt') and right[f].count(b'## gemma_fast mode = default')!=1:
            diff[f]='expected one default mode line'
    return diff
def dependencies(args):
    names=set()
    for i,arg in enumerate(args):
        if arg.startswith('data/'):
            if args[i-1]=='-bfile':names.update(arg+s for s in ('.bed','.fam','.bim'))
            else:names.add(arg)
    return sorted(names)
def expected(c):
    root='complete' if P('completed-'+c).is_file() else 'expected'
    return files(P(root)/c)
def hashes(f):
    return {k:digest(stable(v) if k.endswith('.log.txt') else v) for k,v in f.items()}
def collect():
    cases=load('calls.json')
    extra=load('supplement.json')
    assert not (cases.keys() & extra.keys())
    cases.update(extra)
    batches=load('batches.json')+load('extra_batches.json')
    return cases,batches
