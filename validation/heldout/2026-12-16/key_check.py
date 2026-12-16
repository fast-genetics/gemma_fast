"""Spot-check committed cases including expected files retained only as SHA-256."""
from helpers import *
import subprocess,shlex
root=P('port/tests/key')
old=P('port/validation/heldout/2026-12-15')
cases={s.split('\t')[0]:s.split('\t')[1] for s in (root/'cases.tsv').read_text().splitlines() if s and not s.startswith('#')}
mine=load('manifest.json')
args={tuple(c['args']) for c in mine['calls'].values()}
print('bundled overlap',sum(tuple(v.split()) in args for v in cases.values()))
print('prior overlap',[c['name'] for c in load(old/'calls.json') if tuple(c['args']) in args])
print('shared hashes',len({sha(p) for p in (root/'data').iterdir() if p.is_file()}&set(mine['inputs'].values())))
want=['gk1_small','gk2_small','gk1_small_bimbam','eigen_small','lmm4_small_du','lmm4_small_bimbam_anno','mv4_small_crt','err_eigen_two_traits','lm4_small']
assert all(n in cases for n in want)
d=P('key-sample')
if '--read-only' not in sys.argv:
    d.mkdir()
if '--read-only' not in sys.argv:(d/'output').mkdir()
cmds=['set -eu']
for n in want:
    cmds.append(f"rc=0; gemma {shlex.join(cases[n].split())} -outdir output -o {n} >{n}.stdout 2>{n}.stderr || rc=$?; echo $rc >{n}.status")
if '--read-only' not in sys.argv:subprocess.run(['docker','--host=unix:///var/run/docker.sock','run','--rm','--network','none','--ulimit','core=0','-v',str(d.resolve())+':/work','-v',str((root/'data').resolve())+':/work/data:ro','-w','/work','-i','gemma-holdout:0.98.5','sh'],input=('\n'.join(cmds)+'\n').encode(),check=True)
count=checked=big=0
for line in (root/'manifest.tsv').read_text().splitlines():
    n,f,size,h=line.split('\t')
    path=root/'expected'/n/f
    if path.exists():
        assert path.stat().st_size==int(size) and sha(path)==h
        checked+=1
    else:assert int(size)>200000
    if n not in want:continue
    p=d/(n+'.'+f) if f in ['status','stdout','stderr'] else d/'output'/f
    x=p.read_bytes()
    if f.endswith('.log.txt'):x=norm(f,x).replace(b"## Date = <volatile>\n",b"").split(b'## Computation Time:')[0]
    assert digest(x)==h and len(x)==int(size),(n,f,len(x),size)
    count+=1
    if not path.exists():big+=1
print('Verified',checked,'stored files. From pinned original',len(want),'cases',count,'outputs incl.',big,'hash-only.')
