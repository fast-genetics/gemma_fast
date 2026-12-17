"""Post-verdict checks. Verify original behaviour of one small model and test the sweep with fake output."""
from pathlib import Path as P
from unittest.mock import patch
from types import SimpleNamespace
import subprocess,os,sys,json,shlex
plain='--no-wrapper' in sys.argv
root=P('more-checks' if plain else 'allocator-check')
root.mkdir()
# Run the same short null-model case with different allocator contents, in fresh directories.
args=json.loads(P('manifest.json').read_text())['calls']['joint']['args']
for name,extra in [('normal',[]),('nocache',['-e','GLIBC_TUNABLES=glibc.malloc.tcache_count=0']),('filled',['-e','GLIBC_TUNABLES=glibc.malloc.tcache_count=0','-e','MALLOC_PERTURB_=1'])]:
    d=root/name
    (d/'output').mkdir(parents=True)
    cmd=['gemma'] if plain else ['sh','-c','timeout 60 gemma "$@"; code=$?; exit "$code"','sh']
    p=subprocess.run(['docker','--host=unix:///var/run/docker.sock','run','--rm','--network','none','--ulimit','core=0',*extra,'-v',str(d.resolve())+':/work','-v',str(P('data').resolve())+':/work/data:ro','-w','/work','gemma-holdout:0.98.5',*cmd,*args],capture_output=True)
    log=d/'output/result.log.txt'
    print(name,p.returncode,p.stderr[:100],log.read_text().splitlines()[44] if log.exists() else 'no log')
    (d/'stdout').write_bytes(p.stdout)
    (d/'stderr').write_bytes(p.stderr)
# One synthetic dry check of odd_values, no actual original/port invocation.
s=P('port/validation/sweep/odd_values.py').read_text().rsplit('\nmain()',1)[0]
g={'__file__':str(P('port/validation/sweep/odd_values.py').resolve())}
exec(s,g)
g.update(GEMMA='gemma',ANALYSES=[('dry','-bfile data/small -lm 4')],OPTIONS=['-maf'],VALUES=['0.01'])
def fake(args,**kw):
    err=b'' if args[0]=='env' else b'additional warning\n'
    return SimpleNamespace(returncode=0,stdout=b'done\n',stderr=err)
with patch.object(subprocess,'run',fake),patch.object(sys,'argv',['probe',str(root/'sweep')]):
    try:g['main']()
    except SystemExit as e:print('sweep status on stderr-only mismatch',e.code)
