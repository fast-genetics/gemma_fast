"""Regenerate exactly the locked inputs and original outputs in a fresh directory."""
import sys,os,json,hashlib,shutil,subprocess,shlex,concurrent.futures
from pathlib import Path as P
from helpers import load,sha,hashes,expected
m=load('manifest.json')
assert sys.argv[1]==sha('manifest.json')
cases=m['calls']
for path,digest in m['scripts'].items():assert sha(path)==digest,path
for path,digest in [('gemma_fast',m['release_binary']),('recipe/gemma-0.98.5',m['reference_binary'])]:assert sha(path)==digest,path
assert not P('expected').exists()
assert not P('complete').exists()
os.environ['OPENBLAS_NUM_THREADS']='1'
for args in [
    'simulate.py --n 123 --m 489 --traits 5 --k 4 --seed 648171 --ld 0.82 --missing 0.024 --duplicates 0.025 --h2 0.45 --out data/sim',
    'simulate.py --n 311 --m 3413 --traits 5 --seed 105713 --spectrum sequencing --related 0.3 --missing 0.007 --h2 0.60 --causal 50 --out data/var',
    'make_sim.py','make_maize.py']:
    subprocess.run([sys.executable,*args.split()],check=True)
# The first stages are matrix and eigen calls plus their derived inputs.
# The supplemental inputs (including batch masks) are then prepared without reselecting any cases.
source=P('reference.py').read_text()
exec(source.split('base_count=len(cases)')[0])
exec(P('edge.py').read_text().split("run(list(cases),'x')")[0])
m=load('manifest.json')
for path,h in m['inputs'].items():assert (sha(path) if P(path).exists() else None)==h,path
for path in [P('data'), *P('data').iterdir()]:path.chmod(path.stat().st_mode & ~0o222)
m=load('manifest.json')
cases=m['calls']
todo=[k for k in m['case_order'] if not (P('expected')/k/'exit').exists()]
# Use the longer guard for all calls, since we know the selected list now.
exec(source[source.index('def run('):source.index('def copy(')].replace('timeout 180','timeout 1500'))
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    list(pool.map(lambda lane:run(todo[lane::2],lane),[0,1]))
bad=[]
for name,c in cases.items():
    if hashes(expected(name))!=c['expected']:bad.append(name)
if bad:raise ValueError('changed GEMMA answers: '+str(bad))
print('Verified GEMMA hashes for',len(cases),'commands.')
