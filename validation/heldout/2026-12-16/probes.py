"""Post-verdict tests of validation scripts on copies. No benchmark or campaign run."""
from pathlib import Path as P
import os,shutil,sys,subprocess,runpy,csv,collections,re
D=P('probes');D.mkdir()
cmp='port/validation/public/04_compare.py'
r=subprocess.run([sys.executable,'-B',cmp,'--work',str(D/'missing')],capture_output=True)
print('empty validation exit',r.returncode,r.stdout.decode().splitlines()[1])
v=runpy.run_path(cmp)
for each in ['two','one']:
    for mode in ['exact','default']:
        dest=D/each/mode/'output'
        dest.mkdir(parents=True)
        for j,src in [(1,'adj/output/result'),(2,'setpl/output/setpl_2')]:
            if j==1 and each=='one':continue
            for s in ['.log.txt','.assoc.txt']:
                z=(P(mode)/(src+s)).read_bytes()
                if mode=='default' and j==2 and s=='.assoc.txt':
                    assert z.count(b'1.593957e-01')==1
                    z=z.replace(b'1.593957e-01',b'nan')
                (dest/('demo_'+str(j)+s)).write_bytes(z)
    a=v['default_vs_exact']('demo','batch',str(D/each/'exact'),str(D/each/'default'),{'status':0},{'status':0},v['Columns']())
    print('planted nan',each,'reported errors',a['discrete'],'excused',a['corrected'],'notes',a['notes'])
script=P('port/validation/public/03_campaign.py')
prog=runpy.run_path(str(script))
for which in ['exact','default']:
    opts=prog['PROGRAMS'][which]
    scope={'os':os,'program':which,'threads':opts[0],'extra':opts[1],'gemma_fast':'gemma_fast'}
    os.environ['GEMMA_FAST_TEST_DIGITS']='17'
    import textwrap
    exec(textwrap.dedent('\n'.join(script.read_text().splitlines()[85:93])),scope)
    print(which,'child digits setting',scope['env'].get('GEMMA_FAST_TEST_DIGITS'))
wd=P('port/docs/results/public')
tab=list(csv.DictReader((wd/'default_vs_exact.tsv').open(),delimiter='\t'))
subset=[r for r in tab if r['kind'] in ('lmm','batch','gk','eigen') and not r['case'].startswith('gg_')]
print(len(subset),'non-genome cases',sum(int(r['rows']) for r in subset),'rows')
print('comparison counts',len(tab),sum(int(r['discrete']) for r in tab))
old=P('port/validation/heldout/2026-12-15')
print('prior review: skipped',sum('not_run_with_original' in l for l in (old/'manifest.tsv').read_text().splitlines()))
print('mrk',[(r['case'],r['rows']) for r in tab if r['case']=='g6_lm1_mhc'])
print('prepared input hashes',len(P('port/validation/public/prepared.sha256').read_text().splitlines()))
for name in ['mix276','mix652','geno_missing_gz']:
    import json
    args=json.loads(P('manifest.json').read_text())['calls'][name]['args']
    dest=D/name;dest.mkdir()
    (dest/'data').symlink_to(P('data').resolve(),target_is_directory=True)
    opts={'GEMMA_FAST_THREADS':'1','GEMMA_FAST_OFF':'last_line' if name=='geno_missing_gz' else 'sqrt_negative','TZ':'UTC','LC_ALL':'C'}
    if name!='geno_missing_gz':
        (dest/'picked').write_text('s96\ns195\ns357\ns212\n')
        args+=['-snps','picked']
    for off in [True,False]:
        env=opts.copy()
        if not off:del env['GEMMA_FAST_OFF']
        pref='off' if off else 'on'
        res=subprocess.run([str(P('gemma_fast').resolve()),*args,'-o',pref],cwd=dest,capture_output=True,env=env)
        out=dest/'output'/(pref+'.assoc.txt')
        print(name,pref,res.returncode,res.stderr[-200:])
        if out.is_file() and name.startswith('mix'):
            table=csv.DictReader(out.open(),delimiter='\t')
            print([(r['rs'],r['p_wald']) for r in table])
