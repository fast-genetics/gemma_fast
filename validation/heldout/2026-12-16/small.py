"""Small post-verdict checks of damaged BIMBAM and identifiers. Only synthetic inputs."""
from pathlib import Path as P
import os,subprocess,shutil,gzip,json
root=P.cwd()
D=P('small')
D.mkdir()
shutil.copy('data/panel.p',D/'y')
g=P('data/panel.g').read_bytes()
def corrupt(x):
    z=bytearray(gzip.compress(x,mtime=0));z[-8]^=1;return z
for n in [24,489]:
    raw=b''.join(g.splitlines(keepends=True)[:n])
    (D/f'full{n}').write_bytes(gzip.compress(raw,mtime=0))
    (D/f'crc{n}').write_bytes(corrupt(raw))
(D/'two').write_bytes(corrupt(b''.join(g.splitlines(keepends=True)[:24]))+gzip.compress(b''.join(g.splitlines(keepends=True)[24:]),mtime=0))
(D/'latin').write_bytes(g.replace(b's1,',b'rs\xe9,',1).replace(b's2,',b'rs\xf1,',1))
(D/'only').write_bytes(b'rs\xe9\n')
(D/'badpos').write_text('s1,0,1\n')
(D/'tiny').write_bytes(b''.join(g.splitlines(keepends=True)[:2]))
runs={name:f'-g {name} -p y -lm 4' for name in ['full24','crc24','full489','crc489','two','latin']}
runs['subset']=runs['latin']+' -snps only'
runs['invalid']='-g tiny -p y -a badpos -lm 1'
sh=['set -eu']
for name,args in runs.items():
    sh.append(f'rc=0; gemma {args} -o {name}_gemma >{name}_gemma.out 2>{name}_gemma.err || rc=$?; echo $rc >{name}_gemma.exit')
sh.append('chmod a+rx output')
(D/'output').mkdir()
subprocess.run(['docker','--host=unix:///var/run/docker.sock','run','--rm','--network','none','--ulimit','core=0','-v',str(D.resolve())+':/work','-w','/work','-i','gemma-holdout:0.98.5','sh'],input=('\n'.join(sh)+'\n').encode(),check=True)
for name,args in runs.items():
    for mode in ['gemma','exact','default']:
        stem=name+'_'+mode
        if mode!='gemma':
            env=dict(GEMMA_FAST_THREADS='1',LC_ALL='C',TZ='UTC',GEMMA_FAST_EXACT=str(int(mode=='exact')))
            with (D/(stem+'.out')).open('wb') as out,(D/(stem+'.err')).open('wb') as err:
                rc=subprocess.run([str(root/'gemma_fast'),*args.split(),'-o',stem],cwd=D,env=env,stdout=out,stderr=err).returncode
                (D/(stem+'.exit')).write_text(str(rc)+'\n')
        assoc=D/'output'/(stem+'.assoc.txt')
        ids=[x.split(b'\t')[1] for x in assoc.read_bytes().splitlines()[1:]] if assoc.exists() else []
        print(stem,(D/(stem+'.exit')).read_text().strip(),len(ids),ids[:2], (D/(stem+'.err')).read_bytes()[:100],(D/(stem+'.out')).read_bytes().splitlines()[2:3] if name=='invalid' else '')
