from pathlib import Path as P
import subprocess,hashlib,csv,os
args='-bfile ../data/panel -k ../data/pl1.k -lmm 4 -snps ../data/panel.list'.split()
def run(*args,env={}):
    p=subprocess.run(['../gemma_fast',*args],env={**os.environ,**env},capture_output=True)
    print(p.returncode,p.stdout[-45:],p.stderr[-150:]);return p
def info(path):
    d=path.read_bytes()
    print('sha',hashlib.sha256(d).hexdigest()[:16],'rows',len(d.splitlines())-1,'row1',d.splitlines()[1].decode())
def test(mode):
    name='j'*242
    d=P(mode)
    job=P(mode+'.tsv')
    env={'GEMMA_FAST_EXACT':'1'} if mode=='exact' else {}
    job.write_text('job_id\tn\n'+name+'\t1\n'+'second\t2\n')
    cli=['batch',*args,'--jobs',str(job),'-outdir',mode]
    run(*cli,env={**env,'GEMMA_FAST_PLAIN':'1'})
    info(d/(name+'.assoc.txt'))
    info(d/'second.assoc.txt')
    job.write_text('job_id\tn\n'+name+'\t2\n'+'second\t2\n')
    run(*cli,env=env)
    print((d/'result.jobs.tsv').read_text())
    info(d/(name+'.assoc.txt'))
    print([l[:170] for l in (d/(name+'.log.txt')).read_text().splitlines() if 'Command Line Input' in l])
    info(d/'second.assoc.txt')
    run(*args,'-n','2','-o',name,'-outdir',mode+'_single',env=env)
    info(P(mode+'_single')/(name+'.assoc.txt'))
for mode in ['default','exact']:test(mode)
