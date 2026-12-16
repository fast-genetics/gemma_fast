from pathlib import Path as P
import os,subprocess,csv,hashlib
def run(where, args,extra={}):
    d=P(where)
    d.mkdir(exist_ok=True)
    r=subprocess.run(['../../gemma_fast',*args.split()],cwd=d,env={**os.environ,**extra},capture_output=True)
    print(where, r.returncode,'out',r.stdout[-90:],'err',r.stderr[-135:])
    return r
def table(d, prefix='result'):
    t=list(csv.DictReader((P(d)/'output'/(prefix+'.jobs.tsv')).read_text().splitlines(),delimiter='\t'))
    for r in t:
        print([r['job_id'][:10], r['n'],r['status'],r['exit'],r['message'],r['ni_test'],r['ns_test']])
        for suffix in ['assoc.txt','log.txt']:
            p=P(d)/'output'/(r['job_id']+'.'+suffix)
            print(' ',suffix, 'absent' if not p.exists() else hashlib.sha256(p.read_bytes()).hexdigest()[:15])
    return t
args='-bfile ../../data/panel -k ../../data/pl1.k -lmm 4 -snps ../../data/panel.list'
for mode,env in [('def',{}),('exact',{'GEMMA_FAST_EXACT':'1'})]:
    for tag,tid in [('stale','job'),('long','j'*242)]:
        where=mode+tag
        j=P(where+'.tsv')
        j.write_text('job_id\tn\n'+tid+'\t1\nnextjob\t2\n')
        run(where,'batch '+args+' --jobs ../'+j.name,env)
        table(where)
        if tag=='stale':
            j.write_text('job_id\tn\n'+tid+'\t9\nnextjob\t1\n')
            run(where,'batch '+args+' --jobs ../'+j.name,env)
            table(where)
        else:
            run(where+'single',args+' -n 1 -o '+tid,env)
            print('single table exists:',(P(where+'single')/'output'/(tid+'.assoc.txt')).is_file())
