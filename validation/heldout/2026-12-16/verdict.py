"""Run only after posting the manifest digest. No restart or overwrite of existing runs."""
from helpers import *
import concurrent.futures, subprocess, resource, csv, io, collections
from threading import Lock
def validate(m):
    assert sha('gemma_fast')==m['release_binary']
    for name,h in {**m['inputs'],**m['scripts']}.items():
        assert (sha(name) if P(name).exists() else None)==h, name
    for name,c in m['calls'].items():assert hashes(expected(name))==c['expected'],name
def asstr(b):return b.decode('utf-8','replace')
def batchdiff(m,bat,actual,default):
    left={}
    errs={}
    table='output/'+bat['name']+'.jobs.tsv'
    for name in bat['slots']:
        left.update({p:b for p,b in expected(name).items() if p.startswith('output/')})
    left['exit']=(str(bat['expected_exit'])+'\n').encode()
    right={p:b for p,b in actual.items() if p not in ('stdout','stderr',table)}
    errs.update(differences(left,right,default))
    if actual['stdout']:errs['stdout']='batch unexpectedly wrote to stdout'
    if table not in actual:errs[table]='missing job table';return errs
    rows=list(csv.DictReader(io.StringIO(asstr(actual[table])),delimiter='\t'))
    if len(rows)!=len(bat['slots']):errs[table]='wrong job count'
    for i,(row,name) in enumerate(zip(rows,bat['slots']),2):
        job=m['calls'][name]
        rc=job['exit']
        check=dict(job_id=job['job'],n=str(job['trait']),status='error' if rc else 'ok',exit=str(rc),warnings='0')
        fs=expected(name)
        if not rc:
            log=fs['output/'+job['job']+'.log.txt']
            for key,label in [('ni_test','analyzed individuals'),('ns_test','analyzed SNPs/var'),('n_cvt','covariates')]:
                check[key]=re.search('## number of '+label+r' = (\d+)',asstr(log))[1]
        else:
            out=asstr(fs['stdout']+fs['stderr'])
            if not row.get('message') or row['message'] not in [line for line in out.splitlines() if line.startswith(('ERROR:', 'GSL ERROR:'))]:errs[table+f' line {i} message']='missing or unexpected diagnostic'
        for k,x in check.items():
            if row.get(k)!=x:errs[table+f' line {i} '+k]=repr(x)+' -> '+repr(row.get(k))
    return errs
def run(which,name,c,bat):
    d=P(which)/name
    d.mkdir()
    (d/'data').symlink_to(P('data').resolve(),target_is_directory=True)
    env=dict(LC_ALL='C',TZ='UTC',OPENBLAS_CORETYPE='Haswell',OPENBLAS_NUM_THREADS='1',GEMMA_FAST_THREADS='1')
    if which=='exact':env['GEMMA_FAST_EXACT']='1'
    # Stagger several short cases across worker counts without repeating them.
    if not name.startswith('mix') and int(digest(name.encode())[:4],16)%4==0:env['GEMMA_FAST_THREADS']='2'
    with (d/'stdout').open('wb') as out,(d/'stderr').open('wb') as err:
        try:
            rc=subprocess.run([str(P('gemma_fast').resolve()),*c['args']],env=env,stdout=out,stderr=err,cwd=d,timeout=1500).returncode
            if rc<0:rc=128-rc
        except subprocess.TimeoutExpired:rc=124
    (d/'exit').write_text(str(rc)+'\n')
    return rc
def execute(req):
    name,c,bat=req
    for which in ['exact','default']:
        rc=run(which,name,c,bat)
        with lock:
            with P('progress.tsv').open('a') as f:print(which,name,rc,sep='\t',file=f,flush=True)
def analyse(m):
    result={}
    for name in m['case_order']:
        x=files(P('exact')/name)
        y=files(P('default')/name)
        result[name]=dict(exact=differences(expected(name),x),default_vs_exact=differences(x,y,True),default_vs_gemma=differences(expected(name),y,True))
    batch={}
    for b in m['batches']:
        name=b['name']
        x=files(P('exact')/name)
        y=files(P('default')/name)
        batch[name]=dict(exact=batchdiff(m,b,x,False),default_vs_exact=differences(x,y,True),default_vs_gemma=batchdiff(m,b,y,True))
    for category,group in [('calls',result),('batch',batch)]:
        print(category,len(group))
        for k in ['exact','default_vs_exact','default_vs_gemma']:
            errs={name:list(r[k].items())[0] for name,r in group.items() if r[k]}
            print(k,len(errs),collections.Counter(v[0] for v in errs.values()).most_common(10))
    with P('first.json').open('x') as out:json.dump(dict(calls=result,batch=batch),out,indent=1)
if __name__=='__main__':
    m=load('manifest.json')
    assert sys.argv[1]==sha('manifest.json')
    validate(m)
    lock=Lock()
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    P('exact').mkdir()
    P('default').mkdir()
    tasks=[(n,m['calls'][n],False) for n in m['case_order']]+[(b['name'],b,True) for b in m['batches']]
    def cost(req):
        if req[2]:return 0.0
        stats=[float(s) for p,v in expected(req[0]).items() if p.endswith('.log.txt') for s in re.findall(rb'total computation time = (\S+)',v)]
        return sum(stats)
    tasks.sort(key=cost,reverse=True)
    with concurrent.futures.ThreadPoolExecutor(2) as pool:list(pool.map(execute,tasks))
    validate(m)
    analyse(m)
