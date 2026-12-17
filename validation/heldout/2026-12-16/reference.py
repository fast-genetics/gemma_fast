import json, os, random, gzip, time, shutil, subprocess, shlex, concurrent.futures
from pathlib import Path as P
seed=648171
R=random.Random(seed)
ref=P('expected'); ref.mkdir(exist_ok=True)
cases={}
def add(name,a,**kw):
    assert name not in cases
    cases[name]=dict(args=a.split(),**kw)
def save():
    P('plan.json').write_text(json.dumps(cases,indent=1)+'\n')
def run(names, lane, seconds=0):
    script=['set -eu','start=$(date +%s)']
    for name in names:
        a=shlex.join(cases[name]['args'])
        script.append(f"""mkdir {name}
cd {name}
ln -s /input data
rc=0
timeout 180 gemma {a} >stdout 2>stderr || rc=$?
echo $rc >exit
chmod a+rx . output other 2>/dev/null || true
cd ..
echo "$(date +%s) {name} $rc" >>done{lane}
""")
        if seconds:script.append(f'if [ $(($(date +%s) - start)) -ge {seconds} ]; then break_here=1; exit 0; fi')
    subprocess.run(['docker','--host=unix:///var/run/docker.sock','run','--network','none','--rm','--ulimit','core=0','-v',f'{P("data").resolve()}:/input:ro','-v',f'{ref.resolve()}:/work','-w','/work','-i','gemma-holdout:0.98.5','sh'],input='\n'.join(script).encode(),check=True)
def copy(name,suffix,dest):
    shutil.copyfile(ref/name/'output'/('result.'+suffix+'.txt'), 'data/'+dest)
    p=P('data/'+dest)
    P(str(p)+'.gz').write_bytes(gzip.compress(p.read_bytes(),mtime=0))
p='-bfile data/panel'
b='-g data/panel.g -p data/panel.p -a data/panel.a'
z='-g data/dosage.g.gz -p data/panel.p -a data/panel.a'
m='-g data/maize.g -p data/maize.p -a data/maize.a'
v='-bfile data/rare'
bases=dict(pl=p,bi=b,ds=z,mz=m,ra=v)
for k,t in bases.items():
    for i in (1,2): add(k+'k'+str(i), t+' -gk '+str(i))
save()
run(list(cases),'k')
for k in bases:
    for i,s in [(1,'cXX'),(2,'sXX')]:
        copy(k+'k'+str(i),s,k+str(i)+'.k')
rows=P('data/pl1.k').read_text().splitlines()
trip=[f'id{i+1} id{j+1} {val}' for i,row in enumerate(rows) for j,val in enumerate(row.split()) if j>=i]
R.shuffle(trip)
P('data/trip.k').write_text('\n'.join(trip)+'\n')
for k,t in bases.items():
    add(k+'eig',t+' -k data/'+k+'1.k -eigen')
save()
run([k+'eig' for k in bases],'e')
for k in bases:
    for s in ['D','U']:
        copy(k+'eig','eigen'+s,k+'.'+s)
base_count=len(cases)
for i in range(15):add('help'+str(i),'-h'+(' '+str(i) if i else ''))
add('license','-license')
for k,t in bases.items():
    K=f' -k data/{k}1.k'
    eig=f' -d data/{k}.D -u data/{k}.U'
    src='rare' if k=='ra' else 'maize' if k=='mz' else 'panel'
    for i in range(1,5):
        add(k+'lm'+str(i),t+f' -lm {i} -n {i}')
        add(k+'uni'+str(i),t+K+f' -lmm {i}'+('' if i==1 else f' -n {i} -c data/{src}.c'))
        add(k+'ev'+str(i),t+eig+f' -lmm {i}')
        add(k+'mv'+str(i),t+K+f' -lmm {i} -n 2 1 -snps data/{src}.list'+(' -crt' if i%2==0 else ''))
    add(k+'gz',t+f' -k data/{k}2.k.gz -lmm 3 -n 4')
    add(k+'ge',t+eig+'.gz -lmm 2 -silent')
for i,opt in enumerate(['-maf 0.19','-miss 0.01','-hwe 0.05','-r2 0.65','-notsnp','-snps data/panel.list','-loco 3','-c data/panel.c','-n 5','-pace 31','-outdir other -o mult','-silence','-lmin 0.002','-lmax 33','-region 6','-km 1']):
    add('single'+str(i),b+' -lmm 4 -k data/bi1.k '+opt)
for k,t in [('pl',p),('bi',b),('mz',m)]:
    ch='7' if k=='mz' else '2'
    for i,opt in enumerate(['-gk 1','-gk 2','-lm 2',f'-lmm 4 -k data/{k}1.k']):
        add(k+'loco'+str(i),t+' -loco '+ch+' '+opt)
for name,a in {
'blank':p+' -lm 4 -snps data/none.list','no_bi':b+' -k data/bi1.k -lmm 4 -snps data/none.list',
'no_pl':p+' -k data/pl1.k -lmm 1 -snps data/none.list','notfound':p+' -lm 2 -snps data/missing',
'extreme':'-g data/panel.g -p data/signal.p -lm 4','extreme2':'-g data/panel.g -p data/signal.p -lmm 4 -k data/bi1.k',
'dupids':b.replace('panel.g','repeat.g')+' -lm 4','rev':b.replace('panel.g','rev.g')+' -lm 1',
'persons':b.replace('panel.g','swapped.g').replace('panel.p','swapped.p')+' -lm 1',
'line':b.replace('panel.g','line.g')+' -lm 4','win':b.replace('panel.g','win.g')+' -lm 4',
'partial':b.replace('panel.g','part.g')+' -lm 4','shortbed':'-bfile data/short -lm 4',
'cutk':p+' -eigen -k data/bad.k','allmissing':b.replace('panel.p','lost.p')+' -lm 2',
'const':b.replace('panel.p','notrait.p')+' -lm 4','badcol':p+' -lm 4 -n 8',
'misscov':p+' -lm 4 -c data/covm.c','noc':p+' -lm 4 -c data/noc.c',
'dupcov':p+' -k data/pl1.k -lmm 4 -c data/dup.c','no_g': '-g data/absent -p data/panel.p -lm 1',
'gzipall':'-g data/panel.g.gz -p data/panel.p.gz -a data/panel.a.gz -c data/panel.c.gz -lm 4',
'field':'-g data/fraction.g -p data/panel.p -notsnp -lm 4',
'tri':p+' -km 2 -k data/trip.k -lmm 4','trieig':p+' -km 2 -k data/trip.k -eigen',
'noannot':'-g data/panel.g -p data/panel.p -lm 4',
'multi_eig':p+' -d data/pl.D -u data/pl.U -lmm 4 -n 1 2 5 -crt -snps data/panel.list',
'near_limit':'-g data/large.g -p data/panel.p -lmm 3 -k data/bi1.k -miss 1 -maf 0',
'zeroopt':p+' -k data/pl1.k -lmm 4 -region 0','missingk':p+' -lmm 4','nullopt':p+' -lm',
'badmaf':b+' -lm 4 -maf 0.7','standardized':z+' -lmm 4 -k data/ds2.k -miss 1 -notsnp',
'joint':p+' -k data/pl2.k -lmm 4 -c data/covm.c -n 3 1 4 -crt -snps data/panel.list',
}.items(): add(name,a)
batch=[]
def jobs(name,common,traits,custom=False):
    slots=[]
    for i,trait in enumerate(traits):
        job=['north','south','east','west','empty'][i] if custom else name+'_'+str(trait)
        oracle=name+'job'+str(i)
        add(oracle,common+f' -n {trait} -o {job}',job=job,trait=trait)
        slots.append(oracle)
    arg='--jobs data/jobs.tsv' if custom else '--traits '+','.join(map(str,traits))
    batch.append(dict(name=name,args=('batch '+common+' '+arg+' -o '+name).split(),slots=slots))
jobs('setpl',p+' -k data/pl1.k -lmm 4 -c data/panel.c',[1,2,3,4,5])
jobs('setmz',m+' -k data/mz1.k -lmm 2 -miss 0.25',[3,2,1])
jobs('setds',z+' -k data/ds1.k -lmm 3',[2,1,3,2,9],True)
jobs('setev',p+' -d data/pl.D -u data/pl.U -lmm 1 -snps data/panel.list',[1,5,2])
P('batches.json').write_text(json.dumps(batch,indent=1)+'\n')
def rand_opts(src,mixed):
    opt=[['-maf','0.01','0.04','0.16','0.23'],['-miss','0.01','0.1','0.4','1'],['-hwe','0.001','0.04','0.2'],['-r2','0.999','0.91','1'],['-notsnp',''],['-c','data/'+src+'.c'],['-pace','123','500'],['-silence','']]
    if mixed: opt+=[['-lmin','0.001','0.02','1e-6'],['-lmax','3.5','30','1e6'],['-region','4','8','15','23']]
    return ' '.join(a+' '+R.choice(b) for a,*b in R.sample(opt,R.randint(1,5)))
def random_call(i,long):
    k=R.choice(list(bases))
    src='rare' if k=='ra' else 'maize' if k=='mz' else 'panel'
    t=bases[k]
    phen=list(range(1,5 if k=='mz' else 6))
    mode=R.choice(['uni','uni','lm','gk','eigen','mv'] if not long else ['uni','mv','mv','mv','mv','mv'])
    n=R.choice([2,3,3,4] if long else [2,3]) if mode=='mv' else 1
    ph=' -n '+' '.join(map(str,R.sample(phen,n)))
    K=f' -k data/{k}{R.choice([1,2])}.k'
    if mode=='uni' and R.random()<.25:K=f' -d data/{k}.D -u data/{k}.U';ph=' -n 1'
    which=R.choice([1,2,3,4])
    opt=rand_opts(src,mode in ('uni','mv'))
    if mode=='mv':
        if not long:opt+=' -snps data/'+src+'.list'
        if R.getrandbits(1):opt+=' -crt'
    if mode in ('uni','mv'):args=K+' -lmm '+str(which)
    elif mode=='lm':args=' -lm '+str(which)
    elif mode=='gk':args=' -gk '+str(R.choice([1,2]))
    else:args=K+' -eigen'
    add(('mix' if long else 'draw')+str(i),t+args+ph+' '+opt)
for i in range(140):random_call(i,False)
required=list(cases)[base_count:]
for i in range(2500):random_call(i,True)
save()
def worker(lane):
    run(required[lane::2],str(lane)+'a')
    run(['mix'+str(i) for i in range(lane,2500,2)],str(lane)+'b',1660)
with concurrent.futures.ThreadPoolExecutor(2) as pool:
    list(pool.map(worker,[0,1]))
used={k:c for k,c in cases.items() if (ref/k/'exit').exists()}
assert all(k in used for k in list(cases)[:base_count]+required)
P('calls.json').write_text(json.dumps(used,indent=1)+'\n')
print('GEMMA calls',len(used))
