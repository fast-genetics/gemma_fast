import os, shutil, gzip, random, math
from pathlib import Path
os.chdir('data')
rng=random.Random(648171)
def write(name,rows):
    Path(name).write_text(''.join(x+'\n' for x in rows))
for s,t in [('sim','panel'),('var','rare')]:
    y=[x.split()[2:] for x in Path(s+'.pheno.tsv').read_text().splitlines()[1:]]
    fam=[x.split()[:5] for x in Path(s+'.fam').read_text().splitlines()]
    for i,row in enumerate(y):
        if i%8==2: row[2]='NA'
        if i%13==5: row[3]='-9'
    write(t+'.fam', ('\t'.join(x+z) for x,z in zip(fam,y)))
    write(t+'.p', ('\t'.join(z) for z in y))
    write(t+'.c', ('1\t%d\t%.8g'%(i%2,rng.gauss(0,1)) for i in range(len(y))))
    shutil.copyfile(s+'.bed',t+'.bed')
    bim=[x.split() for x in Path(s+'.bim').read_text().splitlines()]
    for i,x in enumerate(bim): x[0]=str(i%4+2)
    write(t+'.bim', ('\t'.join(x) for x in bim))
    write(t+'.list', (x[1] for x in rng.sample(bim,30)))
    if s!='sim':continue
    n=len(y);stride=(n+3)//4
    bed=Path(t+'.bed').read_bytes()
    a=[];g=[];dos=[];b=[]
    for i,x in enumerate(bim):
        geno=[('2','NA','1','0')[(bed[3+i*stride+j//4]>>(2*(j%4)))&3] for j in range(n)]
        alleles=['A','C']
        if i%3==1:
            geno=[str(2-int(z)) if z!='NA' else z for z in geno]
            alleles.reverse()
        if i==10: geno=['0']*n
        if i==11: geno=['NA']*n
        if i==12: geno=[str(j%2) for j in range(n)]
        if i==13: geno=['2']+['0']*(n-1)
        pre=[x[1]]+alleles
        a.append(','.join([x[1],x[3],x[0]]))
        g.append(','.join(pre+geno))
        dos.append(', '.join(pre+[z if z=='NA' else '%.7f'%(0.96*float(z)+0.08*rng.random()) for z in geno]))
        if i==2:
            write('signal.p', ['%.17g'%((float(z) if z!='NA' else 0.0)+rng.gauss(0,0.0005)) for z in geno])
    rng.shuffle(a)
    write('panel.a',a)
    write('panel.g',g)
    write('dosage.g',dos)
    write('repeat.g',[g[4],g[5]]+g[:39])
    write('rev.g',reversed(g))
    write('swapped.g',[','.join(x.split(',')[:3]+x.split(',')[3:][::-1]) for x in g])
    write('swapped.p', ('\t'.join(z) for z in reversed(y)))
    write('part.g',g[:16]+[g[16][:-52]])
    Path('line.g').write_text('\n'.join(g[:35]))
    Path('win.g').write_text('\r\n'.join(g[:35]+[g[1][:-1]+'NA','']))
    for suff in ['bed','fam','bim']:
        Path('short.'+suff).write_bytes(Path(t+'.'+suff).read_bytes()[:(-38 if suff=='bed' else None)])
    write('lost.p', ['NA']*n)
    write('covm.c', ['1 '+('NA' if i in (1,19,43) else str(i%4)) for i in range(n)])
    write('dup.c', ['1 %d %d'%(i%3,i%3) for i in range(n)])
    write('noc.c', ['%d %.5g'%(i%3, rng.random()) for i in range(n)])
    write('jobs.tsv',['job_id\tn','north\t2','south\t1','east\t3','west\t2','empty\t9'])
    write('none.list',['other'])
    write('one.list',['s3'])
    write('bad.k',['1 0','0 1'])
    write('notrait.p',['1']*n)
    write('fraction.g',[','.join([f'x{i}','T','C']+['%.4f'%rng.gauss(0,2) for _ in range(n)]) for i in range(30)])
    write('large.g',[','.join(['z'+str(i)]+g[50+i%400].split(',')[1:]) for i in range(20000)])
    for path in ['panel.g','panel.p','panel.a','dosage.g','panel.c']:
        Path(path+'.gz').write_bytes(gzip.compress(Path(path).read_bytes(),mtime=0))
