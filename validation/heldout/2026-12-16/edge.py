from pathlib import Path as P
import random,shutil,math,gzip
# Reuse only the orchestration functions and input aliases, not the reference run.
exec(P('reference.py').read_text().split('for k,t in bases.items():')[0])
def read(f):return P('data/'+f).read_text().splitlines()
def write(f,data):P('data/'+f).write_text(''.join(s+'\n' for s in data))
rng=random.Random(679346)
for stem in ('mask','twoids','indel','double','odd','split','trailing'):
    for s in ['.fam','.bim','.bed']:shutil.copyfile('data/panel'+s,'data/'+stem+s)
fam=[l.split() for l in read('panel.fam')]
ids=[row[:] for row in fam]
ids[1][:2]=['newfamily',ids[0][1]]
write('twoids.fam',[' '.join(row) for row in ids])
for i,row in enumerate(fam):
    if i%10==1:row[5]=row[9]='-9'
    if i%10==2:row[6]='NA'
write('mask.fam',[' '.join(row) for row in fam])
write('trailing.fam',[row+'   ' for row in read('panel.fam')])
bim=[l.split() for l in read('panel.bim')]
bim[5][1]=bim[2][1]
write('double.bim',[' '.join(row) for row in bim])
for i,row in enumerate(bim):
    if i%5==0:row[4:6]=['AC','A']
    if i%5==1:row[4:6]=['G','GAA']
    if i%5==2:row[4:6]=['DEL','INS']
write('indel.bim',[' '.join(row) for row in bim])
write('odd.bim',[('X' if i%2 else 'chr12')+'\t'+row.split('\t',1)[1] for i,row in enumerate(read('panel.bim'))])
write('split.bim',[row.replace('\t','   ') for row in read('panel.bim')])
g=read('panel.g')
test=[i%3 for i in range(len(fam))]
g[12]=','.join(['s13','C','T',*map(str,test)])
write('power.g',g)
write('power.p',['%.17g'%(x+rng.gauss(0,1e-4)) for x in test])
write('mix.c',['1 '+('NA' if i%6==1 else str(i%2))+' '+('NA' if i%7==1 else str(i/100)) for i in range(len(test))])
write('skew.c',['1 %g %.14g'%(i,i+rng.gauss(0,0.000001)) for i in range(len(test))])
write('weights',['%.6f'%rng.uniform(0.2,3) for _ in test])
write('comma.p',[l.replace('\t',',') for l in read('panel.p')])
write('comma.c',[l.replace('\t',',') for l in read('panel.c')])
write('dos2.g',[l.replace(', ','\t') for l in read('dosage.g')])
write('none.a',[l.replace(',2',',X',1) if l.endswith(',2') else l for l in read('panel.a')[1:]])
write('dup.a',read('panel.a')+['s1,4500,Y','s1,5600,X'])
write('indel.g',[l.replace(',A,C,',',AT,C,') for l in g])
write('double.list',['s3','s5','s3','missing','s2'])
write('sparse.k',['id%d id%d %.5f'%(i+1,i+1,1+i/200) for i in reversed(range(123))]+['id1 id4 0.04','id67 id19 0.03','id1 id4 0.05'])
write('order.k',[row for row in read('trip.k') if not row.startswith('id2 ') and ' id2 ' not in row])
write('tab.g',[row.replace(',','\t') for row in g])
write('na.p',['\t'.join([('NA' if i%7==1 else x) for x in row.split()]) for i,row in enumerate(read('panel.p'))])
write('coded.p',[str(i%2) for i in range(len(test))])
write('weird.p',[['NaN','nan','-9','NA','-9.0','0','1.53','3.0'][i%8] for i in range(len(test))])
write('trunc.p',read('panel.p')[:-1])
write('oneextra.p',read('panel.p')+['0 0 0 0 0'])
write('long.g',[','.join(['chr12:132313141:ACG:AGT_'+str(i)]+line.split(',')[1:]) for i,line in enumerate(g)])
P('data/crlf.p').write_text('\r\n'.join(read('panel.p'))+'\r\n')
P('data/crlf.a').write_text('\r\n'.join(read('panel.a'))+'\r\n')
P('data/last.p').write_text('\n'.join(read('panel.p')))
P('data/missing.gz').write_bytes(P('data/panel.g.gz').read_bytes()[:-75])
for k,t in bases.items():
    add(k+'gzeig',t+f' -d data/{k}.D -u data/{k}.U.gz -lmm 2 -silence')
    add(k+'gzb',t+f' -d data/{k}.D.gz -u data/{k}.U.gz -lmm 1')
    add(k+'lmmdef',t+f' -k data/{k}1.k -lmm')
    add(k+'gkdef',t+' -gk')
for label in ['indel','double','odd','split','trailing','mask']:
    for j,opt in enumerate(['-lm 4','-k data/pl1.k -lmm 4']):
        add(label+str(j),'-bfile data/'+label+' '+opt)
for label,opts in {
    'dupiid':'-bfile data/twoids -km 2 -k data/trip.k -lmm 4',
    'dupiid2':'-bfile data/twoids -km 2 -k data/order.k -eigen',
    'sparse':p+' -km 2 -k data/sparse.k -lmm 4',
    'overph':p+' -p data/swapped.p -n 2 -lm 4',
    'overphk':p+' -p data/swapped.p -k data/pl1.k -n 2 -lmm 4',
    'override':p+' -p data/coded.p -lm 4',
    'pl_locog':p+' -a data/panel.a -loco 2 -gk 1',
    'pl_locol':p+' -a data/panel.a -loco 2 -k data/pl1.k -lmm 4',
    'bi_locol':b+' -loco 2 -k data/bi1.k -lmm 4 -snps data/panel.list',
    'bi_locoempty':b+' -loco X -k data/bi1.k -lmm 4',
    'ksub':b+' -ksnps data/panel.list -gk 2','ksubpl':p+' -ksnps data/panel.list -gk 1',
    'weighted':p+' -widv data/weights -lmm 4 -k data/pl1.k',
    'listdup':p+' -lm 4 -snps data/double.list',
    'lstdup2':'-bfile data/double -snps data/double.list -lm 4',
    'idmiss':b.replace('panel.a','none.a')+' -lm 4',
    'anno_dup':b.replace('panel.a','dup.a')+' -lm 4',
    'crlfanno':b.replace('panel.a','crlf.a')+' -loco 2 -gk 2',
    'extremelm':'-g data/power.g -p data/power.p -lm 4',
    'extremelmm':'-g data/power.g -p data/power.p -k data/pl1.k -lmm 4',
    'repeatphen':p+' -n 1 1 -k data/pl1.k -lmm 2 -snps data/panel.list',
    'aliasphen':p+' -n 1 2 -lm 2',
    'many':p+' -n 5 4 2 3 1 -k data/pl1.k -lmm 4 -crt -snps data/panel.list',
    'nodir':b+' -lm 2 -outdir absent/inner',
    'lmwide':b+' -lm 4 -c data/skew.c',
    'lmmwide':b+' -k data/bi1.k -lmm 4 -c data/skew.c',
    'adj':b+' -k data/bi1.k -lmm 4 -c data/mix.c -n 3',
    'adjp':p+' -k data/pl1.k -lmm 4 -c data/mix.c -n 3',
    'loco_alias':m+' -loco 9 -k data/mz1.k -lmm 4 -n 3 -c data/maize.c',
    'plainp':b.replace('panel.g','panel.g.gz')+' -lm 4',
    'firstrow':p+' -lm 1 -snps data/one.list',
    'nearcov':b+' -c data/panel.c -r2 1 -lm 4',
    'nearcov2':b+' -c data/panel.c -r2 1 -lmm 4 -k data/pl1.k',
    'plainc':b+' -lm 4 -c data/comma.c',
    'zeroout':p+' -snps data/none.list -gk 1',
    'gzdose':z+' -gk 2 -hwe 0.01 -notsnp -miss 0.15',
    'badmiss':p+' -lm 4 -miss 1.2',
    'negative':p+' -lmm 1 -k data/pl1.k -lmin -0.5',
    'bothk':p+' -k data/pl1.k -d data/pl.D -u data/pl.U -lmm 4',
    'same':p+' -k data/pl1.k -lmm 4 -lmin 2 -lmax 2',
    'reverse':p+' -k data/pl1.k -lmm 4 -lmin 10 -lmax 1'
}.items():add(label,opts)
for fn in ['comma.p','na.p','coded.p','weird.p','trunc.p','oneextra.p','crlf.p','last.p','panel.p.gz']:
    add('ph_'+fn.replace('.','_'),b.replace('panel.p',fn)+' -lm 4')
for fn in ['tab.g','dos2.g','indel.g','long.g','missing.gz']:
    add('geno_'+fn.replace('.','_'),'-g data/'+fn+' -p data/panel.p -lm 4')
extra_batch=[]
for name,options in [('masks','-bfile data/mask -lmm 4 -k data/pl1.k'),('order','-bfile data/panel -lmm 2 -k data/trip.k -km 2 -c data/mix.c'),('region',b+' -k data/bi1.k -lmm 1 -loco 2')]:
    slots=[]
    for i in [1,2,3,4,5]:
        job=name+'_'+str(i)
        slot=name+'item'+str(i)
        add(slot,options+f' -n {i} -o {job}',job=job,trait=i)
        slots.append(slot)
    extra_batch.append(dict(name=name,args=('batch '+options+' --traits 1-5 -o '+name).split(),slots=slots))
P('supplement.json').write_text(json.dumps(cases,indent=1)+'\n')
P('extra_batches.json').write_text(json.dumps(extra_batch,indent=1)+'\n')
run(list(cases),'x')
