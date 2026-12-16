from helpers import *
import collections
if __name__=='__main__':
    dry='--dry' in sys.argv
    if dry:
        cases={k:c for k,c in load('plan.json').items() if (P('expected')/k/'exit').is_file() and (not (P('expected')/k/'output').exists() or (P('expected')/k/'output').stat().st_mode & 1)}
        cases.update(load('supplement.json'))
        batches=load('batches.json')+load('extra_batches.json')
    else:
        cases,batches=collect()
    pin='ad3f3f43a2f8a1c00e71fae8f43676614170e06c99fc766a947acfe45605969b'
    assert sha('recipe/gemma-0.98.5')==pin
    release='f46372a0e0fee00a60aa959b573605c6481f483ae0fc4a7facbfe0fd652350d3'
    assert sha('gemma_fast')==release
    trial1,trial2=(files(P('trials')/p) for p in ('pilot1','pilot2'))
    assert hashes(trial1)==hashes(trial2)
    probes=expected('pluni1')
    f='output/result.assoc.txt'
    changed=probes.copy()
    pos=probes[f].find(b'\n')+1
    changed[f]=changed[f][:pos]+bytes([changed[f][pos]^1])+changed[f][pos+1:]
    assert list(differences(probes,changed))==[f]
    print('deliberate one-byte change:',differences(probes,changed))
    inputs=set()
    statuses=collections.Counter()
    for name,c in cases.items():
        c['inputs']=dependencies(c['args'])
        inputs.update(c['inputs'])
        fs=expected(name)
        c['expected']=hashes(fs)
        c['exit']=int(fs['exit'])
        statuses[c['exit']]+=1
        assert set(['stdout','stderr','exit'])<=fs.keys()
        if c['exit']==124:
            print('incomplete', name)
            if not dry:raise ValueError('incomplete original')
    for b in batches:
        b['inputs']=dependencies(b['args'])
        inputs.update(b['inputs'])
        b['expected_exit']=int(any(cases[name]['exit'] for name in b['slots']))
    for f in ['data/mdp_genotype_test.hmp.txt','data/mdp_traits.txt','data/sim.bed','data/sim.bim','data/sim.fam','data/sim.pheno.tsv','data/var.bed','data/var.bim','data/var.fam','data/var.pheno.tsv']:inputs.add(f)
    manifest=dict(version='v0.1.0',commit='6e865e50663dae63677fa8ef8f58ecafd6c69203',
        release_binary=release,reference='GEMMA 0.98.5, static AMD64, Haswell, 1 thread, LC_ALL=C, TZ=UTC, Debian bookworm-slim',
        reference_binary=pin,seed=648171,case_order=list(cases),calls=cases,batches=batches,
        inputs={s:sha(s) if P(s).exists() else None for s in sorted(inputs)},
        scripts={s:sha(s) for s in ['simulate.py','make_sim.py','make_maize.py','reference.py','edge.py','finish.py','pilot.sh','recipe/Dockerfile','helpers.py','freeze.py','verdict.py','protocol.txt']})
    print(len(cases),'GEMMA commands,',len(batches),'batch commands,',len(inputs),'inputs, exits',statuses)
    print('missing by design:',[s for s,h in manifest['inputs'].items() if h is None])
    if not dry:
        body=(json.dumps(manifest,sort_keys=True,indent=1)+'\n').encode()
        with P('manifest.json').open('xb') as out:out.write(body)
        print('SHA-256',digest(body))
