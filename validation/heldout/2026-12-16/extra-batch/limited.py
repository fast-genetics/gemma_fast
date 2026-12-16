from pathlib import Path as P
import resource,signal,subprocess
def cap():
    signal.signal(signal.SIGXFSZ,signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE,(1024,1024))
args=['../gemma_fast','batch','-bfile','../data/panel','-k','../data/pl1.k','-lmm','4','-snps','../data/one.list','--traits','1-2','-outdir','limited']
r=subprocess.run(args,preexec_fn=cap,capture_output=True)
print(r.returncode,r.stdout,r.stderr)
print(P('limited/result.jobs.tsv').read_text())
print([(x.name,x.stat().st_size) for x in P('limited').glob('*')])
