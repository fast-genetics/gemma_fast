"""Complete interrupted original calls before freezing. Keep the earlier incomplete captures."""
from pathlib import Path as P
import json,shlex,subprocess,time
root=P('expected')
cases=json.loads(P('plan.json').read_text())
while True:
    todo=[]
    for file in sorted(root.glob('done?b')):
        todo.extend(line.split()[1] for line in file.read_text().splitlines() if line.endswith(' 124'))
    for name in todo:
        if P('completed-'+name).exists():continue
        print('complete',name,flush=True)
        args=shlex.join(cases[name]['args'])
        dest=P('complete');dest.mkdir(exist_ok=True)
        command=f"""
set -eu
mkdir {name}
cd {name}
ln -s /input data
rc=0
timeout 1500 gemma {args} >stdout 2>stderr || rc=$?
echo $rc >exit
chmod a+rx . output other 2>/dev/null || true
"""
        subprocess.run(['docker','--host=unix:///var/run/docker.sock','run','--network','none','--rm','--ulimit','core=0','-v',f'{P("data").resolve()}:/input:ro','-v',f'{dest.resolve()}:/work','-w','/work','-i','gemma-holdout:0.98.5','sh'],input=command.encode(),check=True)
        rc=int((dest/name/'exit').read_text())
        print('exit',name,rc,flush=True)
        if rc==124:raise SystemExit('still incomplete')
        P('completed-'+name).touch()
    if P('calls.json').exists() and all(P('completed-'+name).exists() for name in todo):break
    time.sleep(10)
