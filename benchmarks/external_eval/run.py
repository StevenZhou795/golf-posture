"""Plan or execute serialized CLI attempts; preserve every planned failure."""
import argparse
import json
import platform
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .prepare import ROOT, WORKFLOWS, read_csv, sha, write_csv


def detect_actual_device(log_path, workflow_id):
    """Verify actual inference device from the workflow's stdout/stderr log."""
    path = Path(log_path)
    if not path.is_file():
        return 'unverified'
    text = path.read_text(encoding='utf-8', errors='replace')
    if 'Inference device: cuda (FP32)' in text or 'Stage 1: RTMW GPU FP32' in text:
        return 'cuda_fp32'
    if 'Inference device: cpu (FP32)' in text or 'Stage 1: RTMW CPU' in text:
        return 'cpu_fp32'
    if 'XNNPACK delegate for CPU' in text:
        return 'cpu_xnnpack'
    return 'unverified'


def command(method, video, output, device, threads, torch_device='cpu'):
    main = str(ROOT/'.venv/Scripts/python.exe')
    if method=='yolo':
        cmd = [main,'workflow.py','video',video,'--pose-cpu-threads',str(threads),'--output-dir',str(output)]
        if torch_device != 'cpu':
            cmd += ['--device', torch_device]
        return cmd
    if method=='golfpose':
        cmd = [main,'-m','golfpose_workflow','--video',video,'--pose-cpu-threads',str(threads),'--output-dir',str(output)]
        if torch_device != 'cpu':
            cmd += ['--device', torch_device]
        return cmd
    if method=='blazepose':
        return [str(ROOT/'.venv_blazepose/Scripts/python.exe'),'-m','blazepose_workflow','video',video,
                '--model','heavy','--out',str(output)]
    return [str(ROOT/'rtmw_workflow/.venv/Scripts/python.exe'),'-m','rtmw_workflow','video',video,
            '--device',device,'--cpu-threads',str(threads),'--output-dir',str(output)]


def snapshot(out):
    env=out/'environment'
    env.mkdir()
    for name,args in [('head',['rev-parse','HEAD']),('status',['status','--short']),
                      ('tracked.patch',['diff','--binary']),('staged.patch',['diff','--cached','--binary'])]:
        result=subprocess.run(['git',*args],cwd=ROOT,capture_output=True)
        (env/name).write_bytes(result.stdout)
    source=env/'source'
    hashes=[]
    for directory in ['golf_workflows','golfpose_workflow','rtmw_workflow','blazepose_workflow','benchmarks/external_eval','third_party']:
        for path in (ROOT/directory).rglob('*.py'):
            if '.venv' in path.parts or '__pycache__' in path.parts: continue
            dest=source/path.relative_to(ROOT)
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(path.read_bytes())
            hashes.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
    (source/'workflow.py').write_bytes((ROOT/'workflow.py').read_bytes())
    write_csv(env/'source_hashes.csv',hashes)
    weights=[]
    for directory in ['models','golfpose_checkpoints']:
        for path in (ROOT/directory).rglob('*'):
            if path.suffix in ('.pt','.pth','.bin','.onnx','.task'):
                weights.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
    for path in ROOT.glob('*.pt'):
        weights.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
    write_csv(env/'checkpoint_hashes.csv',weights,['path','sha256'])
    for name,path in [('main','.venv'),('blazepose','.venv_blazepose'),('rtmw','rtmw_workflow/.venv')]:
        python=ROOT/path/'Scripts/python.exe'
        result=subprocess.run([str(python),'-m','pip','freeze'],capture_output=True)
        (env/f'{name}_requirements.txt').write_bytes(result.stdout+result.stderr)
    (env/'host.json').write_text(json.dumps(dict(platform=platform.platform(),processor=platform.processor()),indent=2))


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--workflows',nargs='+',choices=WORKFLOWS,default=WORKFLOWS)
    parser.add_argument('--ids',nargs='+',help='Explicit predeclared swing IDs; no success-based selection')
    parser.add_argument('--split',help='Explicit predeclared split name from manifest (e.g. official_1)')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--resume',action='store_true',help='Resume planned tasks in an existing --out directory')
    parser.add_argument('--timeout',type=int,default=3600)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--rtmw-device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--torch-device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--config-id',default='cpu_default_v1')
    args=parser.parse_args()
    if args.resume and args.execute and (args.out/'runs.csv').is_file():
        tasks=read_csv(args.out/'runs.csv')
        (args.out/'logs').mkdir(exist_ok=True)
    else:
        manifest=read_csv(args.manifest)
        if args.split:
            manifest=[s for s in manifest if s.get('split')==args.split]
        if args.ids:
            if set(args.ids)-{s['swing_id'] for s in manifest}: raise ValueError('Unknown swing IDs')
            manifest=[s for s in manifest if s['swing_id'] in args.ids]
        if not manifest: raise ValueError('Empty manifest')
        for s in manifest:
            if not s['sha256'] or sha(s['path'])!=s['sha256']: raise ValueError('Missing or changed source video')
            if not Path(s['timestamp_path']).is_file(): raise ValueError('Canonical PTS map required')
        if len({s['sha256'] for s in manifest})!=len(manifest): raise ValueError('Duplicate byte-identical inputs; review swing/source groups')
        args.out.mkdir(parents=True,exist_ok=False)
        write_csv(args.out/'manifest.frozen.csv',manifest)
        tasks=[]
        for s in manifest:
            for method in args.workflows:
                uid=uuid.uuid4().hex
                folder=(args.out/'artifacts'/uid).resolve()
                cmd=command(method,s['path'],folder,args.rtmw_device,args.threads,args.torch_device)
                actual=folder/Path(s['path']).stem if method=='rtmw' else folder
                req_dev = args.rtmw_device if method=='rtmw' else (args.torch_device if method in ('yolo','golfpose') else 'workflow_default')
                tasks.append(dict(run_id=uid,workflow_id=method,config_id=args.config_id,swing_id=s['swing_id'],repeat=1,
                    command=json.dumps(cmd),code_snapshot=str((args.out/'environment').resolve()),checkpoint_hashes='environment/checkpoint_hashes.csv',
                    requested_devices=req_dev,actual_devices='unverified',
                    exit_code='',semantic_status='planned',error='',output_path=str(actual),started_utc='',e2e_seconds=''))
        write_csv(args.out/'runs.csv',tasks)
        (args.out/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
        if not args.execute:
            print(f'Planned {len(tasks)} tasks; no inference executed. Rerun with --execute and a NEW --out directory.')
            return
        snapshot(args.out)
        (args.out/'logs').mkdir()
    for task in tasks:
        if task.get('semantic_status') != 'planned':
            continue
        cmd=json.loads(task['command'])
        start=time.perf_counter()
        task['started_utc']=datetime.now(timezone.utc).isoformat()
        try:
            log_path = args.out/'logs'/f"{task['run_id']}.log"
            with log_path.open('wb') as log:
                result=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=args.timeout)
            task['exit_code']=result.returncode
            task['semantic_status']='completed' if result.returncode==0 else 'cli_failure'
            if not (Path(task['output_path'])/'identified_frames.json').exists() and result.returncode==0:
                task['semantic_status']='artifact_missing'
            task['actual_devices']=detect_actual_device(log_path, task['workflow_id'])
        except subprocess.TimeoutExpired:
            task.update(semantic_status='timeout',error=f'{args.timeout}s limit')
        except OSError as exc:
            task.update(semantic_status='initialization_failure',error=str(exc))
        task['e2e_seconds']=time.perf_counter()-start
        write_csv(args.out/'runs.csv',tasks)
        print(task['run_id'],task['workflow_id'],task['semantic_status'],flush=True)


if __name__=='__main__':
    main()
