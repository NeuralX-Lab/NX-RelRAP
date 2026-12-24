"""STEP4_REFIT task queue and score writer."""
import argparse, csv, json, os, signal, subprocess, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from threading import Event
from tasks import ALL_12_TASKS

OUT = Path("refit_results")
STOP = Event()
# Start the long jobs early. Prefer a different dataset on the second card.
ORDER = [ALL_12_TASKS[i] for i in (11,8,10,9,7,6,5,4,3,2,0,1)]

# rf_devices is shared by the training stages.
shared=Path(__file__).resolve().parent
if not (shared/'rf_devices.py').is_file():
    shared=shared.parents[1]/'STEP3_FUSION'/'code'
    sys.path.append(str(shared))
from rf_devices import devices,affinity

def execute(gpu, uuid, task, check):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=uuid)
    prefix = affinity(gpu)
    cpus = prefix[-1] if prefix else "inherited"
    slug = task.replace("/","__")
    log = OUT/"logs"/f"{slug}.gpu{gpu}.log"
    cmd = prefix + [sys.executable,"-X","faulthandler","-u","worker.py",task]
    if check:
        cmd.append("--check")
    with log.open("a",encoding="utf8") as stream:
        for attempt in range(1,4):
            if STOP.is_set():
                return 130
            header = f"GPU{gpu} {uuid} CPUs {cpus} START {task} attempt {attempt} log {log}"
            print(header,flush=True)
            print(header,file=stream,flush=True)
            mark = stream.tell()
            with subprocess.Popen(cmd,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True) as child:
                while child.poll() is None:
                    if STOP.wait(1):
                        if child.poll() is None:
                            os.killpg(child.pid,signal.SIGTERM)
                            try:
                                child.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                os.killpg(child.pid,signal.SIGKILL)
                        return 130
                rc=child.returncode
            if rc==0:
                return 0
            with log.open("rb") as f:
                f.seek(max(mark,log.stat().st_size-65536))
                tail=f.read()
            if rc not in (-11,139) and b"SIGSEGV" not in tail and b"Segmentation fault" not in tail:
                break
            print(f"GPU{gpu} {task} SIGSEGV attempt {attempt}/3",flush=True)
        return rc

def schedule(tasks,uuids,check):
    pending=list(tasks)
    active={}
    done={}
    failures=[]
    (OUT/"logs").mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(uuids)) as pool:
        while active or (pending and not STOP.is_set()):
            for gpu in range(len(uuids)):
                if not pending or STOP.is_set() or any(gpu==g for g,_ in active.values()):
                    continue
                busy={t.split('/')[0] for _,t in active.values()}
                task=next((t for t in pending if t.split('/')[0] not in busy),pending[0])
                pending.remove(task)
                active[pool.submit(execute,gpu,uuids[gpu],task,check)]=(gpu,task)
            if not active:break
            finished,_=wait(active,timeout=30,return_when=FIRST_COMPLETED)
            if not finished:
                for gpu,t in active.values():
                    log=OUT/"logs"/f"{t.replace('/','__')}.gpu{gpu}.log"
                    if log.exists():
                        with log.open("rb") as f:
                            f.seek(max(0,log.stat().st_size-1024))
                            lines=f.read().decode(errors="replace").splitlines()
                        print(f"GPU{gpu} {t} last output {int(time.time()-log.stat().st_mtime)}s ago",lines[-1][-160:] if lines else "",flush=True)
            for f in finished:
                gpu,t=active.pop(f)
                try:
                    rc=f.result()
                    if rc:raise RuntimeError(f"worker rc={rc}")
                    if not check:
                        d=OUT/"locked"/t.replace("/","__")
                        row=json.loads((d/"score.json").read_text())
                        if row["task"]!=t or not (d/"pred.npz").is_file():
                            raise ValueError("score/prediction mismatch")
                        done[t]=row
                        tmp=OUT/"scores.dual.tmp"
                        with tmp.open("w",newline="") as out:
                            w=csv.DictWriter(out,fieldnames=list(row))
                            w.writeheader()
                            w.writerows(done[x] for x in tasks if x in done)
                        tmp.replace(OUT/"scores.csv")
                        for mode in ('train','train_val'):
                            tmp=OUT/(mode+'.tmp')
                            with tmp.open('w',newline='') as out:
                                w=csv.writer(out)
                                w.writerow(['task','old_S2','S2','gain_pp'])
                                for task in tasks:
                                    if task in done:
                                        r=done[task]
                                        w.writerow([task,r['old_S2'],r[mode],r[mode+'_gain']])
                            tmp.replace(OUT/(mode+'.csv'))
                        print(f"GPU{gpu}",row,flush=True)
                    print(f"OK GPU{gpu} {t}",flush=True)
                except Exception as e:
                    failures.append(t)
                    print(f"FAILED GPU{gpu} {t} {e} see refit_results/logs/",flush=True)
            if finished and done:
                print(f"Completed {len(done)}/{len(tasks)} mean train {sum(x['train'] for x in done.values())/len(done):.6f} train+val {sum(x['train_val'] for x in done.values())/len(done):.6f}",flush=True)
    print("FAILED",failures,"PENDING",pending,flush=True)
    return int(bool(failures or pending or STOP.is_set()))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--tasks",nargs="+",choices=ALL_12_TASKS,default=None)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cache=Path(os.environ["RF_CACHE"])
    tasks=list(dict.fromkeys(args.tasks or [t for t in ORDER if (cache/'locked'/t.replace('/','__')/'score.json').is_file()]))
    if not tasks:raise SystemExit(f"No completed tasks under {cache}/locked")
    print("CACHE",cache,"TASKS",tasks,flush=True)
    uuids=devices()


    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_: STOP.set())
    return schedule(tasks,uuids,args.check)

if __name__=="__main__":
    sys.exit(main())
