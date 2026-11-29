"""Serial queue and telemetry for the prespecified one-GPU verification."""
import argparse
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent


def telemetry(writer,fp,smi,pid):
    now=time.time()
    cmd=[str(smi),"--format=csv,noheader,nounits"]
    gpu=subprocess.run(cmd+["--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm"],capture_output=True,text=True)
    procs=subprocess.run(cmd+["--query-compute-apps=pid,process_name"],capture_output=True,text=True)
    gpuvals=[v.strip() for v in gpu.stdout.strip().split(",")] if gpu.returncode==0 else [""]*5
    other=[(p[0].strip(),Path(p[1].strip()).name) for line in procs.stdout.splitlines() if len(p:=line.split(",",1))==2 and p[0].strip().isdigit() and "python" in p[1].lower()]
    writer.writerow([now,pid,*gpuvals,"|".join(p[0] for p in other),gpu.returncode,procs.returncode])
    fp.flush()


def main(args):
    dest=args.output
    while not (dest/"core.exit").exists():
        time.sleep(5)
    if int((dest/"core.exit").read_text().strip())!=0:
        raise SystemExit("Core stage failed")
    for name in args.stages:
        marker=dest/(name+".exit")
        if marker.exists() and marker.read_text().strip()=="0":
            continue
        script=HERE/("mechanism.py" if name=="mechanism" else "study.py")
        cmd=[sys.executable,"-u",str(script),"--div",str(args.div),"--output",str(dest)]
        if args.clic is not None:
            cmd+=["--clic",str(args.clic)]
        if name!="mechanism":
            cmd+=["--stage",name,"--precision","fp32" if name=="precision" else "bf16"]
        with (dest/(name+".log")).open("a",encoding="utf8") as log:
            process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            print(datetime.now(timezone.utc),name,process.pid,flush=True)
            if name=="timing":
                with (dest/"timing_telemetry.csv").open("a",encoding="utf8",newline="") as f:
                    wr=csv.writer(f)
                    if f.tell()==0:
                        wr.writerow(["unix_s","launcher_pid","gpu_pct","device_MiB","power_W","temperature_C","clock_MHz","compute_python_pids","gpu_query_exit","process_query_exit"])
                    while process.poll() is None:
                        telemetry(wr,f,args.smi,process.pid)
                        time.sleep(4)
            status=process.wait()
        marker.write_text(str(status)+"\n",encoding="ascii")
        if status!=0:
            raise SystemExit(f"{name} failed, see {name}.log")
    print("All requested stages completed",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--div",type=Path,required=True)
    ap.add_argument("--clic",type=Path)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--smi",type=Path,default=Path("C:/Windows/System32/nvidia-smi.exe"))
    ap.add_argument("--stages",nargs="+",default=["swap","size","precision","swapfull","loss","mechanism","timing"])
    main(ap.parse_args())
