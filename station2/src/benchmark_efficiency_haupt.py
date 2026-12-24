"""Station 2 – Hauptmessung nach Änderung 18A: Latenz und Durchsatz.
Separater Benchmark zu measure_efficiency.py. Keine Bilddateien, kein Training.
Jeder Messblock wird in einem frischen Python-Prozess ausgeführt.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from importlib.metadata import version

import numpy as np
import torch
import torch_directml
import measure_efficiency as base

ROOT=base.ROOT
PILOT=base.OUT
OUT=base.RESULTS/"effizienz_haupt"
PLAN=OUT/"haupt_plan.json"
STATIC=OUT/"modelle_statisch.json"
BLOCKS=OUT/"bloecke"
BATCHES=(1,8,16,32)
DEVICES=("cpu","dml")
VARIANTS=tuple(base.VARIANTS)
PAUSE=10
PEAK_TFLOPS=8.9

def now():
    return datetime.now(timezone.utc).isoformat()

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def save_new(p,obj):
    base.check(not p.exists(),"Blockdatei existiert bereits: "+p.name)
    tmp=p.with_suffix(".json.tmp")
    base.check(not tmp.exists(),"Unvollständige temporäre Datei vorhanden: "+tmp.name)
    with tmp.open("x",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")
    # Der Treiber startet Blöcke sequenziell. Keine Wiederverwendung einer Datei.
    base.check(not p.exists(),"Blockdatei inzwischen angelegt")
    tmp.rename(p)

def pilot_snapshot():
    """Prüfsummen der Pilotdateien; sie müssen unverändert bleiben."""
    base.check(PILOT.is_dir(), "Pilotordner fehlt")
    return {p.relative_to(PILOT).as_posix(): base.sha(p)
            for p in sorted(PILOT.rglob("*")) if p.is_file()}

def static_main():
    base.check(Path.cwd().resolve()==ROOT.resolve(),"Im Projekt-Hauptordner starten")
    base.check(not OUT.exists(),"Hauptordner existiert bereits – nicht überschreiben")
    pilot=pilot_snapshot()
    scheme=subprocess.check_output(["powercfg","/getactivescheme"],text=True).strip()
    base.check("381b4222-f694-41f0-9685-ff5bb260df2e" in scheme.lower(),
               "Für alle Hauptmessungen das vereinbarte Schema Ausbalanciert nutzen")
    base.OUT=OUT
    try:
        base.execute(True)
    finally:
        base.check(pilot==pilot_snapshot(),"Pilotdateien verändert")
        base.OUT=PILOT
    save_new(PLAN,dict(methodik="18A",erstellt_utc=now(),
        pilot_sha256=pilot,energieschema=scheme,
        kontroll_einzel_n=20,kontroll_toleranz=0.05,
        kopiermessung_n=100,asynchrone_diagnose_n=200,
        asynchrone_diagnose_nur_batch1=True,**fingerprint()))
    print("Hauptmessung vorbereitet; sämtliche Pilotdateien unverändert.")

def check_plan():
    base.check(PLAN.is_file(),"Hauptmessungsplan fehlt; zuerst --static ausführen")
    p=read(PLAN)
    base.check(p["pilot_sha256"]==pilot_snapshot(),"Pilotdateien verändert")
    base.check(all(p.get(k)==v for k,v in fingerprint().items()),
               "Skript oder statische Messung seit Beginn verändert")
    scheme=subprocess.check_output(["powercfg","/getactivescheme"],text=True).strip()
    base.check(scheme==p["energieschema"],"Energieschema seit Beginn geändert")
    return p

def static_info():
    base.check(Path.cwd().resolve()==ROOT.resolve(),"Im Projekt-Hauptordner starten")
    base.check(STATIC.is_file(),"Statische Messung fehlt")
    s=read(STATIC)
    base.check(s["eingaben_sha256_vor"]==s["eingaben_sha256_nach"],"Statische Eingaben verändert")
    base.check(s["t2_form"] in ("explizit","native"),"Unbekannte T2-Form")
    base.check(set(s["modelle"])=={a+"_"+b for a,b in VARIANTS},"Statische Varianten fehlen")
    check_plan()
    return s

def block_path(model,variant,device,batch,run):
    return BLOCKS/f"{device}_{model}_{variant}_b{batch}_d{run}.json"

def fingerprint():
    return dict(statische_messung_sha256=base.sha(STATIC),
                benchmark_sha256=base.sha(Path(__file__)),
                modell_loader_sha256=base.sha(Path(base.__file__)))

def summarize(ns,b):
    """Kennzahlen der Rohzeiten in ms (Median, Quartile, Mittel)."""
    v=np.asarray(ns,dtype=np.float64)/1e6
    base.check(v.ndim==1 and len(v)>1 and np.isfinite(v).all() and (v>0).all(),"Ungültige Rohzeiten")
    q5,q1,med,q3,q95=np.percentile(v,[5,25,50,75,95])
    return dict(n=len(v),median_ms=float(med),q1_ms=float(q1),q3_ms=float(q3),
                iqr_ms=float(q3-q1),p5_ms=float(q5),p95_ms=float(q95),
                mean_ms=float(v.mean()),sd_ms=float(v.std(ddof=1)),min_ms=float(v.min()),
                gesamtdauer_s=float(v.sum()/1000),
                bilder_pro_s=float(b*len(v)*1000/v.sum()),
                median_bilder_pro_s=float(b*1000/med))

def measure_one(model,x):
    """Eine Inferenz; .cpu() erzwingt auf DirectML die Synchronisation innerhalb der Zeitmessung."""
    t=time.perf_counter_ns()
    y=model(x).cpu()  # DML: blockierende Kopie der Ausgabe innerhalb der Zeitmessung
    return time.perf_counter_ns()-t,y

def worker(model,variant,device_name,batch,run):
    """Misst einen Block (Modell, Gerät, Batchgröße, Durchgang) in einem frischen Prozess."""
    s=static_info(); fp=fingerprint()
    name=model+"_"+variant
    base.check((model,variant) in VARIANTS,"Modellvariante nicht zugelassen")
    BLOCKS.mkdir(exist_ok=True)
    file=block_path(model,variant,device_name,batch,run)
    base.check(not file.exists(),"Messblock existiert bereits")
    torch.set_num_threads(8);torch.set_num_interop_threads(1)
    start=now()
    scheme=subprocess.check_output(["powercfg","/getactivescheme"],text=True).strip()
    out=dict(status="running",modell=model,variante=variant,geraet=device_name,batch=batch,durchgang=run,
             pid=os.getpid(),start_utc=start,**fp,threads=torch.get_num_threads(),
             interop_threads=torch.get_num_interop_threads(),energieschema=scheme,
             pakete={k:version(k) for k in ("torch","torch-directml","numpy","torchvision","timm")})
    digest=None
    before=base.inputs_snapshot()
    base.check(before==s["eingaben_sha256_vor"],"Eingabe-Prüfsummen gegenüber statischer Messung geändert")
    try:
        device=torch.device("cpu") if device_name=="cpu" else torch_directml.device()
        out["geraet_name"]=str(device) if device_name=="cpu" else torch_directml.device_name(0)
        with base.no_training(),torch.no_grad(),warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m=base.load_model(model,variant,s["t2_form"])
            digest=base.state_sha(m)
            base.check(digest==s["modelle"][name]["state_sha256"],"Gewichte nicht wie statische Messung")
            x=base.synthetic(batch)
            if device_name=="dml":
                cpu=m(x).cpu()
                m.to(device)
                base.check(base.state_sha(m)==digest,"DML Gewichte verändert")
                x=x.to(device)
                gpu=m(x).cpu()
                delta=base.max_delta(cpu,gpu)
                base.check(delta<=1e-3,"CPU/DML-Äquivalenz verletzt")
                out["cpu_dml_max_delta"]=delta
                del cpu,gpu
            else:
                x=x.to(device)
            warm=20 if device_name=="cpu" else 50
            for _ in range(warm):
                _,y=measure_one(m,x)
            base.check(tuple(y.shape)==(batch,10) and torch.isfinite(y).all(),"Ungültige Ausgabe")
            times=[]
            n=200 if batch==1 else 100 if batch<=8 else (20 if model in ("T1","T2") and device_name=="cpu" and batch==32 else 50)
            for _ in range(n):
                t,y=measure_one(m,x)
                times.append(t)
            # Unabhängige Durchsatzfolge, mindestens n Durchläufe und 5 s.
            through=[]
            through_ns=0
            while len(through)<n or through_ns<5_000_000_000:
                t,y=measure_one(m,x)
                through.append(t); through_ns+=t
            sync=None
            copy=None
            diagnostic=None
            if device_name=="dml":
                # Eigene direkt aufeinanderfolgende Kontrollfolgen.
                control=[]
                for _ in range(20):
                    t,y=measure_one(m,x)
                    control.append(t)
                begin=time.perf_counter_ns()
                for _ in range(20):
                    y=m(x).cpu()
                control_block_ns=time.perf_counter_ns()-begin
                ref=sum(control)
                rel=abs(control_block_ns-ref)/ref
                med=float(np.median(times))/1e6
                lower_ms=s["modelle"][name]["GFLOPs"]*batch/PEAK_TFLOPS
                sync=dict(kontroll_einzel_ns=control,kontroll_summe_ns=ref,
                          kontroll_block_ns=control_block_ns,
                          kontroll_relative_abweichung=rel,kontroll_toleranz=0.05,
                          einzelmedian_ms=med,theoretische_untergrenze_ms=lower_ms,
                          untergrenze_ok=med>=lower_ms,blockvergleich_ok=rel<=0.05,
                          hinweis="Jede Inferenz endet mit blockierender CPU-Kopie. FP32-Untergrenze nur Plausibilität.")
                # Bereits berechnete Logits: keine Inferenz in der Kopiermessung.
                raw=m(x); raw.cpu()
                copies=[]
                for _ in range(100):
                    begin=time.perf_counter_ns()
                    copied=raw.cpu()
                    copies.append(time.perf_counter_ns()-begin)
                base.check(torch.isfinite(copied).all(),"Ungültige Kopie")
                copy=dict(rohdaten_ns=copies,median_ms=float(np.median(copies))/1e6,
                          bytes=batch*10*4,abgezogen=False)
                del raw,copied
                # Nur Batch 1: alte Blockform als Diagnose, nicht als Akzeptanzkriterium.
                if batch==1:
                    try:
                        with warnings.catch_warnings(record=True) as diagnostic_warn:
                            warnings.simplefilter("always")
                            begin=time.perf_counter_ns()
                            for _ in range(200):
                                raw=m(x)
                            diag_y=raw.cpu()
                            elapsed=time.perf_counter_ns()-begin
                            base.check(torch.isfinite(diag_y).all(),"Diagnoseausgabe nicht endlich")
                            diag_mean=elapsed/200/1e6
                            diagnostic=dict(status="completed",n=200,blockmittel_ms=diag_mean,
                                verhaeltnis_zum_einzelmedian=diag_mean/med,
                                cpu_rueckfall_warnungen=len(base.rejected_warnings(diagnostic_warn)),
                                hinweis="Nur Diagnose tiefer Warteschlange; keine Gültigkeitsentscheidung.")
                            del raw,diag_y
                    except Exception as exc:
                        diagnostic=dict(status="failed",fehlerart=type(exc).__name__)
                        print("Optionale asynchrone Diagnose fehlgeschlagen:",type(exc).__name__,flush=True)
                        # Die regulären Messungen bleiben nur gültig, wenn der Geräte-
                        # und Gewichtsschutz nach der Diagnose weiterhin bestanden wird.
                        y=m(x).cpu()
            base.check(torch.isfinite(y).all(),"Nichtendliche Ausgabe nach Messung")
            base.check(base.state_sha(m)==digest,"Gewichte nach Messung verändert")
            m.cpu()
            base.check(base.state_sha(m)==digest,"Gewichte nach CPU-Rücktransfer verändert")
            falls=base.rejected_warnings(caught)
            out.update(warmup=warm,rohdaten_ns=times,durchsatz_rohdaten_ns=through,
                       statistik=summarize(times,batch),durchsatz_statistik=summarize(through,batch),
                       synchronisation=sync,kopieraufwand=copy,asynchrone_diagnose=diagnostic,state_sha256_vor=digest,state_sha256_nach=base.state_sha(m),
                       cpu_rueckfall_warnungen=len(falls),warnungsanzahl=len(caught))
            if falls:
                out.update(status="invalid",grund="CPU-Rückfall")
            elif sync is not None and not (sync["untergrenze_ok"] and sync["blockvergleich_ok"]):
                out.update(status="invalid",grund="Synchronisations-Plausibilitätsprüfung")
            else:
                out["status"]="completed"
    except RuntimeError as exc:
        # Nur explizite Speichermangelmeldungen als nicht messbar behandeln.
        msg=str(exc).lower()
        if any(x in msg for x in ("out of memory","not enough memory","e_outofmemory","0x8007000e")):
            out.update(status="not_measurable",grund="Speichermangel")
        else:
            out.update(status="invalid",grund=type(exc).__name__)
            print("Messblock fehlgeschlagen:",str(exc),file=sys.stderr)
    except Exception as exc:
        out.update(status="invalid",grund=type(exc).__name__)
        print("Messblock fehlgeschlagen:",str(exc),file=sys.stderr)
    after=base.inputs_snapshot()
    out.update(ende_utc=now(),eingaben_unveraendert=before==after,checkpoint_sha256=base.SHA[model])
    if before!=after or fp!=fingerprint() or read(PLAN)["pilot_sha256"]!=pilot_snapshot():
        out.update(status="invalid",grund="Eingaben geändert")
    save_new(file,out)
    if out["status"]=="completed":
        print(f"{file.stem}: Median {out['statistik']['median_ms']:.4f} ms | Durchsatz {out['durchsatz_statistik']['bilder_pro_s']:.2f} Bilder/s | OK",flush=True)
        return 0
    print(file.stem,out["status"],out.get("grund"),flush=True)
    return 0 if out["status"]=="not_measurable" else 2

def jobs():
    """Alle Blöcke; der zweite Durchgang läuft in umgekehrter Reihenfolge."""
    for run in (1,2):
        vs=VARIANTS if run==1 else tuple(reversed(VARIANTS))
        devices=DEVICES if run==1 else tuple(reversed(DEVICES))
        batches=BATCHES if run==1 else tuple(reversed(BATCHES))
        for model,variant in vs:
            for dev in devices:
                for batch in batches:
                    yield model,variant,dev,batch,run

def launch(job):
    model,var,dev,batch,run=job
    path=block_path(*job)
    if path.exists():
        r=read(path)
        base.check(all(r.get(k)==v for k,v in fingerprint().items()),"Vorhandener Block stammt aus anderer Version")
        base.check(r.get("eingaben_unveraendert") is True,"Vorhandener Block mit Integritätsfehler")
        base.check(r["status"] in ("completed","not_measurable"),"Vorhandener ungültiger Block – manuell prüfen: "+path.name)
        print("Bereits vorhanden:",path.stem,flush=True)
        return False
    cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--worker",
         "--model",model,"--variant",var,"--device",dev,"--batch",str(batch),"--run",str(run)]
    child=subprocess.run(cmd,cwd=ROOT)
    base.check(child.returncode==0,"Messblock abgebrochen – Protokoll prüfen; kein automatischer Neustart")
    return True

def progress():
    wanted=list(jobs())
    counts={"completed":0,"not_measurable":0,"invalid":0,"offen":0}
    fp=fingerprint()
    for j in wanted:
        p=block_path(*j)
        if p.exists():
            r=read(p)
            base.check(all(r.get(k)==v for k,v in fp.items()),"Blockversion abweichend: "+p.name)
            counts[r["status"]]+=1
        else: counts["offen"]+=1
    print(f"Messblöcke gesamt: {len(wanted)} | "+ " | ".join(f"{k}: {v}" for k,v in counts.items()))
    return counts

def run_all():
    """Führt alle Blöcke nacheinander aus; vorhandene gültige Blöcke werden übersprungen."""
    all_jobs=list(jobs())
    print(f"Geplant: {len(all_jobs)} Messblöcke. Vorhandene gültige Blöcke werden übersprungen.",flush=True)
    for i,job in enumerate(all_jobs,1):
        print(f"Block {i}/{len(all_jobs)}: {' / '.join(map(str,job))}",flush=True)
        did=launch(job)
        if did and i<len(all_jobs): time.sleep(PAUSE)
    check_plan()
    progress()
    print("Alle Laufzeitblöcke bearbeitet. Noch keine GPU-Speicher- oder D11-Auswertung.")

def main():
    parser=argparse.ArgumentParser(description="Station 2 – Latenz und Durchsatz")
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--static",action="store_true")
    modes.add_argument("--block",action="store_true")
    modes.add_argument("--all",action="store_true")
    modes.add_argument("--status",action="store_true")
    modes.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--model",choices=tuple(base.EXPECTED),default="S-E6")
    parser.add_argument("--variant",choices=("lin","conv","getrennt","merged","standard"),default="lin")
    parser.add_argument("--device",choices=DEVICES,default="dml")
    parser.add_argument("--batch",type=int,choices=BATCHES,default=1)
    parser.add_argument("--run",type=int,choices=(1,2),default=1)
    args=parser.parse_args()
    if args.static:
        static_main(); return
    static_info()
    if args.status:
        progress(); return
    if args.all:
        run_all(); return
    job=(args.model,args.variant,args.device,args.batch,args.run)
    base.check((args.model,args.variant) in VARIANTS,"Modell/Variante passt nicht")
    if args.worker:
        raise SystemExit(worker(*job))
    launch(job)

if __name__=="__main__":
    main()
