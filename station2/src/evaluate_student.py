"""Station 2: Auswertung der DeiT-Tiny-Students (Implementierungsbeispiel).
Aufruf aus dem Projekt-Hauptordner. Kein Training in diesem Modul.
Oxford-Test nur nach expliziter Freigabe und nur einmal.
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["TIMM_FUSED_ATTN"] = "0"
import numpy as np
import torch
import torch.nn.functional as F
import torch_directml
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from student_deit import build_student
from dataset_kd import build_transform, sha256_file, CLASS_NAMES, VAL_CSV
from train_student import validate
from pet_dataset import PetDataset, CLASS_TO_IDX
from evaluate_station1_oxford_test import (
    state_sha, no_training, predict, confusion_of, metrics_of, mcnemar_exact
)

RESULTS = ROOT / "station2" / "results"
SELECTION = RESULTS / "auswertung_validierung" / "auswahl.json"
MANIFEST = RESULTS / "auswertung_validierung" / "checkpoint_manifest.json"
TEST_CSV = ROOT / "data" / "final_splits" / "test.csv"
PROTECTED = ROOT / "data" / "dataset_expansion" / "protected_hashes.json"
OUT = RESULTS / "oxford_test"
REFERENCE = ROOT / "results" / "praktikum1_station1_adaptation" / "oxford_test"

SELECTION_SHA = "00de5fb9ae81cbbddb414a936716fe565308d12e0e3cfc5ed19195fe9bd9f559"
MANIFEST_SHA = "e358e55679f71b75902cf2a428032a5e44bbd4e68981227d83d7b9cc8e17ba73"
VAL_SHA = "4f4a266f61fc7319d521c244957734dcb6c7726d5f6a1c2cc6817831e8ce6819"
TEST_SHA = "158e85fc7cf32cbecd75ebe89a913f91864e5494af9ef7150ab6f2107b174355"
REFS = {
    "Teacher": ("vorhersagen_r4.csv", "f748b64b1cd167945db6c87fc6693ad27b13381cd92ecb56f7c8e05a03f2c31e", 970, 0.9709958816096138),
    "ResNet18": ("vorhersagen_rn.csv", "6f3fab9dc1759fbeeff105c2ffe57ce6753b1660f203fc4d92d4c52c0495b20b", 929, 0.9286422173734895),
}
EXPERIMENTS = {"E1": (0.,4.), "E2": (.25,4.), "E3": (.5,4.),
               "E4": (.75,4.), "E5": (.5,2.), "E6": (.5,8.)}
SEEDS = (42,123,2026)
PAIRS = [(e,s) for e in EXPERIMENTS for s in SEEDS]
PROTOCOLS = {"run_config.json","history.json","training_log.csv","lr_schedule.csv","events.json"}
RELEASE = "OXFORD-TEST FREIGEGEBEN"

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def now():
    return datetime.now(timezone.utc).isoformat()

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def verify(path, expected):
    path = Path(path)
    require(path.is_file(), f"Datei fehlt: {path}")
    require(isinstance(expected,str) and len(expected)==64, f"Ungültige Soll-Prüfsumme: {path}")
    actual = sha256_file(path)
    require(actual == expected, f"SHA-256 stimmt nicht: {path}")
    return actual

def native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)

def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=native, allow_nan=False)+"\n", encoding="utf-8")
    tmp.replace(path)

def write_csv(path, rows):
    require(bool(rows), f"Leere CSV: {path}")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)

def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def close(a,b,tol=1e-8):
    if isinstance(a,dict) or isinstance(b,dict):
        return isinstance(a,dict) and isinstance(b,dict) and a.keys()==b.keys() and all(close(a[k],b[k],tol) for k in a)
    return bool(np.allclose(a,b,rtol=0,atol=tol))

def checkpoint_dir(e,s):
    return RESULTS / "main" / e / f"seed_{s}"

def manifest_entries():
    """Nur eingefrorene Metadaten und Checkpoints prüfen, keine Testbilder."""
    verify(SELECTION, SELECTION_SHA)
    verify(MANIFEST, MANIFEST_SHA)
    selection, manifest = read_json(SELECTION), read_json(MANIFEST)
    require(selection["oxford_test_verwendet"] is False, "Auswahl nicht testblind")
    require(selection["ausgewaehlt"]["experiment"] == manifest["ausgewaehlt"] == "E6", "E6-Auswahl geändert")
    require(selection["datengrundlage"]["val_csv_sha256"] == VAL_SHA, "Falsche Validierung")
    require(manifest["test_csv_sha256"] == TEST_SHA, "Falsche Test-CSV im Manifest")
    require(manifest["klassen"] == list(CLASS_NAMES), "Klassenreihenfolge falsch")
    require(manifest["vorverarbeitung"] == repr(build_transform()), "Vorverarbeitung abweichend")
    require(manifest["modell"]["parameter"] == 5526346, "Modellgröße abweichend")
    for path, digest in manifest["quellcode_sha256"].items():
        verify(ROOT / path, digest)
    entries = {}
    for entry in manifest["checkpoints"]:
        e,s = entry["experiment"], int(entry["seed"])
        require((e,s) in PAIRS and (e,s) not in entries, "Unzulässiger/doppelter Lauf")
        require((entry["kd_alpha"], entry["temperature"]) == EXPERIMENTS[e], "KD-Konfiguration abweichend")
        folder = checkpoint_dir(e,s)
        path = folder / "best.pt"
        require((ROOT / entry["checkpoint"]).resolve() == path.resolve(), "Checkpointpfad abweichend")
        verify(path, entry["checkpoint_sha256"])
        require(path.stat().st_size == entry["checkpoint_bytes"], "Checkpointgröße abweichend")
        require(set(entry["protokolle_sha256"]) == PROTOCOLS, "Unvollständige Protokolle")
        for name,digest in entry["protokolle_sha256"].items():
            verify(folder / name,digest)
        entries[e,s] = entry
    require(set(entries) == set(PAIRS), "Nicht genau 18 Läufe")
    selected = selection["ausgewaehlt"]["checkpoints"]
    require(len(selected)==3 and {int(x["seed"]) for x in selected}==set(SEEDS), "Auswahl unvollständig")
    for x in selected:
        entry = entries["E6",int(x["seed"])]
        for field in ("checkpoint","checkpoint_sha256","state_sha256","best_epoch","val_macro_f1","val_accuracy"):
            require(x[field]==entry[field], f"Auswahl widerspricht Manifest: {field}")
    print("Auswahl, Manifest, Quellcode und alle 18 Checkpoints: SHA-256 OK")
    return entries

def read_history(folder):
    h = read_json(folder / "history.json")
    if isinstance(h,dict):
        h = h["history"]
    require(len(h)==20 and [x["epoch"] for x in h]==list(range(1,21)), "History unvollständig")
    return h

def load_model(e,s,entry,device):
    folder = checkpoint_dir(e,s)
    path = folder / "best.pt"
    verify(path,entry["checkpoint_sha256"])
    ck = torch.load(path, map_location="cpu", weights_only=True)
    config = read_json(folder/"run_config.json")["config"]
    require(ck["config"]==config, "Checkpoint-Konfiguration abweichend")
    h = read_history(folder)
    best = max(h,key=lambda x:(x["val_macro_f1"],-x["epoch"]))
    require(ck["epoch"]==entry["best_epoch"]==best["epoch"],"Falsche beste Epoche")
    require(close(ck["val_macro_f1"], entry["val_macro_f1"]) and close(best["val_macro_f1"],entry["val_macro_f1"]), "F1 abweichend")
    model = build_student(pretrained=False, optimized=True)
    model.load_state_dict(ck["state_dict"],strict=True)
    require(sum(p.numel() for p in model.parameters())==5526346,"Parameterzahl abweichend")
    require(state_sha(model)==entry["state_sha256"],"Modellzustand stimmt nicht")
    model.requires_grad_(False).eval()
    model.to(device)
    require(state_sha(model)==entry["state_sha256"],"GPU-Modellzustand stimmt nicht")
    return model,best

def validation_check():
    """Prüft vor dem Test, dass alle 18 Checkpoints ihre Validierungsvorhersagen reproduzieren."""
    entries = manifest_entries()
    verify(ROOT / VAL_CSV, VAL_SHA)
    dataset = PetDataset(ROOT / VAL_CSV, transform=build_transform())
    require(len(dataset)==1233,"Validierungsgröße falsch")
    loader = DataLoader(dataset,batch_size=32,shuffle=False,num_workers=0)
    device = torch_directml.device()
    with no_training():
        for e,s in PAIRS:
            entry=entries[e,s]
            model,best=load_model(e,s,entry,device)
            v=validate(model,loader,device,"main")
            for key in ("val_loss","val_accuracy","val_macro_f1","val_f1_per_class"):
                require(close(v[key],best[key]),f"{e}/{s}: {key} abweichend")
            for key in ("predictions","confusion_matrix"):
                require(np.array_equal(v[key],best[key]),f"{e}/{s}: {key} abweichend")
            require(state_sha(model)==entry["state_sha256"],"Gewichte geändert")
            print(f"{e} / {s}: BESTANDEN")
            del model
    print("Alle 18 Validierungsprüfungen bestanden. Kein Oxford-Test.")

def calculate_metrics(y,p):
    """Accuracy, Macro-F1, Precision, Recall und Konfusionsmatrix."""
    y,p=np.asarray(y,dtype=np.int64),np.asarray(p,dtype=np.int64)
    require(y.ndim==1 and y.shape==p.shape and len(y)>0,"Ungültige Vorhersageform")
    require(((0<=y)&(y<10)&(0<=p)&(p<10)).all(),"Ungültige Klasse")
    cm=confusion_of(y,p,10)
    tp=np.diag(cm).astype(float)
    support=cm.sum(axis=1)
    predicted=cm.sum(axis=0)
    precision=np.divide(tp,predicted,out=np.zeros(10),where=predicted!=0)
    recall=np.divide(tp,support,out=np.zeros(10),where=support!=0)
    denom=support+predicted
    f1=np.divide(2*tp,denom,out=np.zeros(10),where=denom!=0)
    return dict(n=len(y),correct=int(tp.sum()),accuracy=float(tp.sum()/len(y)),
                macro_f1=float(f1.mean()),macro_precision=float(precision.mean()),
                macro_recall=float(recall.mean()),confusion_matrix=cm.tolist(),
                per_class=[dict(label=i,klasse=name,support=int(support[i]),
                    precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i]))
                    for i,name in enumerate(CLASS_NAMES)])

def holm(p_values):
    """Holm-Korrektur innerhalb einer Familie."""
    p=np.asarray(p_values,dtype=float)
    require(p.ndim==1 and len(p)>0 and np.isfinite(p).all() and ((0<=p)&(p<=1)).all(),"Ungültige p-Werte")
    order=np.argsort(p,kind="stable")
    adjusted=np.empty_like(p)
    adjusted[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return adjusted

def f1_fast(y,p):
    """Schnelle Macro-F1 für den Bootstrap."""
    cm=np.bincount(y*10+p,minlength=100).reshape(10,10)
    d=cm.sum(0)+cm.sum(1)
    return float(np.divide(2*np.diag(cm),d,out=np.zeros(10),where=d!=0).mean())

def paired_bootstrap(y,a,b,reps=2000,seed=42):
    """Gepaarter Bootstrap der Macro-F1-Differenz über Bildindizes (beschreibend, unkorrigiert)."""
    y,a,b=map(lambda x:np.asarray(x,dtype=np.int64),(y,a,b))
    require(y.shape==a.shape==b.shape and y.ndim==1 and len(y)>0,"Bootstrap-Form")
    rng=np.random.default_rng(seed)
    differences=np.empty(reps)
    for i in range(reps):
        ix=rng.integers(0,len(y),size=len(y))
        differences[i]=f1_fast(y[ix],a[ix])-f1_fast(y[ix],b[ix])
    lo,hi=np.percentile(differences,[2.5,97.5])
    return f1_fast(y,a)-f1_fast(y,b),float(lo),float(hi)

def test_families():
    """Die sechs vorab festgelegten Testfamilien A bis F, je Seed."""
    specs={"A":[("E6","E1")],"B":[("E6","Teacher")],
        "C":[(e,"E1") for e in ("E2","E3","E4","E5","E6")],
        "D":[("E2","E3"),("E2","E4"),("E3","E4")],
        "E":[("E5","E3"),("E5","E6"),("E3","E6")],
        "F":[("E6","ResNet18")]}
    return [(f,a,b,s) for f,pairs in specs.items() for a,b in pairs for s in SEEDS]

def statistics(y,predictions,reps=2000):
    """Exakter McNemar-Test und Bootstrap je Vergleich, Holm-Korrektur je Familie."""
    rows,boot=[],[]
    for family,a,b,s in test_families():
        pa=predictions[a,s]
        pb=predictions[b,None] if b in REFS else predictions[b,s]
        n_a,n_b,p=mcnemar_exact(pa==y,pb==y)
        row=dict(familie=family,modell_a=a,modell_b=b,seed=s,b=int(n_a),c=int(n_b),
                 p_roh=float(p),p_holm=None,richtung="A" if n_a>n_b else "B" if n_b>n_a else "gleich")
        rows.append(row)
        delta,lo,hi=paired_bootstrap(y,pa,pb,reps=reps)
        boot.append(dict(familie=family,modell_a=a,modell_b=b,seed=s,delta_macro_f1=delta,
                         ci95_unten=lo,ci95_oben=hi,ziehungen=reps,bootstrap_seed=42))
    for f in "ABCDEF":
        group=[r for r in rows if r["familie"]==f]
        for r,p in zip(group,holm([r["p_roh"] for r in group])):
            r["p_holm"]=float(p)
            r["signifikant"]=bool(p<.05)
    primary=all(r["p_holm"]<.05 and r["richtung"]=="A" for r in rows if r["familie"]=="A")
    return rows,boot,primary

def statistics_test():
    require(close(holm([.01,.04,.03]),[.03,.06,.06]),"Holm falsch")
    y=np.arange(10,dtype=np.int64).repeat(4)
    require(paired_bootstrap(y,y,y,reps=100)==(0.,0.,0.),"Bootstrap falsch")
    pred={(e,s):y.copy() for e,s in PAIRS}
    pred.update({(a,None):y.copy() for a in REFS})
    rows,boot,primary=statistics(y,pred,reps=10)
    require([sum(r["familie"]==f for r in rows) for f in "ABCDEF"]==[3,3,15,9,9,3],"Familien falsch")
    require(len(rows)==len(boot)==42 and not primary,"Statistik falsch")
    require(all(r["p_holm"]==1 for r in rows),"Identische Modelle")
    print("Holm, gepaarter Bootstrap und alle 42 Vergleiche: BESTANDEN")
    print("Keine Trainings-, Validierungs- oder Oxford-Testbilder verwendet.")

def self_test():
    torch.manual_seed(42)
    model=build_student(pretrained=False,optimized=True).eval().requires_grad_(False)
    digest=state_sha(model)
    x=torch.randn(4,3,224,224)
    y=torch.tensor([0,3,5,9])
    device=torch_directml.device()
    with no_training():
        cpu=model(x).cpu()
        model.to(device)
        gpu=model(x.to(device)).cpu()
        require(cpu.shape==gpu.shape==(4,10) and torch.isfinite(gpu).all(),"Logits ungültig")
        require(close(cpu.numpy(),gpu.numpy(),.001),"CPU/GPU-Abweichung")
        require(state_sha(model)==digest,"Gewichte geändert")
        v=validate(model,DataLoader(TensorDataset(x,y),batch_size=4),device,"main")
        require(len(v["predictions"])==4,"Validierungsfunktion fehlerhaft")
    m=calculate_metrics(np.arange(10),np.arange(10))
    require(m["accuracy"]==m["macro_f1"]==1.,"Metriken falsch")
    require(close(mcnemar_exact(np.array([1,1,1,0],bool),np.array([1,0,0,0],bool)),[2,0,.5]),"McNemar falsch")
    statistics_test()
    print("ALLE SELBSTTESTS BESTANDEN. Kein Training, keine Oxford-Testbilder.")

def load_test_data():
    """Lädt den Oxford-Test und prüft jedes Bild gegen die geschützten Prüfsummen."""
    verify(TEST_CSV,TEST_SHA)
    dataset=PetDataset(TEST_CSV,transform=build_transform())
    require(len(dataset)==999,"Testgröße falsch")
    hashes=read_json(PROTECTED)
    labels=[]
    mapping=[]
    ids=set()
    for i,row in enumerate(dataset.samples):
        require(row["source"]=="Oxford-IIIT Pet","Falsche Testquelle")
        path=ROOT / Path(row["path"])
        image_id=path.stem
        require(image_id not in ids,"Doppelte Test-ID")
        ids.add(image_id)
        digest=verify(path,hashes[str(path)])
        labels.append(CLASS_TO_IDX[row["breed"]])
        mapping.append(dict(index=i,image_id=image_id,sha256=digest))
    return dataset,np.array(labels,dtype=np.int64),mapping

def reference_predictions(name,y,mapping):
    """Ordnet die gespeicherten Station-1-Vorhersagen (Teacher, ResNet18) über image_id zu."""
    filename,digest,correct,macro=REFS[name]
    path=REFERENCE/filename
    verify(path,digest)
    rows=read_csv(path)
    by_id={r["image_id"]:r for r in rows}
    require(len(rows)==len(by_id)==len(mapping),"Referenzzuordnung nicht eindeutig")
    pred=[]
    for i,item in enumerate(mapping):
        r=by_id[item["image_id"]]
        require(r["sha256"]==item["sha256"],"Referenzbild-SHA falsch")
        require(CLASS_TO_IDX[r["klasse_wahr"]]==y[i],"Referenzlabel falsch")
        p=CLASS_TO_IDX[r["klasse_vorhergesagt"]]
        require(int(r["richtig"])==int(p==y[i]),"Referenzkorrektheit falsch")
        pred.append(p)
    p=np.asarray(pred,dtype=np.int64)
    m=calculate_metrics(y,p)
    require(m["correct"]==correct and close(m["macro_f1"],macro),"Referenzmetriken falsch")
    return p,m

def aggregate(values):
    a=np.asarray(values,dtype=float)
    return dict(werte=a.tolist(),mittelwert=float(a.mean()),sd_ddof1=float(a.std(ddof=1)),
                minimum=float(a.min()),maximum=float(a.max()))

def write_summary(metrics):
    rows,classes=[],[]
    for (name,seed),m in metrics.items():
        rows.append(dict(modell=name,seed=seed if seed is not None else "Referenz",
                accuracy=m["accuracy"],macro_f1=m["macro_f1"],macro_precision=m["macro_precision"],
                macro_recall=m["macro_recall"],correct=m["correct"],n=m["n"]))
        for c in m["per_class"]:
            classes.append(dict(modell=name,seed=seed if seed is not None else "Referenz",**c))
    write_csv(OUT/"ergebnisse_tabelle.csv",rows)
    write_csv(OUT/"klassenmetriken.csv",classes)
    lines=["# Oxford-Test","", "| Modell | Seed | Accuracy (%) | Macro-F1 |", "|---|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['modell']} | {row['seed']} | {row['accuracy']*100:.3f} | {row['macro_f1']:.6f} |")
    lines+=["","## Mittelwerte über drei Seeds","", "| Experiment | Accuracy (%) ± SD | Macro-F1 ± SD |","|---|---:|---:|"]
    for e in EXPERIMENTS:
        ms=[metrics[e,s] for s in SEEDS]
        a={key:aggregate([m[key] for m in ms]) for key in
           ("accuracy","macro_f1","macro_precision","macro_recall","test_loss","teacher_agreement")}
        a["summierte_konfusionsmatrix"]=np.sum([m["confusion_matrix"] for m in ms],axis=0).tolist()
        a["hinweis"]="Deskriptiv; dieselben 999 Testbilder in allen drei Seeds."
        write_json(OUT/f"metriken_{e}.json",a)
        ac,f=a["accuracy"],a["macro_f1"]
        lines.append(f"| {e} | {ac['mittelwert']*100:.3f} ± {ac['sd_ddof1']*100:.3f} | {f['mittelwert']:.6f} ± {f['sd_ddof1']:.6f} |")
    tmp=OUT/"ergebnisse_tabelle.md.tmp"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    tmp.replace(OUT/"ergebnisse_tabelle.md")
def collect_provenance(device):

    import platform
    import subprocess
    from importlib.metadata import version

    packages = [
        "torch",
        "torchvision",
        "timm",
        "numpy",
        "torch-directml",
        "safetensors",
        "pillow"
    ]

    package_versions = {
        name: version(name)
        for name in packages
    }

    git_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True
    ).strip()

    git_status = subprocess.check_output(
        ["git", "status", "--short"],
        cwd=ROOT,
        text=True
    ).strip()

    gpu_names = subprocess.check_output(
        [
            "powershell.exe",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_VideoController).Name"
        ],
        text=True
    ).strip().splitlines()

    return {
        "python_version": platform.python_version(),

        "operating_system": platform.platform(),

        "gpu_names": gpu_names,

        "device": str(device),

        "package_versions": package_versions,

        "git_commit": git_commit,

        "git_dirty": bool(git_status),

        "git_status": git_status,

        "evaluate_student_sha256": sha256_file(
            Path(__file__)
        ),

        "evaluate_station1_sha256": sha256_file(
            ROOT / "src" /
            "evaluate_station1_oxford_test.py"
        )
    }
def oxford_test(release):
    """Einmaliger Oxford-Test; ein vorhandener Ausgabeordner sperrt jede Wiederholung."""
    require(release==RELEASE,"Oxford-Test nicht freigegeben.")
    require(not OUT.exists(),"Oxford-Testordner existiert bereits. Kein erneuter Test.")
    entries=manifest_entries()
    verify(TEST_CSV,TEST_SHA)
    for filename,digest,_,_ in REFS.values():
        verify(REFERENCE/filename,digest)
    device=torch_directml.device()
    provenance = collect_provenance(device)
    # Ab hier beginnt der einmalige Test. Auch ein Abbruch sperrt Wiederholung.
    OUT.mkdir(parents=False,exist_ok=False)
    protocol=dict(status="running",start_utc=now(),geraet=str(device),
                  auswahl="E6",auswahl_sha256=SELECTION_SHA,manifest_sha256=MANIFEST_SHA,
                  test_csv_sha256=TEST_SHA,
                  referenzen_sha256={k:v[1] for k,v in REFS.items()},laeufe=[])
    protocol["provenance"] = provenance
    try:
        write_json(OUT/"lauf_protokoll.json",protocol)
        protocol["protected_hashes_sha256"]=sha256_file(PROTECTED)
        write_json(OUT/"lauf_protokoll.json",protocol)
        dataset,y,mapping=load_test_data()
        write_csv(OUT/"lokale_bildzuordnung.csv",mapping)
        predictions,metrics={},{}
        for name in REFS:
            p,m=reference_predictions(name,y,mapping)
            predictions[name,None]=p
            metrics[name,None]=m
        with no_training():
            for e,s in PAIRS:
                entry=entries[e,s]
                model,_=load_model(e,s,entry,device)
                before=state_sha(model)
                started=time.perf_counter()
                logits,labels=predict(lambda x:model(x.to(device)).cpu(),dataset)
                elapsed=time.perf_counter()-started
                after=state_sha(model)
                require(before==after==entry["state_sha256"],"Gewichte während Inferenz geändert")
                logits=np.asarray(logits,dtype=np.float32)
                require(logits.shape==(999,10) and np.isfinite(logits).all(),"Ungültige Test-Logits")
                require(np.array_equal(labels,y),"Testreihenfolge falsch")
                p=logits.argmax(axis=1)
                predictions[e,s]=p
                probs=torch.softmax(torch.from_numpy(logits),dim=1).numpy()
                m=calculate_metrics(y,p)
                m.update(experiment=e,seed=s,best_epoch=entry["best_epoch"],
                         test_loss=float(F.cross_entropy(torch.from_numpy(logits),torch.from_numpy(y))),
                         teacher_agreement=float(np.mean(p==predictions["Teacher",None])),
                         auswertungsdauer_s=elapsed)
                metrics[e,s]=m
                rows=[]
                for i in range(len(y)):
                    row=dict(index=i,label=int(y[i]),vorhersage=int(p[i]),richtig=int(y[i]==p[i]))
                    row.update({f"p_{name}":float(probs[i,j]) for j,name in enumerate(CLASS_NAMES)})
                    rows.append(row)
                write_csv(OUT/f"vorhersagen_{e}_seed{s}.csv",rows)
                write_json(OUT/f"metriken_{e}_seed{s}.json",m)
                verify(checkpoint_dir(e,s)/"best.pt",entry["checkpoint_sha256"])
                protocol["laeufe"].append(dict(experiment=e,seed=s,
                    checkpoint_sha256=entry["checkpoint_sha256"],state_sha256_vor=before,
                    state_sha256_nach=after,dauer_s=elapsed,status="completed"))
                write_json(OUT/"lauf_protokoll.json",protocol)
                print(f"{e} / {s}: Accuracy {m['accuracy']:.4f}, Macro-F1 {m['macro_f1']:.6f}")
                del model
        write_summary(metrics)
        rows,boot,primary=statistics(y,predictions)
        write_csv(OUT/"mcnemar_familien.csv",rows)
        write_csv(OUT/"bootstrap_differenzen.csv",boot)
        protocol.update(status="completed",ende_utc=now(),primaerer_nachweis=primary)
        write_json(OUT/"lauf_protokoll.json",protocol)
        print("Oxford-Test vollständig abgeschlossen:",OUT)
    except BaseException as exc:
        protocol.update(status="aborted",ende_utc=now(),fehler=repr(exc))
        write_json(OUT/"lauf_protokoll.json",protocol)
        raise

def main():
    parser=argparse.ArgumentParser(description="Station 2 – Evaluation")
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--self-test",action="store_true")
    modes.add_argument("--validate",action="store_true")
    modes.add_argument("--statistics-test",action="store_true")
    modes.add_argument("--test",action="store_true")
    parser.add_argument("--freigabe",default="")
    args=parser.parse_args()
    require(Path.cwd().resolve()==ROOT.resolve(),"Bitte aus dem Projekt-Hauptordner starten.")
    if args.self_test:
        self_test()
    elif args.validate:
        validation_check()
    elif args.statistics_test:
        statistics_test()
    else:
        oxford_test(args.freigabe)

if __name__=="__main__":
    main()
