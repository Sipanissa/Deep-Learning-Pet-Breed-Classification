"""Station 2 – B2 bis B6: eigenständiges Implementierungsbeispiel.
Nur bereits gespeicherte Tabellen/JSON. Keine Bilddateien, keine Modelle,
keine Inferenz, kein Training, keine neuen Hypothesentests.
Start im Projekt-Hauptordner. --self-test benutzt nur künstliche Daten.
"""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path, PureWindowsPath

import numpy as np
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "station2/results"
TEST = RESULTS / "oxford_test"
OUT = RESULTS / "oxford_test_auswertung"
SEL = RESULTS / "auswertung_validierung/auswahl.json"
MAN = RESULTS / "auswertung_validierung/checkpoint_manifest.json"
VAL = ROOT / "data/dataset_expansion/augmented_versions/20261106T110038Z_15000/val.csv"
TST = ROOT / "data/final_splits/test.csv"
PROTECTED = ROOT / "data/dataset_expansion/protected_hashes.json"
REF = ROOT / "results/praktikum1_station1_adaptation"
TVAL = REF / "oxford_test_vorbereitung/validierungspruefung/vorhersagen_r4.csv"
REF_TEST = REF / "oxford_test"
ES = tuple(f"E{i}" for i in range(1,7))
SEEDS = (42,123,2026)
PAIRS = [(e,s) for e in ES for s in SEEDS]
REFS = {"Teacher":"r4","ResNet18":"rn"}
KEYS = PAIRS + [(a,"Referenz") for a in REFS]
CLASSES = ["British Shorthair","Russian Blue","Persian","Ragdoll","Bengal",
           "Samoyed","Pomeranian","Keeshond","Great Pyrenees","Newfoundland"]
IDX = {n:i for i,n in enumerate(CLASSES)}
LABELS = ["BSH","RB","Persian","Ragdoll","Bengal","Samoyed","Pom.","Keeshond","Pyrenees","Newfoundland"]
METRICS = ("accuracy","macro_f1","correct","macro_precision","macro_recall")
COLORS = dict(zip(ES,["#777777","#0072B2","#009E73","#D55E00","#CC79A7","#E69F00"]))
COLORS.update(Teacher="#222222",ResNet18="#777777")
MARKERS = dict(zip(SEEDS,["o","s","^"]))
FIXED = {
    SEL:"00de5fb9ae81cbbddb414a936716fe565308d12e0e3cfc5ed19195fe9bd9f559",
    MAN:"e358e55679f71b75902cf2a428032a5e44bbd4e68981227d83d7b9cc8e17ba73",
    VAL:"4f4a266f61fc7319d521c244957734dcb6c7726d5f6a1c2cc6817831e8ce6819",
    TST:"158e85fc7cf32cbecd75ebe89a913f91864e5494af9ef7150ab6f2107b174355",
    TVAL:"34fe5964511c8fa71ea23b44483487e6292517e47d03a6029712ca46f21f9b45",
    REF_TEST/"vorhersagen_r4.csv":"f748b64b1cd167945db6c87fc6693ad27b13381cd92ecb56f7c8e05a03f2c31e",
    REF_TEST/"vorhersagen_rn.csv":"6f3fab9dc1759fbeeff105c2ffe57ce6753b1660f203fc4d92d4c52c0495b20b",
}
EXPECTED_CI = {
    "Teacher":([95.86205727701314,97.97131904248184],[.9604404106388392,.9809481084154823]),
    "ResNet18":([91.23986747442537,94.41674278959822],[.9114992457865722,.9435373940092905]),
}
GROUPS = {
    "KD_vs_E1":[(e,"E1") for e in ES[1:]],
    "alpha":[("E3","E2"),("E4","E2"),("E4","E3")],
    "temperatur":[("E3","E5"),("E6","E5"),("E6","E3")],
    "referenz":[("E6","Teacher"),("E6","ResNet18"),("E1","Teacher")],
}

def check(ok,msg):
    if not ok:
        raise RuntimeError(msg)

def close(a,b,tol=1e-10):
    return bool(np.allclose(a,b,rtol=0,atol=tol))

def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def now():
    return datetime.now(timezone.utc).isoformat()

def js(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def csvread(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def native(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x).__name__)

def jsonout(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=native,allow_nan=False)+"\n",encoding="utf-8")

def csvout(p,rows):
    check(len(rows)>0,"Keine Zeilen")
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows(rows)

def both(folder,name,rows):
    csvout(folder/(name+".csv"),rows)
    jsonout(folder/(name+".json"),rows)

def history(e,s):
    return RESULTS/"main"/e/f"seed_{s}"/"history.json"

def provenance():
    def git(*args):
        return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()
    status=git("status","--short")
    return dict(python=platform.python_version(),os=platform.platform(),
                pakete={k:version(k) for k in ("numpy","matplotlib","scipy")},
                git_commit=git("rev-parse","HEAD"),git_dirty=bool(status),
                analyse_sha256=sha(Path(__file__)))

def snapshot():
    """Prüfsummen aller Eingaben, um ihre Unveränderlichkeit vor und nach der Auswertung zu belegen."""
    paths=set(p for p in TEST.rglob("*") if p.is_file())
    check(len(paths)==49,"Oxford-Testordner: erwartet 49 Dateien")
    paths.update(FIXED)
    paths.add(PROTECTED)
    paths.update(history(e,s) for e,s in PAIRS)
    paths.update(REF_TEST/f"metriken_{r}.json" for r in REFS.values())
    paths.update([Path(__file__), ROOT/"src/evaluate_station1_oxford_test.py",
                  ROOT/"station2/src/evaluate_student.py"])
    return {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)}

def assert_fixed(hashes):
    for p,d in FIXED.items():
        check(hashes[p.relative_to(ROOT).as_posix()]==d,"Feste Eingabe-Prüfsumme falsch: "+p.name)
    # Der übermittelte Leitfaden nennt für diese beiden Dateien nur Anfang/Ende.
    for stem,prefix,suffix in [("r4","996f7cfd","61fe9"),("rn","a010ee67","22b9d")]:
        d=hashes[(REF_TEST/f"metriken_{stem}.json").relative_to(ROOT).as_posix()]
        check(d.startswith(prefix) and d.endswith(suffix),"Referenz-Kennzahlendatei abweichend: "+stem)

def integer(a):
    return np.asarray(a,dtype=np.int64)

def metrics(y,p):
    y,p=integer(y),integer(p)
    check(y.shape==p.shape and y.ndim==1 and len(y)>0,"Vorhersageform")
    check(((y>=0)&(y<10)&(p>=0)&(p<10)).all(),"Ungültiger Klassenindex")
    cm=np.bincount(y*10+p,minlength=100).reshape(10,10)
    tp=np.diag(cm).astype(np.float64); n=cm.sum(1); pred=cm.sum(0)
    rec=np.divide(tp,n,out=np.zeros(10),where=n!=0)
    prec=np.divide(tp,pred,out=np.zeros(10),where=pred!=0)
    f=np.divide(2*tp,n+pred,out=np.zeros(10),where=(n+pred)!=0)
    return dict(n=len(y),correct=int(tp.sum()),accuracy=float(tp.sum()/len(y)),
                macro_f1=float(f.mean()),macro_precision=float(prec.mean()),macro_recall=float(rec.mean()),
                confusion_matrix=cm, support=n,recall=rec, f1=f)

def wilson(k,n,z=1.959964):
    """95-%-Wilson-Intervall für den Anteil k/n."""
    p=k/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    half=z/den*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return float(mid-half),float(mid+half)

def bootstrap(y,p,reps=2000):
    """Perzentil-Bootstrap-Intervall der Macro-F1 (2.000 Ziehungen, Seed 42)."""
    rng=np.random.default_rng(42)
    a=np.empty(reps,dtype=np.float64)
    for i in range(reps):
        ix=rng.integers(0,len(y),size=len(y))
        a[i]=metrics(y[ix],p[ix])["macro_f1"]
    return np.percentile(a,[2.5,97.5]).tolist()

def summary(v):
    a=np.asarray(v,dtype=np.float64)
    return dict(mittelwert=float(a.mean()),sd_ddof1=float(a.std(ddof=1)),
                minimum=float(a.min()),maximum=float(a.max()))

def stem(s):
    return PureWindowsPath(s).stem

def get_ref_test(y,mapping,name):
    rows=csvread(REF_TEST/f"vorhersagen_{REFS[name]}.csv")
    by={r["image_id"]:r for r in rows}
    check(len(rows)==len(by)==999,"Referenzbild-IDs")
    p=[]
    for i,m in enumerate(mapping):
        r=by[m["image_id"]]
        check(r["sha256"]==m["sha256"] and IDX[r["klasse_wahr"]]==y[i],"Referenzbild-Zuordnung")
        v=IDX[r["klasse_vorhergesagt"]]
        check(int(r["richtig"])==int(v==y[i]),"Referenz-richtig")
        p.append(v)
    # Station 1 zog Bootstrap-Indizes über die ursprüngliche Reihenfolge.
    original=(integer([IDX[r["klasse_wahr"]] for r in rows]),
              integer([IDX[r["klasse_vorhergesagt"]] for r in rows]))
    return integer(p),original

def load_all(hashes):
    selection=js(SEL); man=js(MAN); prot=js(TEST/"lauf_protokoll.json")
    check(prot["status"]=="completed","Oxford-Test nicht abgeschlossen")
    check(hashes[PROTECTED.relative_to(ROOT).as_posix()]==prot["protected_hashes_sha256"],"Protected-Hashes abweichend")
    check(man["klassen"]==CLASSES and man["ausgewaehlt"]=="E6","Manifest/Klassen")
    entries={(x["experiment"],int(x["seed"])):x for x in man["checkpoints"]}
    check(len(man["checkpoints"])==18 and set(entries)==set(PAIRS),"Manifest-Läufe")
    valrows=csvread(VAL); testrows=csvread(TST)
    yv=integer([IDX[r["breed"]] for r in valrows])
    yt=integer([IDX[r["breed"]] for r in testrows])
    mask=np.array([r["source"]=="Oxford-IIIT Pet" for r in valrows])
    check(len(yv)==1233 and len(yt)==999 and mask.sum()==182,"Split-Größe")
    check(np.array_equal(np.bincount(yv[mask],minlength=10),[17,22,14,20,12,22,15,20,22,18]),"Oxford Val-Verteilung")
    check(np.array_equal(np.bincount(yt,minlength=10),[100,100,100,100,100,100,100,99,100,100]),"Oxford Test-Verteilung")
    check(all(r["source"]=="Oxford-IIIT Pet" for r in testrows),"Testquelle")
    mapping=csvread(TEST/"lokale_bildzuordnung.csv")
    check([int(r["index"]) for r in mapping]==list(range(999)),"Testmapping-Index")
    check(all(r["image_id"]==stem(t["path"]) for r,t in zip(mapping,testrows)),"Testmapping-ID")
    check(len({r["image_id"] for r in mapping})==999 and len({r["sha256"] for r in mapping})==999,"Testmapping-Duplikat")
    check(not ({stem(r["path"]) for r,m in zip(valrows,mask) if m}&{r["image_id"] for r in mapping}),"Oxford-Splits überlappen")
    # Nur die gespeicherte Prüfsummenliste lesen, keine Bilddateien.
    protected=js(PROTECTED)
    val_hashes={protected[str(ROOT / Path(r["path"]))] for r,m in zip(valrows,mask) if m}
    test_hashes={r["sha256"] for r in mapping}
    check(not val_hashes.intersection(test_hashes),"Oxford-Splits SHA-Überschneidung")
    check(all(protected[str(ROOT / Path(r["path"]))]==m["sha256"] for r,m in zip(testrows,mapping)),"Testmapping-SHA")
    data={"val":{},"test":{}}
    predictions={"val":{},"test":{}}
    originals={}
    for e,s in PAIRS:
        entry=entries[e,s]; hp=history(e,s)
        check(hashes[hp.relative_to(ROOT).as_posix()]==entry["protokolle_sha256"]["history.json"],"History-SHA")
        h=js(hp)
        if isinstance(h,dict): h=h["history"]
        check(len(h)==20,"History-Länge")
        b=h[entry["best_epoch"]-1]
        check(b["epoch"]==entry["best_epoch"],"Beste Epoche")
        pv=integer(b["predictions"]); mv=metrics(yv,pv)
        check(np.array_equal(mv["confusion_matrix"],b["confusion_matrix"]),"Val-Konfusion")
        check(mv["correct"]==entry["val_correct"] and close(mv["macro_f1"],entry["val_macro_f1"]) and close(mv["accuracy"],entry["val_accuracy"]),"Val-Metriken")
        for mk in ("accuracy","macro_f1","correct"):
            a=selection["experimente"][e]["val_"+mk]["werte"][SEEDS.index(s)]
            check(close(a,mv[mk]),"Auswahl-Metrik")
        rows=csvread(TEST/f"vorhersagen_{e}_seed{s}.csv")
        check([int(r["index"]) for r in rows]==list(range(999)),"Vorhersage-Index")
        check(np.array_equal(integer([r["label"] for r in rows]),yt),"Testlabels")
        pt=integer([r["vorhersage"] for r in rows]); mt=metrics(yt,pt)
        check(np.array_equal(integer([r["richtig"] for r in rows]),(pt==yt).astype(int)),"Testkorrektheit")
        stored=js(TEST/f"metriken_{e}_seed{s}.json")
        for k in METRICS: check(close(mt[k],stored[k]),"Test-Metrik "+k)
        check(np.array_equal(mt["confusion_matrix"],stored["confusion_matrix"]),"Test-Konfusion")
        predictions["val"][e,s]=pv; predictions["test"][e,s]=pt
        data["val"][e,s]=mv; data["test"][e,s]=mt
    tv=csvread(TVAL); check(len(tv)==1233,"Teacher-Val-Größe")
    for r,v,y in zip(tv,valrows,yv):
        check(r["image_id"]==stem(v["path"]) and IDX[r["klasse_wahr"]]==y,"Teacher-Val-Zuordnung")
        check(int(r["richtig"])==int(IDX[r["klasse_vorhergesagt"]]==y),"Teacher-Val-richtig")
    pv=integer([IDX[r["klasse_vorhergesagt"]] for r in tv])
    mv=metrics(yv,pv)
    check(mv["correct"]==1198 and close(mv["macro_f1"],.9773479941128906),"Teacher-Val-Metrik")
    predictions["val"]["Teacher","Referenz"]=pv; data["val"]["Teacher","Referenz"]=mv
    for name in REFS:
        pt,original=get_ref_test(yt,mapping,name); mt=metrics(yt,pt)
        saved=js(REF_TEST/f"metriken_{REFS[name]}.json")
        check(close(mt["accuracy"]*100,saved["accuracy"]) and close(mt["macro_f1"],saved["macro_f1"]),"Referenzmetriken")
        predictions["test"][name,"Referenz"]=pt; data["test"][name,"Referenz"]=mt
        originals[name]=original
    mc=csvread(TEST/"mcnemar_familien.csv")
    boot=csvread(TEST/"bootstrap_differenzen.csv")
    check(len(mc)==len(boot)==42,"Statistik-Dateien unvollständig")
    lookup=lambda r:(r["familie"],r["modell_a"],r["modell_b"],int(r["seed"]))
    check(len({lookup(r) for r in mc})==42 and {lookup(r) for r in mc}=={lookup(r) for r in boot},"Statistik-Zuordnung")
    for r in mc:
        _,a,b,s=lookup(r)
        ma=data["test"][a,s]; mb=data["test"][b,"Referenz" if b in REFS else s]
        check(ma["correct"]-mb["correct"]==int(r["b"])-int(r["c"]),"McNemar-Korrektheitsdifferenz")
    return data,predictions,yv,yt,mask,originals,mc,boot

def b2(data,pred,yt,originals):
    """B2: Konfidenzintervalle je Lauf auf dem Test."""
    rows=[]
    for name,s in KEYS:
        m=data["test"][name,s]
        lo,hi=wilson(m["correct"],m["n"])
        y,p=originals[name] if name in REFS else (yt,pred["test"][name,s])
        l,h=bootstrap(y,p)
        verified=None
        if name in REFS:
            w,f=EXPECTED_CI[name]; saved=js(REF_TEST/f"metriken_{REFS[name]}.json")
            # Numerisch exakt bis auf letzte Float-Rundungsstelle.
            check(close([lo*100,hi*100],w,1e-12) and close([l,h],f,1e-12),"Referenzintervalle nicht reproduziert")
            check(close(w,saved["accuracy_wilson95"],1e-12) and close(f,saved["macro_f1_bootstrap95"],1e-12),"Referenzintervall-Datei")
            verified=True
        rows.append(dict(modell=name,seed=s,n=m["n"],correct=m["correct"],accuracy=m["accuracy"],
                         accuracy_wilson95_unten=lo,accuracy_wilson95_oben=hi,
                         macro_f1=m["macro_f1"],macro_f1_bootstrap95_unten=l,macro_f1_bootstrap95_oben=h,
                         bootstrap_ziehungen=2000,bootstrap_seed=42,abgleich_station1=verified))
    return rows

def b3(data,mc):
    """B3: gepaarte Differenzen über die Seeds."""
    rows=[]
    for split in ("val","test"):
        for group,pairs in GROUPS.items():
            if split=="val" and group=="referenz": continue
            for a,b in pairs:
                for k in METRICS:
                    v=[data[split][a,s][k]-data[split][b,"Referenz" if b in REFS else s][k] for s in SEEDS]
                    matched=None
                    if split=="test":
                        hits=[r for r in mc if {r["modell_a"],r["modell_b"]}=={a,b}]
                        if hits: matched=True # Alle passenden Paare bereits anhand b-c geprüft.
                    rows.append(dict(split=split,gruppe=group,modell_a=a,modell_b=b,kennzahl=k,
                                     **{f"d_seed{s}":x for s,x in zip(SEEDS,v)},**summary(v),
                                     n_positiv=sum(x>0 for x in v),n_negativ=sum(x<0 for x in v),
                                     n_null=sum(x==0 for x in v),kontrolle_mcnemar=matched))
    return rows

def gap_value(n,d):
    return n/d if d>0 else None

def b4(data):
    """B4: geschlossener Abstand zum Teacher."""
    rows=[]
    for split in ("val","test"):
        for e in ES[1:]:
            for k in ("macro_f1","accuracy"):
                t=data[split]["Teacher","Referenz"][k]
                n=[data[split][e,s][k]-data[split]["E1",s][k] for s in SEEDS]
                d=[t-data[split]["E1",s][k] for s in SEEDS]
                g=[gap_value(a,b) for a,b in zip(n,d)]
                delta=[a-b for a,b in zip(n,d)]
                mean=float(np.mean(g)) if all(x is not None for x in g) else None
                ratio=gap_value(float(np.mean(n)),float(np.mean(d)))
                desc="nicht_definiert" if mean is None else "ueber_teacher" if mean>1 else "erreicht" if mean==1 else "verschlechterung" if mean<0 else "teilweise_geschlossen"
                row=dict(split=split,experiment=e,kennzahl=k,teacher_wert=t)
                for s,a,b,c,x in zip(SEEDS,n,d,g,delta):
                    row.update({f"zaehler_seed{s}":a,f"nenner_seed{s}":b,f"G_seed{s}":c,f"delta_zu_teacher_seed{s}":x})
                row.update(G_mittel_der_anteile=mean,G_anteil_der_mittelwerte=ratio,
                           delta_zu_E1_mittel=float(np.mean(n)),delta_zu_teacher_mittel=float(np.mean(delta)),
                           ueber_teacher=sum(x is not None and x>1 for x in g),deutung=desc)
                if split=="val" and e=="E6" and k=="macro_f1":
                    check(close(mean,.7208654,1e-6) and close(ratio,.7385551,1e-6),"Val-Abstand E6")
                rows.append(row)
    return rows

def newcombe(a,b,wa,wb):
    """Newcombe-Intervall der Differenz zweier Anteile aus ihren Wilson-Intervallen."""
    delta=a-b
    return (float(delta-np.sqrt((a-wa[0])**2+(wb[1]-b)**2)),
            float(delta+np.sqrt((wa[1]-a)**2+(b-wb[0])**2)))

def spearman(x,y):
    # Kein Hypothesentest, nur Rangkorrelationskoeffizient.
    a,b=rankdata(x),rankdata(y)
    return float(np.corrcoef(a,b)[0,1]) if np.std(a)>0 and np.std(b)>0 else None

def kendall_b(x,y):
    """Kendalls Tau-b mit Korrektur für Bindungen."""
    c=d=tx=ty=0
    for i in range(len(x)):
        for j in range(i+1,len(x)):
            a=np.sign(x[i]-x[j]); b=np.sign(y[i]-y[j])
            if a==0 and b==0: continue
            if a==0: tx+=1
            elif b==0: ty+=1
            elif a==b: c+=1
            else: d+=1
    den=np.sqrt((c+d+tx)*(c+d+ty))
    return float((c-d)/den) if den else None

def b5(data,pred,yv,yt,mask):
    """B5: Oxford-Teil der Validierung gegen den Test, mit umgewichteter Accuracy."""
    rows=[]; classes=[]; cm_by={}
    weights=np.bincount(yt,minlength=10)/len(yt)
    for name,s in PAIRS+[("Teacher","Referenz")]:
        pv=pred["val"][name,s]; t=data["test"][name,s]
        v=metrics(yv[mask],pv[mask]); nv=metrics(yv[~mask],pv[~mask]); full=data["val"][name,s]
        wv=wilson(v["correct"],v["n"]); wt=wilson(t["correct"],t["n"])
        lo,hi=newcombe(t["accuracy"],v["accuracy"],wt,wv)
        row=dict(modell=name,seed=s)
        for tag,m,w in [("val_oxford",v,wv),("test",t,wt)]:
            row.update({f"{tag}_n":m["n"],f"{tag}_correct":m["correct"],f"{tag}_acc":m["accuracy"],
                        f"{tag}_acc_wilson_unten":w[0],f"{tag}_acc_wilson_oben":w[1],
                        f"{tag}_bacc":m["macro_recall"],f"{tag}_macro_f1":m["macro_f1"]})
        row.update(val_oxford_acc_umgewichtet=float(weights@v["recall"]),
                   delta_acc=t["accuracy"]-v["accuracy"],delta_acc_newcombe_unten=lo,delta_acc_newcombe_oben=hi,
                   delta_bacc=t["macro_recall"]-v["macro_recall"],delta_macro_f1=t["macro_f1"]-v["macro_f1"],
                   val_gesamt_acc=full["accuracy"],val_gesamt_macro_f1=full["macro_f1"],val_gesamt_bacc=full["macro_recall"],
                   val_ohne_oxford_acc=nv["accuracy"],val_ohne_oxford_macro_f1=nv["macro_f1"],val_ohne_oxford_bacc=nv["macro_recall"])
        rows.append(row); cm_by[name,s]=(v["confusion_matrix"],t["confusion_matrix"])
    for e in ES:
        cm_by[e,"summe"]=tuple(np.sum([cm_by[e,s][i] for s in SEEDS],axis=0) for i in (0,1))
    for (name,s),(vc,tc) in cm_by.items():
        for i,k in enumerate(CLASSES):
            a=vc[i,i]/vc[i].sum(); b=tc[i,i]/tc[i].sum()
            classes.append(dict(modell=name,seed=s,klasse=k,n_val_oxford=int(vc[i].sum()),recall_val_oxford=float(a),
                                n_test=int(tc[i].sum()),recall_test=float(b),delta_recall=float(b-a)))
    students=rows[:18]
    fields=("val_gesamt_macro_f1","val_oxford_macro_f1","test_macro_f1")
    vectors={k:[r[k] for r in students] for k in fields}
    configs={e:{k:summary([r[k] for r in students if r["modell"]==e])
                for k in students[0] if k not in ("modell","seed")} for e in ES}
    means={k:[configs[e][k]["mittelwert"] for e in ES] for k in fields}
    order=lambda names,v:[str(names[i]) for i in np.argsort(-np.array(v),kind="stable")]
    names=[f"{e}/{s}" for e,s in PAIRS]
    ranks=dict(spearman_val_oxford_test=spearman(vectors[fields[1]],vectors[fields[2]]),
               spearman_val_test=spearman(vectors[fields[0]],vectors[fields[2]]),
               kendall_tau_b_val_test=kendall_b(means[fields[0]],means[fields[2]]),
               kendall_tau_b_val_oxford_test=kendall_b(means[fields[1]],means[fields[2]]),
               rangfolgen_laeufe={k:order(names,v) for k,v in vectors.items()},
               rangfolgen_konfigurationen={k:order(ES,v) for k,v in means.items()})
    return rows,classes,configs,ranks

def figures(folder,data,b2rows,b3rows,b4rows,b5rows,classrows,mc,boot):
    """Erzeugt die Diagramme D1 bis D10 als PNG und PDF."""
    folder.mkdir()
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "figure.dpi":120,"pdf.fonttype":42})
    def save(fig,name,source):
        fig.text(.01,.012,"Datenquelle: "+source,fontsize=8,color="#555555")
        fig.tight_layout(rect=(0,.035,1,1))
        fig.savefig(folder/(name+".png"),dpi=300,bbox_inches="tight")
        fig.savefig(folder/(name+".pdf"),bbox_inches="tight")
        plt.close(fig)
    def ref_lines(ax,split,scale=1):
        for ref in REFS:
            if (ref,"Referenz") in data[split]:
                ax.axhline(data[split][ref,"Referenz"]["macro_f1"]*scale,ls="--",color=COLORS[ref],lw=1,label=ref)
    # D1 – Intervalle und Seed-Mittelwerte getrennt.
    fig,axes=plt.subplots(1,2,figsize=(11,9),sharey=True)
    by={(r["modell"],r["seed"]):r for r in b2rows}
    for ax,k,ci,scale in [(axes[0],"accuracy","accuracy_wilson95",100),(axes[1],"macro_f1","macro_f1_bootstrap95",1)]:
        for i,(e,s) in enumerate(PAIRS):
            r=by[e,s]; p=r[k]
            ax.hlines(i,r[ci+"_unten"]*scale,r[ci+"_oben"]*scale,color=COLORS[e],lw=1)
            ax.scatter(p*scale,i,marker=MARKERS[s],color=COLORS[e],s=20)
        for i,e in enumerate(ES):
            ax.scatter(np.mean([by[e,s][k] for s in SEEDS])*scale,3*i+1.35,marker="D",s=27,color=COLORS[e],edgecolor="black",zorder=4)
        for name in REFS:
            r=by[name,"Referenz"]
            ax.axvspan(r[ci+"_unten"]*scale,r[ci+"_oben"]*scale,color=COLORS[name],alpha=.07)
            ax.axvline(r[k]*scale,ls="--",color=COLORS[name],label=name)
        ax.set_xlabel("Accuracy (%) – 95-%-Wilson" if k=="accuracy" else "Macro-F1 – 95-%-Bootstrap")
        ax.legend(fontsize=8,loc="lower right"); ax.grid(axis="x",alpha=.2)
    axes[0].set_yticks(range(18),[f"{e} / {s}" for e,s in PAIRS]); axes[0].invert_yaxis()
    save(fig,"d1_test_forest","B2; Raute = Seed-Mittel ohne eigenes Intervall")
    # D2 – gepaarte Differenz jeder KD-Konfiguration zu E1, ein Feld je Split.
    fig,axes=plt.subplots(2,5,figsize=(13,6),sharey="row")
    for i,split in enumerate(("val","test")):
        for j,e in enumerate(ES[1:]):
            ax=axes[i,j]
            for s in SEEDS:
                ax.plot([0,1],[data[split]["E1",s]["macro_f1"],data[split][e,s]["macro_f1"]],marker=MARKERS[s],color=COLORS[e],alpha=.8)
            ax.set_xticks([0,1],["E1",e]); ax.set_title(split+" / "+e); ax.grid(axis="y",alpha=.2)
        axes[i,0].set_ylabel("Macro-F1")
    save(fig,"d2_seed_paare","AUS, MET; verbunden = gleicher Seed")
    # D3 – alle beschreibenden Macro-F1-Differenzen.
    rr=[r for r in b3rows if r["kennzahl"]=="macro_f1"]
    pairs=list(dict.fromkeys((r["modell_a"],r["modell_b"]) for r in rr))
    fig,ax=plt.subplots(figsize=(9,7))
    for r in rr:
        i=pairs.index((r["modell_a"],r["modell_b"]))+(-.13 if r["split"]=="val" else .13)
        color="#0072B2" if r["split"]=="val" else "#D55E00"
        for s in SEEDS: ax.scatter(r[f"d_seed{s}"],i,marker=MARKERS[s],c=color,s=20,alpha=.75)
        ax.scatter(r["mittelwert"],i,marker="D",c=color,edgecolor="black",s=42)
    ax.axvline(0,color="black",lw=1); ax.set_yticks(range(len(pairs)),[a+" – "+b for a,b in pairs])
    ax.invert_yaxis(); ax.set_xlabel("Δ Macro-F1 (A − B)")
    ax.legend(handles=[Line2D([0],[0],color=c,label=l) for c,l in [("#0072B2","Validierung"),("#D55E00","Test")]])
    save(fig,"d3_differenzen","B3; Raute = Mittelwert")
    # D4 – keine neuen Tests; Holm-Entscheidungen aus der Datei gelesen.
    key=lambda r:(r["familie"],r["modell_a"],r["modell_b"],int(r["seed"]))
    mm={key(r):r for r in mc}
    fig,ax=plt.subplots(figsize=(10,13))
    for i,r in enumerate(boot):
        x,l,h=map(float,(r["delta_macro_f1"],r["ci95_unten"],r["ci95_oben"]))
        significant=float(mm[key(r)]["p_holm"])<.05
        ax.hlines(i,l,h,color="#555555",lw=1)
        ax.scatter(x,i,facecolor="#0072B2" if significant else "white",edgecolor="#0072B2",s=25)
    ax.axvline(0,color="black",lw=1)
    ax.set_yticks(range(len(boot)),[f"{r['familie']}: {r['modell_a']}–{r['modell_b']} / {r['seed']}" for r in boot],fontsize=7)
    ax.invert_yaxis(); ax.set_xlabel("Δ Macro-F1, 95-%-Bootstrap (unkorrigiert)")
    ax.legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor="#0072B2",markeredgecolor="#0072B2",label="McNemar Holm p < 0,05")])
    save(fig,"d4_bootstrap_familien","BOO und MCN; gefüllte Punkte nach Holm, nicht nach Bootstrap")
    # D5 – Hyperparameter, Splits getrennt.
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for i,split in enumerate(("val","test")):
        for j,(ee,xx,xlabel) in enumerate([(("E2","E3","E4"),(.25,.5,.75),"KD-Alpha bei T=4"),(("E5","E3","E6"),(2,4,8),"Temperatur bei Alpha=0,5")]):
            ax=axes[i,j]
            for e,x in zip(ee,xx):
                vals=[data[split][e,s]["macro_f1"] for s in SEEDS]
                for s,v in zip(SEEDS,vals): ax.scatter(x,v,color=COLORS[e],marker=MARKERS[s],s=26)
                ax.errorbar(x,np.mean(vals),yerr=np.std(vals,ddof=1),fmt="D",color=COLORS[e],capsize=4)
            ax.axhline(np.mean([data[split]["E1",s]["macro_f1"] for s in SEEDS]),ls=":",color=COLORS["E1"],label="E1")
            ref_lines(ax,split); ax.set_xticks(xx); ax.set_xlabel(xlabel); ax.set_ylabel("Macro-F1"); ax.set_title(split); ax.legend(fontsize=7)
    save(fig,"d5_alpha_temperatur","AUS und MET; Mittelwert ± SD; D/E ohne signifikante Unterschiede")
    # D6 – Validierung gegen Test.
    fig,axes=plt.subplots(1,2,figsize=(10,5))
    for ax,xkey,title in zip(axes,("val_gesamt_macro_f1","val_oxford_macro_f1"),("Gesamte Validierung","Oxford-Validierung")):
        vals=[r[xkey] for r in b5rows]+[r["test_macro_f1"] for r in b5rows]
        mn,mx=min(vals)-.005,max(vals)+.005
        ax.plot([mn,mx],[mn,mx],ls="--",color="gray")
        for r in b5rows:
            e,s=r["modell"],r["seed"]
            ax.scatter(r[xkey],r["test_macro_f1"],color=COLORS[e],marker=MARKERS.get(s,"D"))
        ax.set(xlabel=title+" Macro-F1",ylabel="Test Macro-F1",xlim=(mn,mx),ylim=(mn,mx))
    axes[1].legend(handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=COLORS[e],label=e) for e in ES+("Teacher",)],fontsize=7)
    save(fig,"d6_val_vs_test","B5; Validierung war Auswahlgrundlage")
    # D7 – geschlossener Abstand und absolute Differenz zum Teacher.
    fig,axes=plt.subplots(1,2,figsize=(11,5))
    for r in b4rows:
        if r["kennzahl"]!="macro_f1": continue
        i=ES[1:].index(r["experiment"])+(-.17 if r["split"]=="val" else .17)
        c="#0072B2" if r["split"]=="val" else "#D55E00"
        for ax,k,factor in [(axes[0],"G_mittel_der_anteile",100),(axes[1],"delta_zu_teacher_mittel",1)]:
            if r[k] is not None: ax.bar(i,r[k]*factor,width=.28,color=c,alpha=.55)
            for s in SEEDS:
                x=r[f"G_seed{s}"] if factor==100 else r[f"delta_zu_teacher_seed{s}"]
                if x is not None: ax.scatter(i,x*factor,c=c,marker=MARKERS[s],edgecolor="black",s=19)
    for ax,base,label in [(axes[0],100,"Abstandsquotient (%)"),(axes[1],0,"Δ Macro-F1 zum Teacher")]:
        ax.axhline(base,color="black",ls="--"); ax.set_xticks(range(5),ES[1:]); ax.set_ylabel(label)
    axes[0].legend(handles=[Line2D([0],[0],color=c,label=l) for c,l in [("#0072B2","Validierung"),("#D55E00","Test")]])
    save(fig,"d7_abstand_teacher","B4; >100 % deskriptives Überschreiten, keine Überlegenheit belegt")
    # D8 – summierte, zeilennormierte Verwechslungen; keine unabhängigen Stichproben.
    c=[]
    for e in ("E1","E6"):
        cm=np.sum([data["test"][e,s]["confusion_matrix"] for s in SEEDS],axis=0)
        c.append(100*cm/cm.sum(1,keepdims=True))
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    delta=c[1]-c[0]; bound=max(float(np.abs(delta).max()),.01)
    for ax,z,title,cmap,l,h in zip(axes,[c[1],c[0],delta],["E6","E1","E6 − E1"],["Blues","Blues","RdBu"],[0,0,-bound],[100,100,bound]):
        im=ax.imshow(z,vmin=l,vmax=h,cmap=cmap); ax.set_title(title); ax.set_xticks(range(10),LABELS,rotation=70,ha="right"); ax.set_yticks(range(10),LABELS); ax.set_xlabel("Vorhersage")
        fig.colorbar(im,ax=ax,shrink=.75,label="%" if l==0 else "Prozentpunkte")
    axes[0].set_ylabel("Wahre Klasse")
    save(fig,"d8_konfusion_e6_e1","Test-MET; summiert über Seeds (dieselben Testbilder)")
    # D9 – F1 je Klasse mit Seed-Punkten.
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,ii in zip(axes,[range(5),range(5,10)]):
        for name,offset in zip(("E1","E6","Teacher","ResNet18"),(-.27,-.09,.09,.27)):
            for j,i in enumerate(ii):
                seeds=SEEDS if name in ES else ("Referenz",)
                values=[data["test"][name,s]["f1"][i] for s in seeds]
                for s,v in zip(seeds,values): ax.scatter(j+offset,v,marker=MARKERS.get(s,"o"),c=COLORS[name],s=18,alpha=.7)
                ax.scatter(j+offset,np.mean(values),marker="D",c=COLORS[name],s=34,edgecolor="black")
        ax.set_xticks(range(5),[LABELS[i] for i in ii],rotation=35,ha="right"); ax.set_ylabel("F1 je Klasse")
    axes[1].legend(handles=[Line2D([0],[0],marker="D",color="none",markerfacecolor=COLORS[e],label=e) for e in ("E1","E6","Teacher","ResNet18")],fontsize=8)
    save(fig,"d9_klassen_f1","Test-MET und Referenzvorhersagen; Raute = Mittel/Referenz")
    # D10 – Oxford-Teilmengen mit tatsächlichen Klassengrößen.
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,name,s in [(axes[0],"E6","summe"),(axes[1],"Teacher","Referenz")]:
        rows=[r for r in classrows if r["modell"]==name and r["seed"]==s]
        x=np.arange(10)
        ax.plot(x,[r["recall_val_oxford"] for r in rows],marker="o",label="Oxford-Val",color="#0072B2")
        ax.plot(x,[r["recall_test"] for r in rows],marker="s",label="Test",color="#D55E00")
        fac=3 if s=="summe" else 1
        ax.set_xticks(x,[f"{LABELS[i]}\n{r['n_val_oxford']//fac}/{r['n_test']//fac}" for i,r in enumerate(rows)],rotation=45,ha="right")
        ax.set(title=name,ylabel="Recall",xlabel="Klasse (n Val / n Test)"); ax.legend()
    save(fig,"d10_oxford_klassen","B5; E6 über drei Seeds gemittelt, Bildzahlen je Split")

def write_overview(path,b3rows,b4rows,b5rows,ranks):
    lines=["# Ergänzende statistische Auswertung B2–B6","",
           "Nur gespeicherte Ergebnisse. Keine neuen Hypothesentests.",
           "95-%-Intervalle je Lauf sind beschreibend; Bilder desselben Tieres können abhängig sein.",
           "Teacher ist ein Einzellauf; drei Seeds erlauben nur beschreibende Seed-Statistik.",
           "Oxford-Validierung ist klein und war Bestandteil der Auswahl. Quelle und Klasse sind in der Gesamtvalidierung gekoppelt.",
           "Der Klassenmix kann den Unterschied beeinflussen, eine kausale Erklärung ist nicht belegt.",
           "Beide Backbones sind auf ImageNet-1k vortrainiert.",
           "Quotienten > 1 bedeuten beschreibendes Überschreiten, nicht formale Überlegenheit. Holm-McNemar bleibt maßgeblich.",
           "ResNet18-Validierung optional ausgelassen. Effizienzdiagramm D11 folgt separat.","",
           "| Split | E6−E1 Macro-F1 Mittel | SD |","|---|---:|---:|"]
    for r in b3rows:
        if r["modell_a"]=="E6" and r["modell_b"]=="E1" and r["kennzahl"]=="macro_f1":
            lines.append(f"| {r['split']} | {r['mittelwert']:.6f} | {r['sd_ddof1']:.6f} |")
    lines+=["","| Split | E6 G Mittel der Anteile | Verhältnis der Mittel | Δ Teacher F1 |","|---|---:|---:|---:|"]
    for r in b4rows:
        if r["experiment"]=="E6" and r["kennzahl"]=="macro_f1":
            lines.append(f"| {r['split']} | {r['G_mittel_der_anteile']:.6f} | {r['G_anteil_der_mittelwerte']:.6f} | {r['delta_zu_teacher_mittel']:.6f} |")
    lines+=["","| Modell | Seed | Oxford-Val Acc | Test Acc |","|---|---|---:|---:|"]
    for r in b5rows:
        if r["modell"] in ("E6","Teacher"):
            lines.append(f"| {r['modell']} | {r['seed']} | {100*r['val_oxford_acc']:.2f} % | {100*r['test_acc']:.2f} % |")
    lines+=["",f"Spearman Gesamt-Val/Test: {ranks['spearman_val_test']}",
            f"Spearman Oxford-Val/Test: {ranks['spearman_val_oxford_test']}",""]
    path.write_text("\n".join(lines),encoding="utf-8")

def self_test():
    y=np.arange(10).repeat(100); p=y.copy()
    check(metrics(y,p)["macro_f1"]==1,"Perfekte Vorhersage")
    check(metrics(y,p)["accuracy"]==1,"Accuracy")
    check(bootstrap(y,p,reps=20)==[1,1],"Bootstrap")
    check(close(np.array(wilson(970,999))*100,EXPECTED_CI["Teacher"][0],1e-12),"Wilson")
    check(gap_value(1,0) is None and gap_value(.04,.02)==2,"Abstandsquotient")
    check(close(spearman([1,2,3],[3,2,1]),-1),"Spearman")
    check(kendall_b([1,2,3],[3,2,1])==-1,"Kendall")
    a,b=newcombe(.95,.90,wilson(95,100),wilson(90,100))
    check(a<.05<b,"Newcombe")
    print("Synthetischer Selbsttest bestanden. Keine Projektresultate oder Bilder gelesen.")

def main():
    parser=argparse.ArgumentParser(description="Station 2 – ergänzende Auswertung B2–B6")
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test",action="store_true")
    group.add_argument("--analyse",action="store_true")
    args=parser.parse_args()
    if args.self_test:
        self_test(); return
    check(Path.cwd().resolve()==ROOT.resolve(),"Aus Projekt-Hauptordner ausführen")
    check(not OUT.exists(),"Ausgabeordner existiert; nichts wird überschrieben")
    before=snapshot()
    assert_fixed(before)
    pr=provenance()
    OUT.mkdir(exist_ok=False)
    prot=dict(status="running",start_utc=now(),provenienz=pr)
    jsonout(OUT/"auswertung_protokoll.json",prot)
    try:
        data,pred,yv,yt,mask,orig,mc,boot=load_all(before)
        print("P3–P7: gespeicherte Vorhersagen und Kennzahlen geprüft")
        r2=b2(data,pred,yt,orig); both(OUT,"b2_konfidenzintervalle",r2)
        print("B2: Intervalle, Referenzabgleich bestanden")
        r3=b3(data,mc); both(OUT,"b3_gepaarte_differenzen",r3)
        r4=b4(data); both(OUT,"b4_geschlossener_abstand",r4)
        print("B3/B4: gepaarte Differenzen und Abstand berechnet")
        r5,cl,config,ranks=b5(data,pred,yv,yt,mask)
        csvout(OUT/"b5_oxford_validierung_vs_test.csv",r5)
        jsonout(OUT/"b5_oxford_validierung_vs_test.json",dict(laeufe=r5,konfigurationen=config))
        csvout(OUT/"b5_klassen.csv",cl); jsonout(OUT/"b5_rangkorrelation.json",ranks)
        print("B5: Oxford-Teilmengen-Auswertung fertig")
        figures(OUT/"diagramme",data,r2,r3,r4,r5,cl,mc,boot)
        write_overview(OUT/"zusammenfassung.md",r3,r4,r5,ranks)
        print("B6: 10 Diagramme (PNG/PDF) erzeugt")
        after=snapshot()
        jsonout(OUT/"eingaben_pruefsummen.json",dict(vor=before,nach=after,unveraendert=before==after))
        check(before==after,"Eingabedateien verändert")
        prot.update(status="completed",ende_utc=now(),eingaben_unveraendert=True)
        jsonout(OUT/"auswertung_protokoll.json",prot)
        print("B2–B6 abgeschlossen. Kein erneuter Oxford-Test. Eingaben unverändert.")
    except BaseException as exc:
        # Auch im Fehlerfall die unveränderten Eingaben dokumentieren, sofern lesbar.
        try:
            after=snapshot()
            jsonout(OUT/"eingaben_pruefsummen.json",dict(vor=before,nach=after,unveraendert=before==after))
        except Exception:
            pass
        # Keine lokalen Bildnamen oder Benutzerpfade in den versionierbaren Protokollen.
        prot.update(status="aborted",ende_utc=now(),fehler_typ=type(exc).__name__)
        jsonout(OUT/"auswertung_protokoll.json",prot)
        raise

if __name__=="__main__":
    main()
