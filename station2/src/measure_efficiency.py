"""Station 2 – Effizienz, Teil 1: Selbsttest und statische Kennzahlen.
Implementierungsbeispiel. Nur synthetische Eingaben, keine Datensatzbilder.
Die langen Benchmark-Modi folgen separat nach der technischen Abnahme.
"""
import argparse
import copy
import gc
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

os.environ["TIMM_FUSED_ATTN"] = "0"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"src"))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_directml
from torchvision.models import vit_b_16
from torch.utils.flop_counter import FlopCounterMode
from vit_lora import load_lora_checkpoint, LoRAAttention
from student_deit import build_student
from train_resnet18_adaptation import load_resnet18_checkpoint
from evaluate_station1_oxford_test import state_sha, no_training

RESULTS = ROOT/"station2/results"
OUT = RESULTS/"effizienz"
MAN = RESULTS/"auswertung_validierung/checkpoint_manifest.json"
BASE = Path(torch.hub.get_dir())/"checkpoints/vit_b_16-c867db91.pth"
RBASE = Path(torch.hub.get_dir())/"checkpoints/resnet18-f37072fd.pth"
RUN = ROOT/"results/20261106T110038Z_15000/seed_42"
CP = {
    "T1":RUN/"vit_b16_lora_r4/best_lora.pt",
    "T2":RUN/"vit_b16_lora_r4/best_lora.pt",
    "S-E1":RESULTS/"main/E1/seed_42/best.pt",
    "S-E6":RESULTS/"main/E6/seed_42/best.pt",
    "R":RUN/"resnet18_finetune/best_resnet18.pt",
}
SHA = {
    "T1":"d5455044f8299a6d5f2110e0ba719c6c47848b5e510ca67a93d88c3573f2b557",
    "T2":"d5455044f8299a6d5f2110e0ba719c6c47848b5e510ca67a93d88c3573f2b557",
    "S-E1":"fd51b61914969a95059bdf5c7ef5b65bcb4754df47e090762cf40e46a446096c",
    "S-E6":"da7d0f95316b6b0f49d3d7e6ff1e188f27385898683d98f12156076a250903e5",
    "R":"b75c77843e6428c14d104033ae1535de60e6d70c8639634fad41cbee6405a39a",
}
BASE_SHA="c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9"
MAN_SHA="e358e55679f71b75902cf2a428032a5e44bbd4e68981227d83d7b9cc8e17ba73"
EXPECTED={"T1":85953802,"T2":85806346,"S-E1":5526346,"S-E6":5526346,"R":11181642}
TRAINABLE={"T1":155146,"T2":None,"S-E1":5526346,"S-E6":5526346,"R":11181642}
LITERATURE={"T1":17.6,"T2":17.6,"S-E1":1.26,"S-E6":1.26,"R":1.82}
VARIANTS=[("T1","getrennt"),("T2","merged"),
          ("S-E1","lin"),("S-E1","conv"),("S-E6","lin"),("S-E6","conv"),("R","standard")]
PATCH_MAC=196*768*192
LORA_MAC=12*2*197*(768*4+4*768)

def check(ok,msg):
    if not ok:
        raise RuntimeError(msg)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def verify(path,expected):
    check(len(expected)==64,"Ungültige Soll-Prüfsumme")
    check(path.is_file(),"Datei fehlt: "+path.name)
    check(sha(path)==expected,"SHA-256 falsch: "+path.name)

def inputs_snapshot():
    result={}
    for name in CP:
        verify(CP[name],SHA[name])
        result[name]=SHA[name]
    verify(BASE,BASE_SHA); result["vit_basis"]=BASE_SHA
    verify(MAN,MAN_SHA); result["manifest"]=MAN_SHA
    check(RBASE.is_file(),"ResNet18-Basisgewichte fehlen")
    result["resnet_basis"]=sha(RBASE)
    return result

def manifest_entry(name):
    man=json.loads(MAN.read_text(encoding="utf-8-sig"))
    rows=[r for r in man["checkpoints"] if r["experiment"]==name[2:] and int(r["seed"])==42]
    check(len(rows)==1,"Student-Manifest-Eintrag fehlt")
    check(rows[0]["checkpoint_sha256"]==SHA[name],"Manifest-Checkpoint stimmt nicht")
    return rows[0]

def freeze(model):
    """CPU, eval(), keine Gradienten; prüft FP32."""
    model.cpu().eval().requires_grad_(False)
    check(all(p.dtype==torch.float32 for p in model.parameters()),"Nicht FP32")
    return model

def synthetic(batch=8):
    """Synthetische Eingabe mit festem Seed; keine Datensatzbilder."""
    return torch.randn(batch,3,224,224,generator=torch.Generator().manual_seed(42),dtype=torch.float32)

def max_delta(a,b):
    check(a.shape==b.shape and torch.isfinite(a).all() and torch.isfinite(b).all(),"Ungültige Logits")
    return float((a-b).abs().max().item())

def teacher():
    verify(BASE,BASE_SHA)
    verify(CP["T1"],SHA["T1"])
    model,_,config,ck=load_lora_checkpoint(CP["T1"])
    check(config["rank"]==4 and config["alpha"]==16,"Falscher Teacher")
    check(config["trainable_parameters"]==155146,"Teacher Trainingsparameter")
    check(sum(v.numel() for v in ck["trainable"].values())==155146,"Adaptergröße")
    return freeze(model)

class MergedAttention(nn.Module):
    """Expliziter Attention-Pfad ohne LoRA. Gleiche Parameternamen wie MHA."""
    def __init__(self,native):
        super().__init__()
        self.in_proj_weight=native.in_proj_weight
        self.in_proj_bias=native.in_proj_bias
        self.out_proj=native.out_proj
        self.num_heads=native.num_heads
        self.embed_dim=native.embed_dim
    def forward(self,query,key,value,need_weights=False):
        check(query is key is value and not need_weights,"Nur ViT Self-Attention")
        b,n,_=query.shape; d=self.embed_dim//self.num_heads
        q,k,v=F.linear(query,self.in_proj_weight,self.in_proj_bias).chunk(3,dim=-1)
        q,k,v=(x.reshape(b,n,self.num_heads,d).transpose(1,2) for x in (q,k,v))
        att=torch.softmax(torch.matmul(q,k.transpose(-2,-1))/math.sqrt(d),dim=-1)
        out=torch.matmul(att,v).transpose(1,2).reshape(b,n,self.embed_dim)
        return self.out_proj(out),None

def merge_teacher(t1,form="native"):
    # Keine Mutation von T1: jedes Zielgewicht wird separat kopiert.
    """Rechnet LoRA in Query und Value ein (W' = W + 4 · B·A) und liefert T2."""
    merged=vit_b_16(weights=None)
    merged.heads.head=nn.Linear(768,10)
    original=t1.state_dict()
    updates={}
    for i,layer in enumerate(t1.encoder.layers):
        a=layer.self_attention
        check(isinstance(a,LoRAAttention),"LoRAAttention fehlt")
        check(a.scaling==4.0,"Falsche LoRA-Skalierung")
        w=a.in_proj_weight.detach().clone()
        with torch.no_grad():
            w[:768].add_(a.lora_B_query@a.lora_A_query,alpha=4.0)
            w[1536:].add_(a.lora_B_value@a.lora_A_value,alpha=4.0)
        updates[f"encoder.layers.encoder_layer_{i}.self_attention.in_proj_weight"]=w
    dst=merged.state_dict()
    check(set(dst).issubset(original),"T2-Parameternamen passen nicht")
    merged.load_state_dict({k:updates[k] if k in updates else original[k] for k in dst},strict=True)
    if form=="explizit":
        for layer in merged.encoder.layers:
            layer.self_attention=MergedAttention(layer.self_attention)
    return freeze(merged)

def student(name,variant):
    verify(CP[name],SHA[name])
    entry=manifest_entry(name)
    ck=torch.load(CP[name],map_location="cpu",weights_only=True)
    m=build_student(pretrained=False,optimized=(variant=="lin"))
    m.load_state_dict(ck["state_dict"],strict=True)
    check(state_sha(m)==entry["state_sha256"],"Student-Gewichtszustand falsch")
    return freeze(m)

def resnet():
    verify(CP["R"],SHA["R"])
    # Laut Projektplan liefert der Loader das Modell und ggf. Metadaten.
    result=load_resnet18_checkpoint(CP["R"])
    if isinstance(result,nn.Module):
        m=result
    elif isinstance(result,(tuple,list)):
        models=[
            x for x in result
            if isinstance(x, nn.Module)
            and sum(p.numel() for p in x.parameters()) == EXPECTED["R"]
        ]
        check(len(models)==1,"ResNet18-Loader: unerwartete Rückgabe")
        m=models[0]
    else:
        raise RuntimeError("ResNet18-Loader: unerwartete Rückgabe")
    # Falls der Loader Konfigurationen mitliefert, kontrolliere die Trainingsparameter.
    if isinstance(result,(tuple,list)):
        for value in result:
            if isinstance(value,dict) and "trainable_parameters" in value:
                check(int(value["trainable_parameters"])==TRAINABLE["R"],"ResNet18-Trainingsparameter")
    h=state_sha(m)
    check(h.startswith("d2a4cc83") and h.endswith("be0f"),"ResNet18-Zustands-SHA")
    return freeze(m)

def load_model(name,variant,t2_form):
    if name=="T1": return teacher()
    if name=="T2":
        original=teacher()
        digest=state_sha(original)
        model=merge_teacher(original,t2_form)
        check(state_sha(original)==digest,"T1 wurde verändert")
        return model
    if name=="R": return resnet()
    return student(name,variant)

def rejected_warnings(ws):
    return [str(w.message) for w in ws if any(s in str(w.message).lower() for s in
           ("fall back","fallback","falling back","cpu backend","not currently supported"))]

def dml_probe(model,x,device):
    """Prüft auf DirectML: Gewichte unverändert, Ausgabe wie auf der CPU, kein CPU-Rückfall."""
    digest=state_sha(model)
    with torch.no_grad():
        ref=model(x).cpu()
        with warnings.catch_warnings(record=True) as records:
            warnings.simplefilter("always")
            model.to(device)
            check(state_sha(model)==digest,"Gewichte auf DML verändert")
            inp=x.to(device)
            got=model(inp).cpu()
            # Kurzer Funktions- und Synchronisationsversuch, keine Benchmark-Rohdaten.
            small=inp[:1]
            started=time.perf_counter()
            for _ in range(10):
                out=model(small).cpu()
            sec=time.perf_counter()-started
            check(torch.isfinite(out).all(),"Ungültige DML-Ausgabe")
            model.cpu()
        check(state_sha(model)==digest,"Gewichte nach DML verändert")
    return dict(cpu_dml_max_delta=max_delta(ref,got),
                cpu_fallback_warnungen=len(rejected_warnings(records)),
                warnungsanzahl=len(records),probe_10_durchlaeufe_s=sec)

def require_probe(r,name):
    check(r["cpu_dml_max_delta"]<=1e-3,"CPU/DML-Äquivalenz: "+name)
    check(r["cpu_fallback_warnungen"]==0,"CPU-Rückfall: "+name)

def choose_t2(x,device):
    """Wählt die T2-Form (native oder explizite Attention), deren Ausgabe zu T1 passt."""
    t1=teacher(); before=state_sha(t1)
    with torch.no_grad():
        y=t1(x).cpu()
    failures=[]
    for form in ("native","explizit"):
        m=None
        try:
            m=merge_teacher(t1,form)
            delta=max_delta(y,m(x).cpu())
            check(delta<=1e-4,"T1/T2 CPU-Abweichung")
            r=dml_probe(m,x,device)
            require_probe(r,"T2 "+form)
            check(state_sha(t1)==before,"T1 beim Mergen verändert")
            return form,dict(t1_t2_max_delta=delta,**r,native_versuch_fehler=failures)
        except (RuntimeError,NotImplementedError) as exc:
            failures.append(form+": "+type(exc).__name__)
            print("T2-Variante nicht verwendbar:",form,str(exc).splitlines()[0])
        finally:
            del m; gc.collect()
    raise RuntimeError("Keine zulässige T2-Variante: "+str(failures))

def param_info(name,m):
    p=sum(x.numel() for x in m.parameters())
    check(p==EXPECTED[name],f"{name}: Parameterzahl {p} statt {EXPECTED[name]}")
    f=sum(x.numel() for x in m.buffers() if x.dtype==torch.float32)
    i=sum(x.numel() for x in m.buffers() if x.dtype==torch.int64)
    check(all(x.dtype in (torch.float32,torch.int64) for x in m.buffers()),"Unerwarteter Buffer-Datentyp")
    raw=4*(p+f)+8*i
    return dict(parameter=p,trainierbar_training=TRAINABLE[name],buffer_float32=f,buffer_int64=i,
                fp32_groesse_bytes=raw,fp32_groesse_MB=raw/1e6,fp32_groesse_MiB=raw/2**20)

def count_forward(model,x):
    # Native MHA-Fastpath für die Zählung deaktivieren; wiederherstellen.
    """Zählt FLOPs mit FlopCounterMode (1 MAC = 2 FLOPs)."""
    previous=torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.no_grad(),FlopCounterMode(display=False) as counter:
            out=model(x)
        check(torch.isfinite(out).all(),"Nichtendliche Ausgabe bei FLOP-Zählung")
        counts=counter.get_flop_counts()
        total=int(sum(counts["Global"].values()))
        detail={str(module):{str(op):int(n) for op,n in ops.items()} for module,ops in counts.items()}
        return total,detail
    finally:
        torch.backends.mha.set_fastpath_enabled(previous)

def count_model(name,m,t2_form,full):
    # Für T2 native Attention ggf. nur für die Zählung durch expliziten Pfad ersetzen.
    counted=m
    form=t2_form if name=="T2" else "wie geladen"
    copied=False
    if name=="T2" and t2_form=="native":
        counted=copy.deepcopy(m)
        for layer in counted.encoder.layers:
            layer.self_attention=MergedAttention(layer.self_attention)
        counted=freeze(counted); copied=True
        form="explizit (nur Zählung, gleiche Matrixprodukte)"
        check(max_delta(m(synthetic(1)),counted(synthetic(1)))<=1e-4,"Zählmodell abweichend")
    total,detail=count_forward(counted,synthetic(1))
    gmac=total/2/1e9
    check(abs(gmac-LITERATURE[name])/LITERATURE[name]<=.05,
          f"{name}: {gmac:.6f} GMAC außerhalb Literaturtoleranz")
    total8=None
    if full:
        total8,_=count_forward(counted,synthetic(8))
        check(total8==8*total,name+": MACs nicht linear in Batchgröße")
    patch_mac=None
    if name.startswith("S-"):
        patch= m.patch_embed.proj
        patch_total,_=count_forward(patch,synthetic(1))
        patch_mac=patch_total/2
        check(patch_mac==PATCH_MAC,"Patch-Projektion: MAC-Zählung abweichend")
    if copied: del counted
    return dict(flop_zaehlung_form=form,flops_batch1=total,flops_batch8=total8,
                GFLOPs=total/1e9,GMACs=gmac,patch_MACs=patch_mac,
                literatur_GMACs=LITERATURE[name],literatur_abweichung_rel=(gmac/LITERATURE[name]-1),
                flop_aufschluesselung=detail)

def size_info(name,m):
    """Größe des state_dict und der vorhandenen Checkpoint-Dateien."""
    with io.BytesIO() as buf:
        torch.save(m.state_dict(),buf)
        size=buf.tell()
    return dict(state_dict_bytes=size,state_dict_MB=size/1e6,
                vorhandener_checkpoint_bytes=CP[name].stat().st_size,
                checkpoint_typ="LoRA + Kopf (T2 nur abgeleitet)" if name=="T2" else "LoRA + Kopf" if name=="T1" else "vollständiger Trainingscheckpoint",
                basisdatei_bytes=BASE.stat().st_size if name in ("T1","T2") else RBASE.stat().st_size if name=="R" else None)

def environment():
    def command(*args):
        return subprocess.check_output(args,cwd=ROOT,text=True).strip()
    return dict(python=platform.python_version(),os=platform.platform(),
                threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
                gpu=torch_directml.device_name(0),pakete={k:version(k) for k in
                ("torch","torchvision","torch-directml","timm","numpy","safetensors")},
                git_commit=command("git","rev-parse","HEAD"),
                git_dirty=bool(command("git","status","--short")),
                skript_sha256=sha(Path(__file__)),
                energieschema=command("powercfg","/getactivescheme"),
                standby=command("powercfg","/query","SCHEME_CURRENT","SUB_SLEEP","STANDBYIDLE"))

def execute(full):
    check(Path.cwd().resolve()==ROOT.resolve(),"Aus Projekt-Hauptordner starten")
    if full: check(not OUT.exists(),"Effizienzordner existiert bereits")
    torch.set_num_threads(8); torch.set_num_interop_threads(1)
    before=inputs_snapshot()
    device=torch_directml.device()
    x=synthetic(8)
    start=datetime.now(timezone.utc).isoformat()
    rows={}
    with no_training(),torch.no_grad():
        t2_form,t2check=choose_t2(x,device)
        print("T2-Form:",t2_form,"| Delta:",t2check["t1_t2_max_delta"])
        student_checks={}
        for name in ("S-E1","S-E6"):
            a=student(name,"lin"); b=student(name,"conv")
            da,db=state_sha(a),state_sha(b)
            check(da==db,"Studentvarianten: Gewichte verschieden")
            delta=max_delta(a(x),b(x))
            check(delta<=1e-4,"Studentvarianten nicht äquivalent")
            student_checks[name]=delta
            check(state_sha(a)==da and state_sha(b)==db,"Studentgewichte verändert")
            del a,b; gc.collect()
        for name,variant in VARIANTS:
            key=name+"_"+variant
            m=load_model(name,variant,t2_form)
            h=state_sha(m)
            row=dict(modell=name,variante=variant,state_sha256=h,**param_info(name,m))
            if name in student_checks: row["lin_conv_max_delta"]=student_checks[name]
            if name=="T2": row["t1_t2_aequivalenz"]=t2check
            r=dml_probe(m,x,device)
            require_probe(r,key)
            row.update(r)
            row.update(count_model(name,m,t2_form,full))
            if full: row.update(size_info(name,m))
            check(state_sha(m)==h,"Modellgewicht nach Messung verändert")
            verify(CP[name],SHA[name])
            rows[key]=row
            print(f"{key}: {row['parameter']:,} Parameter | {row['GMACs']:.6f} GMAC | CPU/DML delta {r['cpu_dml_max_delta']:.3g} | OK",flush=True)
            del m; gc.collect()
        check(rows["T1_getrennt"]["flops_batch1"]-rows["T2_merged"]["flops_batch1"]==2*LORA_MAC,"LoRA MAC-Differenz")
        check(len({rows[k]["flops_batch1"] for k in rows if k.startswith("S-")})==1,"Student-MACs unterschiedlich")
    after=inputs_snapshot()
    check(before==after,"Eingabedateien verändert")
    if full:
        provenance=environment()
        OUT.mkdir(exist_ok=False)
        (OUT/"modelle_statisch.json").write_text(json.dumps(dict(modelle=rows,t2_form=t2_form,
            zaehlkonvention="Matrixprodukte und Faltungen; 1 MAC = 2 FLOPs; keine elementweisen Operationen",
            lora_zusatz_MACs=LORA_MAC,patch_MACs=PATCH_MAC,
            eingaben_sha256_vor=before,eingaben_sha256_nach=after),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
        (OUT/"protokoll.json").write_text(json.dumps(dict(status="statisch_abgeschlossen",
            start_utc=start,ende_utc=datetime.now(timezone.utc).isoformat(),herkunft=provenance,
            benchmark_hinweis="Nur kurze DML-Funktionsprobe, keine offiziellen Laufzeitmessungen"),ensure_ascii=False,indent=2),encoding="utf-8")
        print("STATISCHE MESSUNGEN ABGESCHLOSSEN:",OUT)
    else:
        print("SELBSTTEST BESTANDEN – keine Ergebnisdateien geschrieben.")
    print("Keine Trainings- oder Testbilder verwendet. Checkpoints unverändert.")

def main():
    parser=argparse.ArgumentParser(description="Station 2 – Effizienz Teil 1")
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test","--selbsttest",dest="self_test",action="store_true")
    group.add_argument("--static","--statisch",dest="static",action="store_true")
    args=parser.parse_args()
    execute(args.static)

if __name__=="__main__":
    main()
