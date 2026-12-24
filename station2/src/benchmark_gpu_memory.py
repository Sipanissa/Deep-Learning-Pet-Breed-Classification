"""Station 2: GPU-Speicher, Implementierungsbeispiel nach Schritt 20/20A.
Nur synthetische Eingaben; kein Training. Windows/DirectML erforderlich.
"""
import argparse
import base64
import collections
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import threading
import time
import traceback
import uuid
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
import torch_directml
import measure_efficiency as base

ROOT = base.ROOT
RESULTS = base.RESULTS
OUT = RESULTS / "effizienz_speicher"
MAIN = RESULTS / "effizienz_haupt"
PILOT = RESULTS / "effizienz"
STATIC = MAIN / "modelle_statisch.json"
PLAN = OUT / "speicher_plan.json"
BLOCKS = OUT / "bloecke"
ARCHIVE = OUT / "ungueltige_bloecke"
LOGS = OUT / "aufrufe"
VARIANTS = tuple(base.VARIANTS)
BATCHES = (1, 8, 16, 32)
CAPACITY = 8573157376
BALANCED = "381b4222-f694-41f0-9685-ff5bb260df2e"
MIN_SAMPLES = 8
PHASE_SECONDS = 15  # K3: einheitlich vor Beginn festgelegt.
THRESHOLDS = dict(I1=2.5, I2_MB=50, I3_MB=50, I4_fraction=0.95,
                  I5=1.2, I6_min_samples=3)
PROC_COUNTERS = ("dedicated usage", "shared usage", "local usage",
                 "non local usage", "total committed")
ADAPTER_COUNTERS = ("dedicated usage", "shared usage")
LUID_RE = re.compile(r"luid_(0x[0-9a-f]+)_(0x[0-9a-f]+)", re.I)
PID_RE = re.compile(r"^pid_(\d+)_", re.I)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8]


def seconds(t):
    return datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, data):
    base.check(not path.exists(), "Datei besteht bereits: " + path.name)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    base.check(not path.exists(), "Datei inzwischen angelegt")
    tmp.rename(path)


def tree_hash(path):
    base.check(path.is_dir(), "Quellordner fehlt: " + path.name)
    return {p.relative_to(path).as_posix(): base.sha(p)
            for p in sorted(path.rglob("*")) if p.is_file()}


def fingerprint():
    return dict(skript_sha256=base.sha(Path(__file__)),
                lader_sha256=base.sha(Path(base.__file__)),
                statik_sha256=base.sha(STATIC))


def packages():
    return {k: version(k) for k in ("torch", "torchvision", "torch-directml",
                                   "timm", "numpy", "safetensors")}


def power():
    scheme = subprocess.check_output(["powercfg", "/getactivescheme"], text=True).strip()
    base.check(BALANCED in scheme.lower(), "Energieschema nicht Ausbalanciert")
    cfg = subprocess.check_output(["powercfg", "/query", "SCHEME_CURRENT",
                                   "SUB_SLEEP", "STANDBYIDLE"], text=True)
    # powercfg listet AC und DC als letzte zwei hexadezimale Werte.
    values = re.findall(r"0x[0-9a-fA-F]+", cfg)
    base.check(len(values) >= 2 and int(values[-2], 16) == 0, "Standby AC nicht 0")
    return scheme


def ps_command(code):
    return ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand",
            base64.b64encode(code.encode("utf-16-le")).decode("ascii")]


PS_PREFIX = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$ProgressPreference = 'SilentlyContinue'
"""


def ps_json(code):
    result = subprocess.run(ps_command(PS_PREFIX + code), capture_output=True,
                            text=True, encoding="utf-8", timeout=60, check=True)
    return json.loads(result.stdout)


def adapter_info():
    rows = ps_json(r"""
$rows = @()
$root = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
Get-ChildItem -Path ($root + '\0*') | ForEach-Object {
  $p = Get-ItemProperty $_.PSPath
  if ($p.DriverDesc -match 'AMD Radeon RX 6600$') {
    $v = $p.'HardwareInformation.qwMemorySize'
    if ($v -is [byte[]] -and $v.Length -eq 8) {$v = [BitConverter]::ToUInt64($v,0)}
    if ($null -ne $v) {
      $rows += [pscustomobject]@{name=$p.DriverDesc; capacity=[uint64]$v; driver=$p.DriverVersion}
    }
  }
}
ConvertTo-Json -InputObject @($rows) -Compress
""")
    base.check(len(rows) == 1 and int(rows[0]["capacity"]) == CAPACITY,
               "RX 6600 / registrierte Kapazität nicht eindeutig")
    count = torch_directml.device_count()
    names = [torch_directml.device_name(i).rstrip("\x00").strip() for i in range(count)]
    base.check(count>=1 and names[0]=="AMD Radeon RX 6600",
               "DirectML-Gerät 0 ist nicht RX 6600")
    return dict(rows[0],directml_device_count=count,directml_device_names=names)


# Ein persistenter PowerShell-Prozess, je Probe genau ein Get-Counter-Aufruf.
# Alle Instanzen werden gelesen, erst in Python wird nach PID und LUID getrennt.
SAMPLER_PS = r"""
$target = __PID__
$allProcesses = __ALLPROCESSES__
$procSet = Get-Counter -ListSet 'GPU Process Memory'
$total = @($procSet.Paths | Where-Object { $_ -match '\\Total Committed( Usage)?$' })
if ($total.Count -ne 1) { throw 'Total Committed counter not unique' }
$paths = @(
 '\GPU Process Memory(*)\Dedicated Usage',
 '\GPU Process Memory(*)\Shared Usage',
 '\GPU Process Memory(*)\Local Usage',
 '\GPU Process Memory(*)\Non Local Usage',
 $total[0],
 '\GPU Adapter Memory(*)\Dedicated Usage',
 '\GPU Adapter Memory(*)\Shared Usage'
)
if (-not $allProcesses) {
 $paths = @($paths | ForEach-Object {
   if ($_ -match 'GPU Process Memory') {
     $_ -replace '\(\*\)', ('(pid_' + $target + '_*)')
   } else { $_ }
 })
}
while ($true) {
 if ($null -eq (Get-Process -Id $target -ErrorAction SilentlyContinue)) { break }
 $clock = [Diagnostics.Stopwatch]::StartNew()
 $utc = [DateTime]::UtcNow.ToString('o')
 try {
   $set = Get-Counter -Counter $paths -ErrorAction Stop
   $rows = @($set.CounterSamples | ForEach-Object {
     [pscustomobject]@{path=$_.Path; instance=$_.InstanceName;
       value=$_.CookedValue; status=$_.Status}
   })
   $proc = Get-Process -Id $target -ErrorAction SilentlyContinue
   $working = if ($null -ne $proc) { [long]$proc.WorkingSet64 } else { $null }
   $result = [pscustomobject]@{utc=$set.Timestamp.ToUniversalTime().ToString('o'); collection_start_utc=$utc; status='ok'; rows=$rows; working=$working}
 } catch {
   $result = [pscustomobject]@{utc=$utc; status=('fehler:' + $_.Exception.GetType().Name);
       message=$_.Exception.Message; rows=@(); working=$null}
 }
 [Console]::WriteLine(($result | ConvertTo-Json -Depth 6 -Compress))
 $clock.Stop()
 $remaining = 1000 - [int]$clock.ElapsedMilliseconds
 if ($remaining -gt 0) { Start-Sleep -Milliseconds $remaining }
}
"""


class Sampler:
    """Liest die Windows-GPU-Leistungszähler über einen dauerhaften PowerShell-Prozess."""
    def __init__(self, all_processes=False):
        self.rows = []
        self.stderr = []
        self.lock = threading.Lock()
        self.process = subprocess.Popen(
            ps_command(PS_PREFIX + SAMPLER_PS.replace("__PID__", str(os.getpid())).replace("__ALLPROCESSES__", "$true" if all_processes else "$false")),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            encoding="utf-8", errors="replace", bufsize=1)
        self.threads = [threading.Thread(target=self._read, daemon=True),
                        threading.Thread(target=self._err, daemon=True)]
        for t in self.threads:
            t.start()

    def _read(self):
        for line in self.process.stdout:
            try:
                row = json.loads(line)
            except ValueError:
                row = dict(utc=now(), status="fehler:JSON", line=line.rstrip(), rows=[])
            with self.lock:
                self.rows.append(row)

    def _err(self):
        for line in self.process.stderr:
            self.stderr.append(line.rstrip())

    def snapshot(self):
        with self.lock:
            return list(self.rows)

    def first(self):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if self.snapshot():
                return
            if self.process.poll() is not None:
                break
            time.sleep(.1)
        raise Transient("Keine erste Zählerprobe")

    def stop(self):
        premature = self.process.poll() is not None
        if not premature:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        for t in self.threads:
            t.join(timeout=10)
        return premature, self.snapshot(), list(self.stderr)


class Transient(RuntimeError):
    pass


def luid(instance):
    match = LUID_RE.search(instance or "")
    return "_".join(f"0x{int(x, 16):08x}" for x in match.groups()) if match else None


def parse_sample(raw, target_pid):
    """Gruppierung nach LUID und PID; keine Vermischung von Adaptern."""
    own, adapter, per_pid = {}, {}, {}
    if raw.get("status") != "ok":
        return own, adapter, per_pid
    for item in raw["rows"]:
        instance = item.get("instance", "")
        ident = luid(instance)
        if ident is None:
            continue
        path = item["path"].lower()
        field = path.rsplit("\\", 1)[-1]
        # Total Committed Usage / Total Committed werden gleich behandelt.
        if field == "total committed usage":
            field = "total committed"
        value = float(item["value"])
        if item.get("status") not in (0, 1) or not math.isfinite(value) or value < 0:
            continue
        if "\\gpu process memory(" in path and field in PROC_COUNTERS:
            match = PID_RE.match(instance)
            if not match:
                continue
            pid = int(match.group(1))
            group = per_pid.setdefault((pid, ident), {})
            group[field] = group.get(field, 0) + value
            if pid == target_pid:
                own[ident] = group
        elif "\\gpu adapter memory(" in path and field in ADAPTER_COUNTERS:
            group = adapter.setdefault(ident, {})
            group[field] = group.get(field, 0) + value
    return own, adapter, per_pid


def phase_rows(raw, phases, target_pid, ident):
    """Ordnet jede Zählerprobe einer Messphase (P1 bis P5) zu und markiert Phasenübergänge."""
    out = []
    for row in raw:
        t = seconds(row["utc"])
        phase = next((name for name, bounds in phases.items()
                      if seconds(bounds["start"]) <= t < seconds(bounds["end"])), None)
        transition = phase is not None and t - seconds(phases[phase]["start"]) < 1
        own, adapter, _ = parse_sample(row, target_pid)
        o, a = own.get(ident), adapter.get(ident)
        valid = (row["status"] == "ok" and o is not None and a is not None
                 and all(k in o for k in PROC_COUNTERS)
                 and all(k in a for k in ADAPTER_COUNTERS))
        out.append(dict(utc=row["utc"], phase=phase, uebergang=transition,
                        status="ok" if valid else ("keine_instanz" if row["status"] == "ok"
                                                   else row["status"]),
                        eigene_bytes=o, adapter_bytes=a, working_set_bytes=row.get("working"),
                        andere_eigene_luids=sorted(k for k,v in own.items() if k!=ident and any(n>0 for n in v.values()))))
    return out


def eligible(rows, phase, trim=1):
    return [r for r in rows if r["phase"] == phase and r["status"] == "ok" and
            not r["uebergang"]]


def mb(x):
    return float(x) / 1e6


def summarize(rows, phases, latencies):
    """Grundbelegung (P1), Spitze über Grund (P3 und P4) und Kennzahlen eines Blocks."""
    phase_lists = {p: eligible(rows, p) for p in ("P1", "P2", "P3", "P4", "P5")}
    for p in ("P1", "P2", "P4", "P5"):
        if len(phase_lists[p]) < MIN_SAMPLES:
            raise Transient(f"{p}: nur {len(phase_lists[p])} gültige Proben")
    active = [r for r in rows if r["phase"] in ("P1", "P2", "P3", "P4", "P5")
              and not r["uebergang"]]
    if sum(r["status"] != "ok" for r in active) / len(active) > .20:
        raise Transient("Mehr als 20 % Fehlerproben")
    if any(r["status"] == "keine_instanz" for r in active if r["phase"] in ("P2","P3","P4","P5")):
        raise Transient("Eigene Zählerinstanz fehlt in P2–P5")
    p1 = [r for r in phase_lists["P1"] if seconds(r["utc"]) -
          seconds(phases["P1"]["start"]) >= 2]
    base.check(bool(p1), "Keine Grundbelegung nach Trim")
    load, inference, tail = (phase_lists[p] for p in ("P2","P4","P5"))
    peak = phase_lists["P3"] + inference
    result = {}
    for key in PROC_COUNTERS:
        arr = lambda rs: [r["eigene_bytes"][key] for r in rs]
        g = statistics.median(arr(p1))
        loaded = statistics.median(arr(load))
        mx = max(arr(peak))
        result[key] = dict(grund_MB=mb(g), median_geladen_MB=mb(loaded),
            zuwachs_nach_laden_MB=mb(loaded-g), spitze_absolut_MB=mb(mx),
            spitze_ueber_grund_MB=mb(mx-g), median_last_MB=mb(statistics.median(arr(inference))),
            median_nachlauf_MB=mb(statistics.median(arr(tail))))
    adapter_peak = max(r["adapter_bytes"]["dedicated usage"] for r in peak)
    other = {}
    for key in ADAPTER_COUNTERS:
        delta = [r["adapter_bytes"][key]-r["eigene_bytes"][key] for r in peak]
        other[key] = dict(median_MB=mb(statistics.median(delta)), maximum_MB=mb(max(delta)),
                          hinweis="Differenz der Zähler; nur Schätzung, nicht additive Bilanz")
    vals = np.asarray([r["dauer_ns"] for r in latencies], dtype=float)/1e6
    base.check(len(vals)>=10 and np.isfinite(vals).all() and (vals>0).all(), "Latenzdiagnose ungültig")
    q1, med, q3 = np.percentile(vals,[25,50,75])
    return dict(speicher=result, andere_programme_geschaetzt=other,
                adapter_spitze_dediziert_MB=mb(adapter_peak),
                geschaetzter_freier_dedizierter_MB=mb(CAPACITY-adapter_peak),
                proben_je_phase={p:len(v) for p,v in phase_lists.items()},
                diagnose_latenz=dict(median_ms=float(med),iqr_ms=float(q3-q1),n=len(vals),
                                     hinweis="Nur Diagnose; kein Ersatz für Laufzeitmessungen"))


def probe():
    """Vorab-Test der Zähler mit einem 256-MB-Tensor; legt die Phasendauer fest."""
    info = adapter_info()
    device = torch_directml.device()
    tiny = torch.ones(1).to(device)
    tiny.cpu()
    sampler = Sampler(all_processes=True)
    phases = {}
    try:
        sampler.first()
        phases["baseline"] = {"start":now()}
        time.sleep(PHASE_SECONDS)
        phases["baseline"]["end"] = now()
        # 256 MB FP32, Materialisierung und blockierende Kopie.
        allocation = torch.ones(64_000_000, dtype=torch.float32).to(device)
        allocation.cpu()
        phases["allocation"] = {"start":now()}
        time.sleep(5)
        phases["allocation"]["end"] = now()
    finally:
        premature, raw, stderr = sampler.stop()
    base.check(not premature, "Zählerprozess vorzeitig beendet")
    by_phase = {}
    for p, bounds in phases.items():
        by_phase[p] = [r for r in raw if seconds(bounds["start"])+1 <= seconds(r["utc"]) <
                       seconds(bounds["end"]) and r["status"]=="ok"]
    def averages(rs):
        d = collections.defaultdict(list)
        for r in rs:
            own, _, _ = parse_sample(r, os.getpid())
            for ident, values in own.items():
                if "dedicated usage" in values:
                    d[ident].append(values["dedicated usage"])
        return {k:statistics.median(v) for k,v in d.items()}
    a, b = averages(by_phase["baseline"]), averages(by_phase["allocation"])
    delta = {k:v-a.get(k,0) for k,v in b.items()}
    matches = [k for k,v in delta.items() if v>=200_000_000]
    base.check(len(matches)==1, "Prüftensor: LUID nicht eindeutig")
    ident = matches[0]
    base.check(b[ident] == max(b.values()) and sum(v==b[ident] for v in b.values())==1,
               "Prüftensor-LUID ist nicht eindeutig stärkste eigene dedizierte Belegung")
    classified = phase_rows(raw, phases, os.getpid(), ident)
    count = len(eligible(classified,"baseline"))
    base.check(count>=MIN_SAMPLES, "Auch mit 15 s weniger als acht verwendbare Proben")
    own, adapter, processes = parse_sample(by_phase["baseline"][-1],os.getpid())
    # Nur Prozessnamen, keine Befehlszeilen oder Benutzerinformationen.
    names = ps_json("Get-Process | Select-Object Id,ProcessName | ConvertTo-Json -Compress")
    name_map = {int(r["Id"]):r["ProcessName"] for r in names}
    other = [dict(pid=pid,name=name_map.get(pid,"unbekannt"),dediziert_MB=mb(v.get("dedicated usage",0)))
             for (pid,key),v in processes.items() if key==ident and v.get("dedicated usage",0)>50e6]
    payload = dict(adapter=info, luid=ident, pid=os.getpid(), probe_delta_bytes=delta,
                   verwendbare_proben=count, phasendauer_s=PHASE_SECONDS,
                   phasen=phases, rohproben=raw, klassifiziert=classified,
                   stderr=stderr, prozesse_ueber_50_MB=other, adapter_baseline_bytes=adapter.get(ident))
    save(OUT/"zaehlerprobe.json",payload)


def check_plan(full=False):
    p=read(PLAN)
    base.check(p["fingerprint"]==fingerprint(), "Skript/Lader/Statik verändert")
    base.check(p["zaehlerprobe_sha256"]==base.sha(OUT/"zaehlerprobe.json"),"Zählerprobe verändert")
    base.check(p["energieschema"]==power(), "Energieschema verändert")
    base.check(p["pakete"]==packages(), "Paketversion geändert")
    base.check(p["eingaben"]==base.inputs_snapshot(), "Eingaben verändert")
    if full:
        base.check(p["pilot_sha256"]==tree_hash(PILOT), "Pilot verändert")
        base.check(p["laufzeit_sha256"]==tree_hash(MAIN), "Laufzeitmessung verändert")
    return p


def prepare():
    base.check(not OUT.exists(), "Speicherordner existiert; nicht überschreiben")
    scheme=power()
    expected_adapter=adapter_info()  # K5: vor dem Anlegen des Ordners.
    fp=fingerprint()
    before=base.inputs_snapshot()
    static=read(STATIC)
    base.check(static["t2_form"]=="explizit" and static["eingaben_sha256_vor"]==before
               and static["eingaben_sha256_nach"]==before, "Statik nicht wie Hauptmessung")
    pilot=tree_hash(PILOT); main=tree_hash(MAIN)
    runtime_files=list((MAIN/"bloecke").glob("*.json"))
    base.check(len(runtime_files)==112 and all(read(f)["status"]=="completed" for f in runtime_files), "112 gültige Laufzeitblöcke fehlen")
    OUT.mkdir()
    for path in (BLOCKS,ARCHIVE,LOGS):
        path.mkdir()
    child=subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"--probe"],
                         cwd=ROOT, capture_output=True, text=True, errors="replace")
    save(LOGS/(stamp()+"_probe.json"),dict(returncode=child.returncode,
                                         stdout=child.stdout,stderr=child.stderr))
    base.check(child.returncode==0, "Zählertest fehlgeschlagen: Aufrufprotokoll lesen")
    q=read(OUT/"zaehlerprobe.json")
    base.check(q["adapter"]==expected_adapter,"Adapter zwischen Vorbereitung und Zählertest verändert")
    base.check(fp==fingerprint() and pilot==tree_hash(PILOT) and main==tree_hash(MAIN)
               and before==base.inputs_snapshot(), "Eingaben bei Vorbereitung verändert")
    save(PLAN,dict(erstellt_utc=now(),fingerprint=fp,eingaben=before,pilot_sha256=pilot,
        laufzeit_sha256=main,energieschema=scheme,pakete=packages(),adapter=q["adapter"],
        luid=q["luid"],phasendauer_s=q["phasendauer_s"],minimum_proben=MIN_SAMPLES,
        schwellen=THRESHOLDS,zaehlerprobe_sha256=base.sha(OUT/"zaehlerprobe.json"),
        prozesse_ueber_50_MB=q["prozesse_ueber_50_MB"],adapter_baseline_bytes=q["adapter_baseline_bytes"],
        systembedingungen=dict(browser_discord_schliessen_vorgabe=True,
          laufzeit_andere_programme_nicht_systematisch_protokolliert=True,
          speicher_powershell_zusaetzliche_last=True,temperatur_takt_nicht_erfasst=True,
          phasendauer_fest_15_s=True,worker_nur_eigener_prozess_und_adapter=True,
          asynchrone_diagnose=False,stdout_stderr_je_worker=True)))
    print("VORBEREITUNG OK: LUID",q["luid"],"| Phasendauer",q["phasendauer_s"],"s",flush=True)


def names(job):
    model,var,batch,run=job
    return f"dml_{model}_{var}_b{batch}_d{run}"


def worker(job,attempt):
    """Misst einen Speicherblock in einem frischen Prozess."""
    model,var,batch,run=job
    p=check_plan(full=True)
    duration=p["phasendauer_s"]
    file=BLOCKS/(names(job)+".json")
    base.check(not file.exists(),"Messblock besteht")
    marker=read(attempt_marker(job,attempt))
    base.check(marker["job"]==list(job) and marker["versuch"]==attempt
               and marker["plan_sha256"]==base.sha(PLAN)
               and not archive_path(job,attempt).exists(),"Worker-Versuch nicht ordnungsgemäß reserviert")
    out=dict(status="running",modell=model,variante=var,batch=batch,durchgang=run,
             versuch=attempt,pid=os.getpid(),start_utc=now(),**p["fingerprint"],
             plan_sha256=base.sha(PLAN),checkpoint_sha256=base.SHA[model],
             energieschema=p["energieschema"],pakete=packages(),luid=p["luid"])
    before=base.inputs_snapshot()
    torch.set_num_threads(8);torch.set_num_interop_threads(1)
    sampler=None; phases={}; latencies=[]; plaus={}; digest=None; warnings_list=[]; caught=[]
    def begin(name):
        phases[name]={"start":now()}
    def end(name):
        phases[name]["end"]=now()
        try:
            plaus[name]=str(torch_directml.gpu_memory(0,1))
        except Exception as exc:
            plaus[name]={"fehlerart":type(exc).__name__}
    try:
        base.check(adapter_info()==p["adapter"], "Adapter-/Treiberkonfiguration verändert")
        sampler=Sampler();sampler.first()
        with base.no_training(),torch.no_grad(),warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            device=torch_directml.device()
            torch.ones(1).to(device).cpu()
            out["geraet_name"]=torch_directml.device_name(0).rstrip("\x00").strip()
            begin("P1");time.sleep(duration);end("P1")
            # Modelltransfer, Prüfinferenz und State-Hash vor der P2-Ruhephase.
            m=base.load_model(model,var,"explizit")
            digest=base.state_sha(m)
            base.check(digest==read(STATIC)["modelle"][model+"_"+var]["state_sha256"],"Modellzustand falsch")
            x=base.synthetic(batch)
            ref=m(x).cpu()
            m.to(device)
            base.check(base.state_sha(m)==digest,"Gewichte auf GPU verändert")
            x=x.to(device)
            y=m(x).cpu()
            delta=base.max_delta(ref,y)
            out["cpu_dml_max_delta"]=delta
            base.check(delta<=1e-3,"CPU/DML-Äquivalenz verletzt")
            del ref,y
            begin("P2");time.sleep(duration);end("P2")
            begin("P3");t0=time.monotonic();n=0
            while n<10 or time.monotonic()-t0<2:
                y=m(x).cpu();n+=1
                base.check(torch.isfinite(y).all(),"Nichtendliche Ausgabe")
            end("P3")
            begin("P4");t0=time.monotonic()
            while len(latencies)<10 or time.monotonic()-t0<duration:
                utc=now();t=time.perf_counter_ns()
                y=m(x).cpu()
                ns=time.perf_counter_ns()-t
                latencies.append(dict(utc=utc,dauer_ns=ns))
                base.check(torch.isfinite(y).all(),"Nichtendliche Ausgabe")
            end("P4")
            begin("P5");time.sleep(duration);end("P5")
            base.check(base.state_sha(m)==digest,"Gewichtszustand am Ende falsch")
            m.cpu()
            base.check(base.state_sha(m)==digest,"Gewichtszustand nach CPU-Transfer falsch")
            out.update(state_sha256_vor=digest,state_sha256_nach=base.state_sha(m))
            warnings_list=[str(w.message) for w in caught]
            base.check(not base.rejected_warnings(caught),"CPU-Rückfall")
        out["peak_working_set_bytes"]=ps_json(
            f"(Get-Process -Id {os.getpid()}).PeakWorkingSet64 | ConvertTo-Json -Compress")
        out["status"]="completed"
    except Transient as exc:
        out.update(status="invalid_voruebergehend",grund=str(exc))
    except Exception as exc:
        msg=str(exc).lower()
        status="not_measurable" if any(k in msg for k in
            ("out of memory","e_outofmemory","0x8007000e")) else "integritaetsfehler"
        out.update(status=status,grund=str(exc),fehlerart=type(exc).__name__)
        traceback.print_exc()
    finally:
        warnings_list=[str(w.message) for w in caught]
        if base.rejected_warnings(caught):
            out.update(status="integritaetsfehler",grund="CPU-Rückfall")
        if sampler is not None:
            premature,raw,stderr=sampler.stop()
            out.update(rohproben=raw,zaehler_stderr=stderr,zaehler_vorzeitig_beendet=premature)
            if out["status"]=="completed" and premature:
                out.update(status="invalid_voruebergehend",grund="Zähler vorzeitig beendet")
        else:
            raw=[]
        out.update(phasen=phases,diagnose_latenzen=latencies,gpu_memory_plausibilitaet=plaus,
                   warnungen=warnings_list,ende_utc=now())
    try:
        if out["status"]=="completed":
            rows=phase_rows(raw,phases,os.getpid(),p["luid"])
            out["klassifizierte_proben"]=rows
            base.check(not any(r["andere_eigene_luids"] for r in rows if r["phase"] in ("P2","P3","P4","P5")),
                       "Andere GPU-LUID im eigenen Prozess")
            out.update(summarize(rows,phases,latencies))
            times=sorted(seconds(r["utc"]) for r in raw)
            out["mittlere_abtastrate_hz"]=(len(times)-1)/(times[-1]-times[0]) if len(times)>1 and times[-1]>times[0] else None
            out["zusatzaufwand_geschaetzt_MB"]=out["speicher"]["dedicated usage"]["zuwachs_nach_laden_MB"] - sum(v.numel()*v.element_size() for v in m.parameters())/1e6
    except Transient as exc:
        out.update(status="invalid_voruebergehend",grund=str(exc))
    except Exception as exc:
        out.update(status="integritaetsfehler",grund=str(exc))
    try:
        check_plan(full=True)
        base.check(before==base.inputs_snapshot(),"Eingaben verändert")
        out["eingaben_unveraendert"]=True
    except Exception as exc:
        out.update(status="integritaetsfehler",grund=str(exc),eingaben_unveraendert=False)
    save(file,out)
    print(file.stem,out["status"],out.get("grund",""),flush=True)
    return 2 if out["status"]=="integritaetsfehler" else 0


def jobs():
    for run in (1,2):
        vs=VARIANTS if run==1 else VARIANTS[::-1]
        bs=BATCHES if run==1 else BATCHES[::-1]
        for model,var in vs:
            for batch in bs:
                yield model,var,batch,run


def archive_path(job,attempt):
    return ARCHIVE/(names(job)+f"_v{attempt}.json")


def verify_result(r,p):
    base.check(all(r.get(k)==v for k,v in p["fingerprint"].items())
               and r["plan_sha256"]==base.sha(PLAN) and r["eingaben_unveraendert"],
               "Blockfingerabdruck stimmt nicht")


def attempt_marker(job, attempt):
    return LOGS/(names(job)+f"_v{attempt}_gestartet.json")


def status(job,p,archive=False):
    f=BLOCKS/(names(job)+".json")
    if f.exists():
        r=read(f);verify_result(r,p)
        if r["status"]=="invalid_voruebergehend":
            if not archive:
                return "invalid_voruebergehend" if r["versuch"]==1 else "nicht_gemessen"
            target=archive_path(job,r["versuch"])
            base.check(not target.exists(),"Archivkonflikt")
            f.rename(target)
        else:
            return r["status"]
    # Ein gestarteter Versuch ohne Ergebnis/Archiv ist unbekannt, kein
    # automatisch wiederholbarer Messfehler. Auch nach Neustart gesperrt.
    if attempt_marker(job,2).exists() and not archive_path(job,2).exists():
        return "integritaetsfehler"
    if attempt_marker(job,1).exists() and not archive_path(job,1).exists():
        return "integritaetsfehler"
    if archive_path(job,2).exists():
        verify_result(read(archive_path(job,2)),p)
        return "nicht_gemessen"
    if archive_path(job,1).exists():
        verify_result(read(archive_path(job,1)),p)
        return "invalid_voruebergehend"
    return "offen"


def wait_old_instance(pid):
    query = r"""
$pidText = '__PID__'
$r = Get-Counter -Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction Stop
$present = @($r.CounterSamples | Where-Object {$_.InstanceName -match ('^pid_' + $pidText + '_')}).Count
[pscustomobject]@{process=($null -ne (Get-Process -Id ([int]$pidText) -ErrorAction SilentlyContinue));instances=$present} | ConvertTo-Json -Compress
"""
    deadline=time.monotonic()+30
    while True:
        state=ps_json(query.replace("__PID__",str(pid)))
        if not state["process"] and state["instances"]==0:
            return
        base.check(time.monotonic()<deadline,"Voriger GPU-Prozess/Zähler noch vorhanden")
        time.sleep(2)

def launch(job,attempt):
    model,var,batch,run=job
    cmd=[sys.executable,"-B",str(Path(__file__).resolve()),"--worker",
         "--model",model,"--variant",var,"--batch",str(batch),"--run",str(run),
         "--attempt",str(attempt)]
    start=now()
    save(attempt_marker(job,attempt),dict(start_utc=start,job=list(job),
        versuch=attempt,plan_sha256=base.sha(PLAN)))
    child=subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True,errors="replace")
    save(LOGS/(stamp()+"_"+names(job)+f"_v{attempt}.json"),
         dict(start_utc=start,ende_utc=now(),returncode=child.returncode,
              stdout=child.stdout,stderr=child.stderr))
    print(child.stdout,end="",flush=True)
    base.check(child.returncode==0, "Worker fehlgeschlagen – Integritätsprüfung / Protokoll")
    f=BLOCKS/(names(job)+".json")
    base.check(f.is_file(),"Worker-Datei fehlt")
    wait_old_instance(read(f)["pid"])


def run_all():
    """Führt alle 56 Speicherblöcke nacheinander aus."""
    p=check_plan(full=True)
    start=now()
    try:
        for i,j in enumerate(jobs(),1):
            st=status(j,p,archive=True)
            print(f"Block {i}/56: {names(j)} | {st}",flush=True)
            if st=="offen":
                launch(j,1);status(j,p,archive=True);time.sleep(10)
            else:
                base.check(st in ("completed","not_measurable","invalid_voruebergehend","nicht_gemessen"),
                           "Ungültiger Block")
        for j in jobs():
            if status(j,p)=="invalid_voruebergehend":
                launch(j,2);status(j,p,archive=True);time.sleep(10)
        check_plan(full=True)
        statuses={names(j):status(j,p) for j in jobs()}
        base.check(not any(v in ("offen","invalid_voruebergehend") for v in statuses.values()),
                   "Offene Blöcke")
        save(OUT/"protokoll.json",dict(start_utc=start,ende_utc=now(),status="abgeschlossen",
             bloecke=statuses,anzahl=dict(collections.Counter(statuses.values())),
             archivdateien={x.name:base.sha(x) for x in sorted(ARCHIVE.glob("*.json"))},
             aufrufprotokolle=sorted(x.name for x in LOGS.glob("*.json")),
             pilot_und_laufzeit_unveraendert=True))
        print("SPEICHERMESSUNG ABGESCHLOSSEN",dict(collections.Counter(statuses.values())),flush=True)
    except BaseException as exc:
        save(LOGS/(stamp()+"_abbruch.json"),dict(start_utc=start,ende_utc=now(),
                                               fehler=type(exc).__name__,grund=str(exc)))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    for mode in ("prepare","all","status","probe","worker"):
        modes.add_argument("--"+mode,action="store_true")
    parser.add_argument("--model",choices=tuple(base.SHA))
    parser.add_argument("--variant")
    parser.add_argument("--batch",type=int,choices=BATCHES)
    parser.add_argument("--run",type=int,choices=(1,2))
    parser.add_argument("--attempt",type=int,choices=(1,2),default=1)
    args=parser.parse_args()
    base.check(Path.cwd().resolve()==ROOT.resolve(),"Im Projekt-Hauptordner starten")
    if args.prepare:
        # Nur den in diesem Aufruf neu angelegten Ordner archivieren.
        existed = OUT.exists()
        try:
            prepare()
        except BaseException as exc:
            if not existed and OUT.exists():
                save(OUT/("vorbereitung_abbruch_"+stamp()+".json"),
                     dict(utc=now(),fehler=type(exc).__name__,grund=str(exc)))
                target = OUT.with_name(OUT.name+"_fehlversuch_"+stamp())
                OUT.rename(target)
                print("Gescheiterte Vorbereitung archiviert:",target,flush=True)
            raise
    elif args.probe:probe()
    elif args.worker:
        base.check((args.model,args.variant) in VARIANTS and args.batch and args.run,"Ungültiger Worker")
        raise SystemExit(worker((args.model,args.variant,args.batch,args.run),args.attempt))
    elif args.status:
        p=check_plan(full=True)
        print(dict(collections.Counter(status(j,p) for j in jobs())))
    else:
        base.check(not (OUT/"protokoll.json").exists(),"Messung bereits abgeschlossen")
        run_all()


if __name__=="__main__":
    main()
