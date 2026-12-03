#!/usr/bin/env python3
"""RT4 freeze check: compare one RT4 case with the design freeze before it is meshed and before SU2 starts.

The freeze is plan/RT2_FREEZE.json of the private repo (copy in freeze/, SHA-256 pinned below; amendment 1). Two steps:
  check_inputs(case)          before meshing: freeze file and its block hashes, run identity (case name, design, level),
                              installed conda builds = the exact build pins of env/su2-env.yml (RT4 entry 2, 4 Dec 2026),
                              parameters (SHA-256 of the 38 float64 values), design values (Mach, target CL, reference area,
                              initial AoA), mesh options of the level, the SU2 config the runner will write (frozen Euler
                              template + fixed-CL keys), the convergence rule, runner limits, MPI variables, SU2 version,
                              SHA-256 of the vendored cfd.py / geometry.py / spec.yaml, and the SHA-256 of the built surface
                              rounded as for meshing (expected value in the case, computed from the frozen parameters)
  check_prepared(case, prep)  after meshing, before SU2: the meshed-surface SHA-256 recorded by prepare_case, the mesh SHA-256
                              where the case carries an expected value (wings RT2 meshed with the same options; otherwise it is
                              recorded), and the SU2 config built from the prepared record
Any mismatch raises FreezeMismatch with every failed check listed; run_case.py then stops the case with status
"stopped_freeze_mismatch". Nothing is corrected or re-derived to make a case pass.
Case roles: primary and sensitivity (a freeze rt4_runs entry, fixed CL) and polar (configs/rt4.yaml polar check of the
private repo: a frozen design at a frozen level, fixed AoA, frozen convergence rule without the CL target).
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FREEZE_PATH = ROOT / "freeze" / "RT2_FREEZE.json"
FREEZE_SHA256 = "e7cf637609ab60dc52c69d260352cb25cf50207083ef66d9c12196096385f3d5"
ENV_FILE = ROOT / "env" / "su2-env.yml"
SOURCES = {"src/conflow/cfd.py": "runner/conflow/cfd.py", "src/conflow/geometry.py": "runner/conflow/geometry.py",
           "configs/spec.yaml": "configs/spec.yaml"}
PER_DESIGN_KEYS = ("MACH_NUMBER", "AOA", "REF_AREA")
FIXED_CL_ROLES = ("primary", "sensitivity")


class FreezeMismatch(Exception):
    def __init__(self, mismatches, checks):
        self.mismatches = mismatches
        self.checks = checks
        super().__init__("; ".join(f"{m['check']}: {m['detail']}" for m in mismatches))


def sha256_bytes(b) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical_json(obj) -> str:               # = conflow.rt2.canonical_json of the private repo
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def settings_sha256(obj) -> str:
    return sha256_bytes(canonical_json(obj).encode())


def param_sha256(p) -> str:                    # = conflow.rt2.param_sha256 (float64 bytes)
    return sha256_bytes(np.asarray(p, np.float64).tobytes())


def _plain(obj):
    return json.loads(json.dumps(obj))         # tuples -> lists, as stored in the freeze


def level_tag(h0) -> str:
    return f"h{h0 * 1e5:04.0f}"


class _Rec:
    def __init__(self):
        self.checks, self.mismatches = {}, []

    def check(self, name, ok, detail=""):
        ok = bool(ok)
        self.checks[name] = self.checks.get(name, True) and ok
        if not ok:
            self.mismatches.append(dict(check=name, detail=detail))

    def result(self, **extra):
        if self.mismatches:
            raise FreezeMismatch(self.mismatches, self.checks)
        return dict(ok=True, checks=self.checks, **extra)


def pinned_builds(env_file=ENV_FILE) -> dict:
    """name -> (version, build) for every dependency of the runner env file pinned with an exact build string."""
    import yaml
    out = {}
    for dep in yaml.safe_load(Path(env_file).read_text())["dependencies"]:
        parts = str(dep).split("=")
        if len(parts) == 3:
            out[parts[0]] = (parts[1], parts[2])
    return out


def installed_builds(conda_prefix) -> dict:
    """name -> (version, build) from <prefix>/conda-meta/*.json (what micromamba installed)."""
    out = {}
    for p in sorted(Path(conda_prefix).glob("conda-meta/*.json")):
        m = json.loads(p.read_text())
        if "name" in m:
            out[m["name"]] = (m.get("version"), m.get("build"))
    return out


def load_freeze(path=FREEZE_PATH):
    raw = Path(path).read_bytes()
    return raw, json.loads(raw)


def expected_config(case, fz, design) -> dict:
    sv = fz["solver"]
    exp = dict(sv["euler_template"])
    exp.update(MACH_NUMBER=design["mach"], REF_AREA=design["ref_area"],
               AOA=design["aoa_initial_deg"] if case["rt4"]["role"] in FIXED_CL_ROLES else case["design"]["aoa_deg"])
    if case["rt4"]["role"] in FIXED_CL_ROLES:
        exp.update(sv["fixed_cl"]["config_keys"])
        exp["TARGET_CL"] = design["cl_target"]
    return _plain(exp)


def _config_from(case, prep_flow):
    from conflow import cfd
    return _plain(cfd.case_config(case, dict(mesh_file="mesh.su2", flow=prep_flow)))


def check_inputs(case, freeze_path=FREEZE_PATH, source_root=ROOT, env=None, su2_version="") -> dict:
    from conflow import cfd, geometry
    from conflow.spec import load_spec
    env = os.environ if env is None else env
    r = _Rec()
    rt = case.get("rt4") or {}
    raw, fz = load_freeze(freeze_path)
    h = sha256_bytes(raw)
    r.check("freeze_file", h == FREEZE_SHA256, f"freeze SHA-256 {h} != {FREEZE_SHA256}")
    hs = fz["hashes"]
    for block in ("mesh", "solver", "rt4_runs"):
        got = settings_sha256(fz[block])
        r.check("freeze_file", got == hs[block], f"freeze block {block} hash {got} != {hs[block]}")
    got = settings_sha256([{k: d[k] for k in ("case_base", "params_sha256", "mach", "cl_target", "ref_area")}
                           for d in fz["designs"]])
    r.check("freeze_file", got == hs["designs"], f"freeze designs hash {got} != {hs['designs']}")
    r.check("freeze_sha256", rt.get("freeze_sha256") == FREEZE_SHA256, f"case pins {rt.get('freeze_sha256')}")

    role = rt.get("role")
    designs = {d["case_base"]: d for d in fz["designs"]}
    d = designs.get(rt.get("design"))
    r.check("run", d is not None, f"design {rt.get('design')!r} not in the freeze")
    if role in FIXED_CL_ROLES:
        runs = {x["case"]: x for x in fz["rt4_runs"]}
        run = runs.get(case.get("name"))
        r.check("run", run is not None and run["design"] == rt.get("design") and run["h0"] == rt.get("h0")
                and run["role"] == role, f"{case.get('name')} / {rt.get('design')} / h0 {rt.get('h0')} / {role} is not a "
                                         "freeze rt4_runs entry")
    elif role == "polar":
        r.check("run", rt.get("h0") in fz["mesh"]["rule"]["sizes_root_chords"]["edge_h0"],
                f"polar level h0 {rt.get('h0')} is not a frozen level")
        r.check("run", "mesh_sha256" in rt.get("expected", {}), "polar case without the expected mesh SHA-256")
    else:
        r.check("run", False, f"unknown RT4 role {role!r}")
    if d is None:
        return r.result()

    ds = case["design"]
    p = np.asarray(ds["params"], np.float64)
    ph = param_sha256(p)
    r.check("params_sha256", ph == d["params_sha256"] == ds.get("params_sha256"),
            f"parameters {ph}, case {ds.get('params_sha256')}, freeze {d['params_sha256']}")
    r.check("design", ds["mach"] == d["mach"], f"Mach {ds['mach']} != {d['mach']}")
    r.check("design", ds["ref_area"] == d["ref_area"], f"reference area {ds['ref_area']} != {d['ref_area']}")
    r.check("design", ds.get("source_case") == d["case_base"], f"source_case {ds.get('source_case')} != {d['case_base']}")
    fc = case["flow"].get("fixed_cl")
    if role in FIXED_CL_ROLES:
        r.check("design", ds["aoa_deg"] == d["aoa_initial_deg"], f"initial AoA {ds['aoa_deg']} != {d['aoa_initial_deg']}")
        r.check("design", fc is not None and fc.get("target_cl") == d["cl_target"],
                f"target CL {None if fc is None else fc.get('target_cl')} != {d['cl_target']}")
    else:
        r.check("solver_config", fc is None, "polar case with fixed-CL settings")

    tag = level_tag(rt["h0"])
    mo = fz["mesh"]["case_mesh_options"].get(tag)
    r.check("mesh_options", mo is not None and _plain(case["mesh"]) == _plain(mo), f"{case['mesh']} != freeze {tag} {mo}")

    conv = dict(fz["solver"]["convergence"])
    if role == "polar":
        conv.pop("cl_target_tol")
    r.check("convergence", _plain(case.get("convergence")) == _plain(conv), f"{case.get('convergence')} != {conv}")

    exp = expected_config(case, fz, d)
    got = _config_from(case, dict(mach=ds["mach"], aoa=ds["aoa_deg"], ref_area=ds["ref_area"]))
    diff = sorted(k for k in set(exp) | set(got) if exp.get(k) != got.get(k))
    r.check("solver_config", not diff, "keys differ from the frozen template: " + ", ".join(
        f"{k} {got.get(k)!r} vs {exp.get(k)!r}" for k in diff))

    spec = load_spec()
    r.check("runner_limits", _plain(spec["cfd"]["runner"]) == _plain(fz["solver"]["runner"]),
            f"{spec['cfd']['runner']} != {fz['solver']['runner']}")
    bad_env = {k: env.get(k) for k, v in fz["solver"]["mpi_env"].items() if env.get(k) != v}
    r.check("mpi_env", not bad_env, f"{bad_env} != {fz['solver']['mpi_env']}")
    r.check("su2_version", f"v{fz['solver']['su2_version']}" in str(su2_version),
            f"{su2_version!r} is not SU2 {fz['solver']['su2_version']}")
    pins = pinned_builds()
    prefix = env.get("CONDA_PREFIX")
    inst = installed_builds(prefix) if prefix else {}
    bad = {k: dict(pinned=list(v), installed=list(inst[k]) if k in inst else None) for k, v in pins.items() if inst.get(k) != v}
    r.check("environment", bool(pins) and not bad, f"conda environment {prefix!r} differs from the exact pins: {bad}")
    for frozen, local in SOURCES.items():
        sh = sha256_bytes((Path(source_root) / local).read_bytes())
        r.check("sources", sh == fz["source_files"][frozen], f"{local} {sh} != freeze {frozen} {fz['source_files'][frozen]}")

    dec = case["mesh"].get("round_decimals")
    sh = cfd.array_sha256(cfd.round_surface(geometry.build_surface(p), dec)) if dec is not None else None
    want = rt.get("expected", {}).get("surface_meshed_sha256")
    r.check("surface", sh is not None and sh == want, f"meshed surface {sh} != expected {want}")
    return r.result(freeze_sha256=h, params_sha256=ph, surface_meshed_sha256=sh, level=tag)


def check_prepared(case, prep) -> dict:
    r = _Rec()
    rt = case["rt4"]
    want = rt["expected"]["surface_meshed_sha256"]
    got = (prep.get("surface_sha256") or {}).get("meshed")
    r.check("surface", got == want, f"prepare_case meshed surface {got} != expected {want}")
    mesh = prep.get("mesh_sha256")
    if "mesh_sha256" in rt["expected"]:
        r.check("mesh_sha256", mesh == rt["expected"]["mesh_sha256"], f"mesh {mesh} != expected {rt['expected']['mesh_sha256']}")
    else:
        r.check("mesh_sha256", isinstance(mesh, str) and len(mesh) == 64, f"no mesh SHA-256 recorded ({mesh!r})")
    ds = case["design"]
    a = _config_from(case, dict(mach=ds["mach"], aoa=ds["aoa_deg"], ref_area=ds["ref_area"]))
    b = _config_from(case, prep.get("flow", {}))
    diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
    r.check("solver_config", not diff and prep.get("mesh_file") == "mesh.su2",
            f"config from the prepared record differs in {diff} (mesh file {prep.get('mesh_file')})")
    return r.result(mesh_sha256_recorded=mesh, mesh_sha256_expected=rt["expected"].get("mesh_sha256"))
