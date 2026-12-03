"""RT4 freeze check of the runner (runner/rt4_check.py) and the RT4 runner settings, written before that code.

Before meshing and again before SU2 starts, every RT4 case is compared with plan/RT2_FREEZE.json of the private repo (copy in
freeze/, SHA-256 pinned): run identity, parameters, design values, mesh options, the SU2 config the runner writes, the
convergence rule, runner limits, MPI settings, SU2 version, vendored source files, and the meshed-surface and mesh SHA-256.
A mismatch stops the case (status stopped_freeze_mismatch); nothing is corrected. No gmsh or SU2 needed."""
import copy
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runner"))

import rt4_check as rc  # noqa: E402

ENV = {"OMPI_MCA_pml": "ob1", "OMPI_MCA_btl": "self,sm", "OMPI_MCA_osc": "^ucx"}


def _fake_prefix(root, pins, override=None):
    meta = Path(root) / "conda-meta"
    meta.mkdir(parents=True, exist_ok=True)
    for name, (ver, build) in {**pins, **(override or {})}.items():
        (meta / f"{name}-{ver}-{build}.json").write_text(json.dumps(dict(name=name, version=ver, build=build)))
    return str(root)


_PREFIX = Path(__file__).resolve().parent / "_rt4_fake_prefix"
ENV["CONDA_PREFIX"] = _fake_prefix(_PREFIX, rc.pinned_builds())
SU2 = 'SU2 v8.5.0 "Harrier", The Open-Source CFD Code'


def _cases(role=None):
    out = []
    for p in sorted((ROOT / "cases").glob("rt4_*/case.json")):
        c = json.loads(p.read_text())
        if role is None or c["rt4"]["role"] in role:
            out.append(c)
    return out


@pytest.fixture(scope="module")
def runs():
    cs = _cases(("primary", "sensitivity"))
    assert len(cs) == 68
    return cs


def _mismatch_keys(case, **kw):
    kw.setdefault("env", ENV)
    kw.setdefault("su2_version", SU2)
    with pytest.raises(rc.FreezeMismatch) as e:
        rc.check_inputs(case, **kw)
    return {m["check"] for m in e.value.mismatches}


def test_freeze_copy_is_the_frozen_file():
    assert hashlib.sha256((ROOT / "freeze" / "RT2_FREEZE.json").read_bytes()).hexdigest() == rc.FREEZE_SHA256
    assert rc.FREEZE_SHA256 == "e7cf637609ab60dc52c69d260352cb25cf50207083ef66d9c12196096385f3d5"


def test_every_rt4_run_passes(runs):
    fz = json.loads((ROOT / "freeze" / "RT2_FREEZE.json").read_text())
    assert sorted(c["name"] for c in runs) == sorted(r["case"] for r in fz["rt4_runs"])
    for c in runs:
        rec = rc.check_inputs(c, env=ENV, su2_version=SU2)
        assert rec["ok"] is True and all(rec["checks"].values()), c["name"]


def test_polar_cases_pass_if_present():
    for c in _cases(("polar",)):
        rec = rc.check_inputs(c, env=ENV, su2_version=SU2)
        assert rec["ok"] is True, c["name"]


@pytest.mark.parametrize("mutate,key", [
    (lambda c: c["design"]["params"].__setitem__(5, float(np.nextafter(c["design"]["params"][5], 1.0))), "params_sha256"),
    (lambda c: c["mesh"]["edge_refine"].__setitem__("h0", 0.002), "mesh_options"),
    (lambda c: c["mesh"].__setitem__("round_decimals", 11), "mesh_options"),
    (lambda c: c["convergence"].__setitem__("cd_change_max", 1e-5), "convergence"),
    (lambda c: c["flow"]["fixed_cl"].__setitem__("dcl_dalpha", 0.11), "solver_config"),
    (lambda c: c["flow"]["fixed_cl"].__setitem__("target_cl", 0.5), "design"),
    (lambda c: c.__setitem__("config_overrides", {"CFL_NUMBER": 10.0}), "solver_config"),
    (lambda c: c["design"].__setitem__("aoa_deg", 3.0), "design"),
    (lambda c: c["design"].__setitem__("ref_area", 2.0), "design"),
    (lambda c: c["design"].__setitem__("mach", 0.8), "design"),
    (lambda c: c.__setitem__("name", c["name"] + "x"), "run"),
    (lambda c: c["rt4"].__setitem__("h0", 0.002), "run"),
    (lambda c: c["rt4"].__setitem__("freeze_sha256", "0" * 64), "freeze_sha256"),
    (lambda c: c["rt4"]["expected"].__setitem__("surface_meshed_sha256", "0" * 64), "surface"),
])
def test_mismatch_stops(runs, mutate, key):
    c = copy.deepcopy(runs[0])
    mutate(c)
    assert key in _mismatch_keys(c)


def test_environment_and_version_checked(runs, tmp_path):
    c = runs[0]
    assert "mpi_env" in _mismatch_keys(c, env={})
    assert "environment" in _mismatch_keys(c, env={k: v for k, v in ENV.items() if k != "CONDA_PREFIX"})
    other = _fake_prefix(tmp_path / "p", rc.pinned_builds(), override={"gmsh": ("4.15.2", "hc0d6055_13")})
    assert "environment" in _mismatch_keys(c, env=dict(ENV, CONDA_PREFIX=other))
    assert set(rc.pinned_builds()) >= {"gmsh", "python-gmsh", "su2", "openmpi", "numpy", "scipy", "python"}
    assert "su2_version" in _mismatch_keys(c, su2_version="SU2 v8.4.0")


def test_tampered_freeze_or_sources(runs, tmp_path):
    c = runs[0]
    fz = json.loads((ROOT / "freeze" / "RT2_FREEZE.json").read_text())
    fz["solver"]["convergence"]["residual_drop_orders"] = 4
    p = tmp_path / "RT2_FREEZE.json"
    p.write_text(json.dumps(fz, indent=1) + "\n")
    assert "freeze_file" in _mismatch_keys(c, freeze_path=p)
    root = tmp_path / "root"
    for rel in ("runner/conflow/cfd.py", "runner/conflow/geometry.py", "configs/spec.yaml"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, root / rel)
    assert rc.check_inputs(c, env=ENV, su2_version=SU2, source_root=root)["ok"] is True
    with open(root / "runner/conflow/cfd.py", "a") as f:
        f.write("\n# changed\n")
    assert "sources" in _mismatch_keys(c, source_root=root)


def _prep(c, mesh_sha="f" * 64, surf=None):
    s = surf or c["rt4"]["expected"]["surface_meshed_sha256"]
    return dict(kind="design", mesh_file="mesh.su2", surface_sha256=dict(builder="b" * 64, meshed=s), mesh_sha256=mesh_sha,
                flow=dict(mach=c["design"]["mach"], aoa=c["design"]["aoa_deg"], ref_area=c["design"]["ref_area"]))


def test_check_prepared(runs):
    ref = [c for c in runs if "mesh_sha256" in c["rt4"]["expected"]]
    other = [c for c in runs if "mesh_sha256" not in c["rt4"]["expected"]]
    assert len(ref) == 6
    c = ref[0]
    assert rc.check_prepared(c, _prep(c, mesh_sha=c["rt4"]["expected"]["mesh_sha256"]))["ok"] is True
    with pytest.raises(rc.FreezeMismatch) as e:
        rc.check_prepared(c, _prep(c))
    assert {m["check"] for m in e.value.mismatches} == {"mesh_sha256"}
    rec = rc.check_prepared(other[0], _prep(other[0]))
    assert rec["ok"] is True and rec["mesh_sha256_recorded"] == "f" * 64
    with pytest.raises(rc.FreezeMismatch) as e:
        rc.check_prepared(other[0], _prep(other[0], surf="1" * 64))
    assert "surface" in {m["check"] for m in e.value.mismatches}
    bad = _prep(other[0])
    bad["flow"]["aoa"] = 1.0
    with pytest.raises(rc.FreezeMismatch) as e:
        rc.check_prepared(other[0], bad)
    assert "solver_config" in {m["check"] for m in e.value.mismatches}


def test_run_case_stops_before_meshing(runs, tmp_path, monkeypatch):
    import run_case
    c = copy.deepcopy(runs[0])
    c["design"]["params"][0] += 1.0
    (tmp_path / "cases" / c["name"]).mkdir(parents=True)
    (tmp_path / "cases" / c["name"] / "case.json").write_text(json.dumps(c))
    monkeypatch.setattr(run_case, "ROOT", tmp_path)
    monkeypatch.setattr(run_case, "su2_version", lambda: SU2)
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)

    def _no_prepare(*a, **k):
        raise AssertionError("prepare_case must not run after a freeze mismatch")
    monkeypatch.setattr(run_case.cfd, "prepare_case", _no_prepare)
    monkeypatch.setattr(sys, "argv", ["run_case.py", "--case", c["name"], "--work", str(tmp_path / "w"),
                                      "--out", str(tmp_path / "o"), "--job-start", "0"])
    assert run_case.main() == 0
    st = json.loads((tmp_path / "o" / "status.json").read_text())
    assert st["status"] == "stopped_freeze_mismatch"
    assert "params_sha256" in {m["check"] for m in st["freeze_mismatch"]}


def test_run_case_records_passed_checks(runs, tmp_path, monkeypatch):
    import run_case
    c = next(x for x in runs if "mesh_sha256" in x["rt4"]["expected"])
    (tmp_path / "cases" / c["name"]).mkdir(parents=True)
    (tmp_path / "cases" / c["name"] / "case.json").write_text(json.dumps(c))
    monkeypatch.setattr(run_case, "ROOT", tmp_path)
    monkeypatch.setattr(run_case, "su2_version", lambda: SU2)
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(run_case.cfd, "prepare_case",
                        lambda case, work, log=print: _prep(case, mesh_sha=case["rt4"]["expected"]["mesh_sha256"]))
    seen = {}

    def _fake_segments(work, cfg, cmd, seg, cap, deadline, log=print, rule=None):
        seen["cfg"] = cfg
        return dict(status="converged", segments=[], n_iter=0, convergence={})
    monkeypatch.setattr(run_case.cfd, "run_segments", _fake_segments)
    monkeypatch.setattr(sys, "argv", ["run_case.py", "--case", c["name"], "--work", str(tmp_path / "w"),
                                      "--out", str(tmp_path / "o"), "--job-start", "0"])
    assert run_case.main() == 0
    st = json.loads((tmp_path / "o" / "status.json").read_text())
    assert st["status"] == "converged"
    assert st["rt4_check"]["inputs"]["ok"] is True and st["rt4_check"]["prepared"]["ok"] is True
    assert seen["cfg"]["TARGET_CL"] == c["flow"]["fixed_cl"]["target_cl"]


def test_su2_workflow_limits_parallel_jobs():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "su2.yml").read_text())
    for j in ("seg1", "seg2", "seg3", "seg4"):
        assert wf["jobs"][j]["strategy"]["max-parallel"] == 8


def test_environment_pinned_to_rt2_versions():
    env = yaml.safe_load((ROOT / "env" / "su2-env.yml").read_text())
    deps = set(env["dependencies"])
    for pin in ("python=3.11.18=h5f976f7_0_cpython", "su2=8.5.0=py311h97eaa5e_0", "gmsh=4.15.2=h09a0abf_11",
                "python-gmsh=4.15.2=pyh694c41f_11", "numpy=2.4.6=py311h2e04523_0", "scipy=1.17.1=py311hbe70eeb_1",
                "openmpi=5.0.11=hee33aa4_0"):   # exact RT2 builds (private repo configs/rt4.yaml entry 2)
        assert pin in deps, pin
