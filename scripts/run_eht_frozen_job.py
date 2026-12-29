"""Durable, manually dispatched scoring of a pre-frozen observation candidate."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from run_eht_training_job import EXPERIMENTS, _fetch_snapshot


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prepare(artifact, experiment, revision, requirements):
    if experiment not in EXPERIMENTS or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("invalid training artifact identity")
    artifact = Path(artifact)
    manifest = json.loads((artifact / "job-manifest.json").read_text())
    if (manifest["experiment"], manifest["revision"]) != (experiment, revision):
        raise ValueError("training artifact identity mismatch")
    wheels = list((artifact / "wheel").glob("simularity-*.whl"))
    if len(wheels) != 1:
        raise ValueError("exactly one training wheel required")
    wheel = wheels[0]
    checksum = (artifact / "wheel-sha256.txt").read_text().split()
    if len(checksum) != 2 or checksum[0] != sha(wheel) or Path(checksum[1]).name != wheel.name:
        raise ValueError("training wheel checksum mismatch")
    lines = []
    wheel_lines = 0
    for line in (artifact / "runtime-versions.txt").read_text().splitlines():
        if line.startswith("simularity @ file:"):
            if not line.endswith("#sha256=" + checksum[0]):
                raise ValueError("training installation wheel checksum mismatch")
            wheel_lines += 1
        else:
            if not re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!-]+", line):
                raise ValueError("non-pinned dependency in runtime manifest")
            lines.append(line)
    if wheel_lines != 1:
        raise ValueError("expected exactly one installed wheel provenance entry")
    Path(requirements).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def verify_set(candidate, candidate_set, role, final):
    from eht_freeze_contract import verify_envelope, require_prediction_lock

    c = verify_envelope(candidate, "frozen-candidate")
    s = verify_envelope(candidate_set, "candidate-set")
    if (set(s) != {"candidates", "evaluation_policy"}
            or s["candidates"].get(candidate["sha256"]) != c["label"]
            or s["evaluation_policy"] != c["evaluation_policy"]):
        raise ValueError("candidate outside pre-validation locked set")
    require_prediction_lock(candidate, role, final)
    if final is not None:
        f = verify_envelope(final, "final-selection")
        if s["candidates"] != f["candidates"]:
            raise ValueError("final selection differs from pre-validation set")
    return c


def verify_source(c, artifact, manifest, candidate_report=None):
    from simularity.bl.geodesic.render_identity import code_identity
    from simularity.ks.backend import native_engine_provenance
    from validate_eht_frozen import _verify_runtime
    from eht_freeze_contract import freeze_physical, freeze_geometry, freeze_baseline

    if (manifest["native"] != native_engine_provenance()
            or manifest["code_digest"] != code_identity(domains=("transfer", "ks", "instruments"))):
        raise ValueError("installed runtime differs from training artifact")
    kind = c["model_kind"]
    if kind in ("geometry", "baseline"):
        if (manifest["revision"] != c["source_revision"]
                or code_identity(domains=("instruments",)) != c["source_digest"]):
            raise ValueError("locked control runtime mismatch")
        if kind == "geometry":
            if (manifest["experiment"] != "geometry"
                    or c["training_file_sha256"] != sha(artifact / "geometry-fixed.json")):
                raise ValueError("expected fixed-gain geometry training artifact")
            rebuilt = freeze_geometry([artifact / "geometry-fixed.json"], label=c["label"],
                                      source_revision=c["source_revision"], source_digest=c["source_digest"],
                                      notes=c["notes"])
            if rebuilt["payload"] != c:
                raise ValueError("locked geometry trial differs from training artifact")
        elif (manifest["experiment"] != "corrected-baseline"
              or c["fields_sha256"] != sha(artifact / "fields.npz")
              or c["report_sha256"] != sha(artifact / "report.json")):
            raise ValueError("baseline training artifact mismatch")
        else:
            rebuilt = freeze_baseline(artifact / "fields.npz", artifact / "report.json", label=c["label"],
                                      source_revision=c["source_revision"], source_digest=c["source_digest"],
                                      fractional_systematic=c["evaluation_policy"]["fractional_systematic"])
            if rebuilt["payload"] != c:
                raise ValueError("locked baseline differs from training artifact")
    else:
        from simularity.inference import digest
        original_path = artifact / "refine-unity.json"
        original = json.loads(original_path.read_text())
        if candidate_report is None:
            raise ValueError("exact selected resolution report required")
        report = json.loads(Path(candidate_report).read_text())
        if (c["training_file_sha256"] != sha(candidate_report)
                or report["source_refinement_sha256"] != sha(original_path)):
            raise ValueError("selected resolution report provenance mismatch")
        rebuilt = freeze_physical(candidate_report, label=c["label"], trial_index=c["selected_trial_index"],
                                  numerical_qualification=c["numerical_qualification"], notes=c["notes"])
        if rebuilt["payload"] != c:
            raise ValueError("locked candidate differs from selected report trial")
        comparison = report["comparison"]
        ranking = comparison["fine_ranking"]
        if not ranking or comparison["rows"][ranking[0]]["fine"] != c["selected_trial"]:
            raise ValueError("locked candidate is not the best recorded resolution finalist")
        locked = c["training_manifest"]
        if (original["manifest_sha256"] != digest(original["manifest"])
                or original["manifest"]["model"] != locked["model"]
                or original["manifest"]["datasets"] != locked["datasets"]
                or manifest["revision"] != locked["model"]["revision"]
                or c["training_manifest_sha256"] != digest(locked)):
            raise ValueError("physical candidate training identity mismatch")
        params = c["selected_trial"]["parameters"]
        if any(value != 0 for key, value in params.items() if key.startswith("gain_")):
            raise ValueError("primary evaluation requires fixed unity gains")
        _verify_runtime(locked, list(locked["configuration"]["render_configurations"].values()))


def stage_locked_fields(c, candidate_report, role, output):
    """Copy only the exact model/configuration/frequency cache entries.

    A resolution artifact contains all training renders, but a validation
    role may share the same physical observing frequency. Reuse the already
    computed fields, never the training scores or visibility predictions.
    RenderCache.get validates the complete identity and array digests before
    scoring; absent entries are calculated normally at the exact frequency.
    """
    from simularity.inference import ModelIdentity, Parameter, digest
    from simularity.render_cache import RenderCache
    from simularity.instruments.eht.catalog import products
    if candidate_report is None or c["model_kind"] not in ("riaf","grmhd"):
        return {}
    manifest=c["training_manifest"]
    identity=ModelIdentity(**manifest["model"])
    parameters=tuple(Parameter(**p) for p in manifest["parameters"])
    values=c["selected_trial"]["parameters"]
    configurations=manifest["configuration"]["render_configurations"]
    if c["model_kind"]=="riaf":
        bases=[next(iter(configurations.values()))]
    else:
        bases=[configurations[f"{i}:0"] for i in range(len(manifest["configuration"]["snapshots"]))]
    original=Path(candidate_report).parent.parent/"previous"/"cache"
    cache=Path(output)/"cache"
    copied={}
    for product in products(role=role):
        for base in bases:
            config={**base,"frequency_hz":product.frequency_ghz*1e9}
            contract=RenderCache(cache,identity,parameters,config,None)
            key=digest(contract.identity(values))
            source=original/(key+".npz")
            if source.is_file() and key not in copied:
                cache.mkdir(parents=True,exist_ok=True)
                destination=cache/source.name
                if destination.exists():
                    raise FileExistsError(destination)
                shutil.copyfile(source,destination)
                copied[key]=sha(destination)
    return copied


def run(artifact, experiment, revision, output, candidate, candidate_set, role, final, candidate_report=None):
    from eht_freeze_contract import score_receipt
    from simularity.inference import InvalidModelError, write_report
    from validate_eht_frozen import score_locked
    from fetch_eht_fitting import main as fetch

    output = Path(output)
    artifact = Path(artifact)
    c = verify_set(candidate, candidate_set, role, final)
    manifest = prepare(artifact, experiment, revision, output / "requirements-locked.txt")
    verify_source(c, artifact, manifest, candidate_report)
    staged=stage_locked_fields(c,candidate_report,role,output)
    write_report(output/"staged-fields.json",{"source_resolution_sha256":sha(candidate_report) if candidate_report else None,
                                              "copied_sha256":staged})
    # No downloads of unseen data until the pre-validation set, current
    # candidate, final selection (if required), and runtime are verified.
    snapshots = None
    if c["model_kind"] == "grmhd":
        from dataclasses import asdict
        from simularity.inference import canonical_json
        from simularity.transfer.grmhd.ensemble_provenance import ensemble
        opts = c["training_manifest"]["configuration"]
        members = ensemble(opts["family"], opts["spin_label"])
        if canonical_json([asdict(s) for s in members]) != canonical_json(opts["snapshots"]):
            raise ValueError("locked ensemble mismatch")
        snapshots = output / "snapshots"
        for member in members:
            _fetch_snapshot(member, snapshots)
    write_report(output / "candidate.json", candidate)
    write_report(output / "candidate-set.json", candidate_set)
    if final is not None:
        write_report(output / "final.json", final)
    directory = output / "observations"
    fetch(["--role", role, "--directory", str(directory)])
    try:
        result = score_locked(candidate, role=role, final=final, directory=directory,
                              cache=output / "cache", snapshot_directory=snapshots,
                              prediction_path=output / "predictions.npz",
                              baseline_fields=artifact / "fields.npz")
    except InvalidModelError as exc:
        result = score_receipt(candidate, role, [], None, raw_prediction_sha256=None, reason=str(exc))
    except RuntimeError as exc:
        if c["model_kind"] != "grmhd" or str(exc) != "optical-depth cutoff cannot be resolved":
            raise
        result = score_receipt(candidate, role, [], None, raw_prediction_sha256=None,
                               reason="numerical failure: " + str(exc))
    write_report(output / "score.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact", type=Path, required=True)
    p.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--candidate", type=Path)
    p.add_argument("--candidate-set", type=Path)
    p.add_argument("--role", choices=("validation", "heldout", "external"))
    p.add_argument("--final", type=Path)
    p.add_argument("--candidate-report", type=Path)
    a = p.parse_args(argv)
    a.output.mkdir(parents=True, exist_ok=True)
    if a.prepare:
        prepare(a.artifact, a.experiment, a.revision, a.output / "requirements-locked.txt")
    else:
        if not all((a.candidate, a.candidate_set, a.role)):
            p.error("candidate, candidate set and role required")
        result = run(a.artifact, a.experiment, a.revision, a.output,
                     json.loads(a.candidate.read_text(encoding="utf-8")),
                     json.loads(a.candidate_set.read_text(encoding="utf-8")), a.role,
                     json.loads(a.final.read_text(encoding="utf-8")) if a.final else None,
                     a.candidate_report)
        print(result["sha256"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
