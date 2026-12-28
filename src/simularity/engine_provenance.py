"""Record the actual application and compiled solver, not a guessed source pin."""

from simularity.bl.geodesic.render_identity import package_version, source_commit


def application_provenance(backend):
    record = {"package": "simularity", "version": package_version(), "commit": source_commit()}
    if backend in ("cpp", "native"):
        from simularity.ks.backend import native_engine_provenance
        from simularity.ks.render import _native_engine_identity
        record["grite"] = native_engine_provenance()
        record["native"] = _native_engine_identity()
    return record
