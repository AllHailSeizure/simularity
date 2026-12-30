"""Portable native SKIRT9 dusty-disk experiment authoring (no execution)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from .grite import F, _keys, json_bytes, read_json_bytes

SKIRT_REVISION = "8ec05300808d8242800d19f4529cea75cc007ae5"
SKIRT_CORE = 8
CORE_SHA256 = "f277a45eceb21de9a64aa4b6ef1a6c56ed7153e114a18cba6b4e4884e6290975"
NATIVE_NAME = "galaxy.ski"
META_NAME = "skirt-experiment.json"
FITS_NAME = "galaxy_observer_total.fits"
SED_NAME = "galaxy_observer_sed.dat"

FIELDS = (
    F("packets", None, "photon packets", integer=True, minimum=1000, maximum=100_000_000),
    F("seed", 24017, integer=True, minimum=1),
    F("temperature", 5000.0, "K", minimum=3000, maximum=12000),
    F("luminosity", 1e10, "Lsun/micron at 0.55 micron", strictly_positive=True),
    F("stellar_scale_length", 2500.0, "pc", strictly_positive=True),
    F("stellar_scale_height", 300.0, "pc", strictly_positive=True),
    F("dust_scale_length", 3000.0, "pc", strictly_positive=True),
    F("dust_scale_height", 150.0, "pc", strictly_positive=True),
    F("outer_radius", 15000.0, "pc", strictly_positive=True),
    F("outer_height", 2400.0, "pc", strictly_positive=True),
    F("dust_tau", 0.5, "vertical extinction at 0.55 micron", minimum=0, maximum=3),
    F("radial_cells", None, integer=True, minimum=8, maximum=512),
    F("vertical_cells", None, integer=True, minimum=8, maximum=512),
    F("distance", 10.0, "Mpc", strictly_positive=True),
    F("inclination", 75.0, "deg", minimum=0, maximum=90),
    F("fov_x", 40000.0, "pc", strictly_positive=True),
    F("fov_y", 40000.0, "pc", strictly_positive=True),
    F("pixels_x", None, integer=True, minimum=2, maximum=2048),
    F("pixels_y", None, integer=True, minimum=2, maximum=2048),
    F("wavelength_min", 0.3, "micron", minimum=0.2, maximum=2.0),
    F("wavelength_max", 2.5, "micron", minimum=0.4, maximum=3.0),
    F("wavelength_count", None, integer=True, minimum=2, maximum=128),
)


def defaults():
    return {f.name: f.default for f in FIELDS}


def validate_parameters(params):
    _keys(params, [f.name for f in FIELDS])
    p = {f.name: f.check(params[f.name]) for f in FIELDS}
    if any(p["outer_radius"] <= p[k] for k in ("stellar_scale_length", "dust_scale_length")):
        raise ValueError("outer_radius must exceed both radial scale lengths")
    if any(p["outer_height"] <= p[k] for k in ("stellar_scale_height", "dust_scale_height")):
        raise ValueError("outer_height must exceed both vertical scale heights")
    if p["wavelength_min"] >= p["wavelength_max"]:
        raise ValueError("wavelength range must be strictly increasing")
    ratio = (p["wavelength_max"] / p["wavelength_min"]) ** (0.5 / (p["wavelength_count"] - 1))
    if p["wavelength_min"] / ratio < 0.09 or p["wavelength_max"] * ratio > 5:
        raise ValueError("spectral bin edges must lie in the primary source wavelength band")
    if max(p["fov_x"], p["fov_y"], 2 * p["outer_radius"], 2 * p["outer_height"]) > 0.01 * p["distance"] * 1e6:
        raise ValueError("this distant, local-universe adapter requires small angular extent")
    if p["pixels_x"] * p["pixels_y"] * p["wavelength_count"] > 16_000_000:
        raise ValueError("spectral cube exceeds 16 million samples")
    return p


def _number(value, unit=""):
    return f"{value:.16g}" + (f" {unit}" if unit else "")


def _item(parent, property_name, base_type, concrete_type, **attributes):
    wrapper = ET.SubElement(parent, property_name, {"type": base_type})
    return ET.SubElement(wrapper, concrete_type, {k: str(v) for k, v in attributes.items()})


def native_xml(params):
    """Create independently authored XML using documented public SKIRT properties.

    The model is an optical/near-IR extinction-only disk. Dust scattering and
    absorption are simulated externally; no secondary thermal emission is claimed.
    """
    p = validate_parameters(params)

    def v(name, unit=""):
        return _number(p[name], unit)

    root = ET.Element("skirt-simulation-hierarchy", {
        "type": "MonteCarloSimulation", "format": "9", "producer": "Simularity"
    })
    mode = "ExtinctionOnly" if p["dust_tau"] else "NoMedium"
    sim = ET.SubElement(root, "MonteCarloSimulation", {
        "userLevel": "Basic", "simulationMode": mode,
        "iteratePrimaryEmission": "false", "iterateSecondaryEmission": "false",
        "numPackets": str(p["packets"]),
    })
    _item(sim, "random", "Random", "Random", seed=p["seed"])
    _item(sim, "units", "Units", "ExtragalacticUnits", wavelengthOutputStyle="Wavelength", fluxOutputStyle="Wavelength")
    _item(sim, "cosmology", "Cosmology", "LocalUniverseCosmology")
    sources = _item(sim, "sourceSystem", "SourceSystem", "SourceSystem",
                    minWavelength="0.09 micron", maxWavelength="5 micron",
                    wavelengths="0.55 micron", sourceBias="0.5")
    source = _item(sources, "sources", "Source", "GeometricSource",
                   velocityMagnitude="0 km/s", sourceWeight="1", wavelengthBias="0.5")
    _item(source, "geometry", "Geometry", "ExpDiskGeometry",
          scaleLength=v("stellar_scale_length", "pc"), scaleHeight=v("stellar_scale_height", "pc"),
          minRadius="0 pc", maxRadius=v("outer_radius", "pc"), maxZ=v("outer_height", "pc"))
    _item(source, "sed", "SED", "BlackBodySED", temperature=v("temperature", "K"))
    _item(source, "normalization", "LuminosityNormalization", "SpecificLuminosityNormalization",
          wavelength="0.55 micron", unitStyle="wavelengthmonluminosity", specificLuminosity=v("luminosity", "Lsun/micron"))
    _item(source, "wavelengthBiasDistribution", "WavelengthDistribution", "LogWavelengthDistribution",
          minWavelength="0.09 micron", maxWavelength="5 micron")
    if p["dust_tau"]:
        medium_system = _item(sim, "mediumSystem", "MediumSystem", "MediumSystem")
        _item(medium_system, "photonPacketOptions", "PhotonPacketOptions", "PhotonPacketOptions",
              explicitAbsorption="false", forceScattering="true", minWeightReduction="1e4",
              minScattEvents="0", pathLengthBias="0.5")
        _item(medium_system, "radiationFieldOptions", "RadiationFieldOptions", "RadiationFieldOptions",
              storeRadiationField="false")
        medium = _item(medium_system, "media", "Medium", "GeometricMedium",
                       velocityMagnitude="0 km/s", magneticFieldStrength="0 uG")
        _item(medium, "geometry", "Geometry", "ExpDiskGeometry",
              scaleLength=v("dust_scale_length", "pc"), scaleHeight=v("dust_scale_height", "pc"),
              minRadius="0 pc", maxRadius=v("outer_radius", "pc"), maxZ=v("outer_height", "pc"))
        _item(medium, "materialMix", "MaterialMix", "ThemisDustMix",
              numSilicateSizes="10", numHydrocarbonSizes="10")
        _item(medium, "normalization", "MaterialNormalization", "OpticalDepthMaterialNormalization",
              axis="Z", wavelength="0.55 micron", opticalDepth=v("dust_tau"))
        _item(medium_system, "samplingOptions", "SamplingOptions", "SamplingOptions",
              numDensitySamples="100", numPropertySamples="1", aggregateVelocity="Average")
        grid = _item(medium_system, "grid", "SpatialGrid", "Cylinder2DSpatialGrid",
                     minRadius="0 pc", maxRadius=v("outer_radius", "pc"),
                     minZ=_number(-p["outer_height"], "pc"), maxZ=v("outer_height", "pc"))
        _item(grid, "meshRadial", "Mesh", "LinMesh", numBins=p["radial_cells"])
        _item(grid, "meshZ", "Mesh", "LinMesh", numBins=p["vertical_cells"])
    instrument = _item(sim, "instrumentSystem", "InstrumentSystem", "InstrumentSystem")
    _item(instrument, "defaultWavelengthGrid", "WavelengthGrid", "LogWavelengthGrid",
          minWavelength=v("wavelength_min", "micron"), maxWavelength=v("wavelength_max", "micron"),
          numWavelengths=p["wavelength_count"])
    _item(instrument, "instruments", "Instrument", "FullInstrument",
          instrumentName="observer", distance=v("distance", "Mpc"), inclination=v("inclination", "deg"),
          azimuth="0 deg", roll="0 deg", fieldOfViewX=v("fov_x", "pc"), numPixelsX=p["pixels_x"],
          centerX="0 pc", fieldOfViewY=v("fov_y", "pc"), numPixelsY=p["pixels_y"], centerY="0 pc",
          recordComponents="false", numScatteringLevels="0", recordPolarization="false", recordStatistics="false")
    ET.SubElement(_item(sim, "probeSystem", "ProbeSystem", "ProbeSystem"), "probes", {"type": "Probe"})
    ET.indent(root, space="    ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


def make_draft(params):
    _keys(params, [f.name for f in FIELDS])
    return {"schema_version": 1, "adapter": "SKIRT", "parameters": dict(params)}


def read_draft(path):
    doc = read_json_bytes(Path(path).read_bytes())
    _keys(doc, ("schema_version", "adapter", "parameters"))
    if type(doc["schema_version"]) is not int or doc["schema_version"] != 1 or doc["adapter"] != "SKIRT":
        raise ValueError("unsupported SKIRT draft")
    return make_draft(doc["parameters"])


def export_experiment(params, directory):
    """Write deterministic native SKIRT XML and a separate observatory manifest."""
    p = validate_parameters(params)
    payload = native_xml(p)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)
    path = root / NATIVE_NAME
    path.write_bytes(payload)
    (root / META_NAME).write_bytes(json_bytes({
        "schema_version": 1, "engine": "SKIRT", "engine_revision": SKIRT_REVISION,
        "core_resources": SKIRT_CORE, "expected_core_sha256": CORE_SHA256, "run_path": NATIVE_NAME,
        "sha256": hashlib.sha256(payload).hexdigest(), "parameters": p,
    }))
    return path


def load_experiment(path):
    """Verify authored manifest and exactly the native bytes it describes."""
    path = Path(path)
    doc = read_json_bytes(path.read_bytes())
    _keys(doc, ("schema_version", "engine", "engine_revision", "core_resources", "expected_core_sha256", "run_path", "sha256", "parameters"))
    if (
        type(doc["schema_version"]) is not int or doc["schema_version"] != 1
        or doc["engine"] != "SKIRT" or doc["engine_revision"] != SKIRT_REVISION
        or type(doc["core_resources"]) is not int or doc["core_resources"] != SKIRT_CORE
        or doc["expected_core_sha256"] != CORE_SHA256
        or doc["run_path"] != NATIVE_NAME
    ):
        raise ValueError("unsupported SKIRT experiment manifest")
    run = path.parent / NATIVE_NAME
    if run.is_symlink() or not run.is_file() or run.stat().st_size > 65536:
        raise ValueError("invalid portable .ski asset")
    native = run.read_bytes()
    if native != native_xml(doc["parameters"]) or hashlib.sha256(native).hexdigest() != doc["sha256"]:
        raise ValueError("native SKIRT input does not match manifest")
    return doc
