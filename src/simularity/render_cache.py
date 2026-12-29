"""Content-addressed cache for explicitly identified physical renders."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable, Mapping

import numpy as np

from simularity.inference import ModelIdentity, Parameter, canonical_json, digest
from dataclasses import asdict


def _array_identity(array):
    array=np.ascontiguousarray(array)
    return {"dtype":array.dtype.str,"shape":list(array.shape),
            "sha256":hashlib.sha256(array.tobytes()).hexdigest()}


def _validate_arrays(arrays):
    result={}
    for name,value in arrays.items():
        array=np.asarray(value)
        if (not isinstance(name,str) or not name or name.startswith("__")
                or not np.issubdtype(array.dtype,np.number) or not array.size
                or not np.all(np.isfinite(array))):
            raise ValueError("render arrays require unique public names and finite numeric values")
        result[name]=np.array(array,copy=True)
    if not result:
        raise ValueError("render must produce at least one numeric array")
    return result


class RenderCache:
    """Only render-role parameters enter the key; all fixed settings matter.

    A caller must include every physical input, numerical setting, frequency,
    seed, snapshot digest and resolution in the identity/configuration.
    A changed native or model revision cannot hit an older cache. Reading a
    mismatching archive fails loudly rather than quietly rerendering it.
    """
    def __init__(self, directory, model: ModelIdentity, parameters: tuple[Parameter,...],
                 configuration: Mapping, renderer: Callable):
        self.directory=Path(directory)
        self.model=model
        self.parameters=tuple(parameters)
        self._configuration_json=canonical_json(configuration)
        if len({p.name for p in self.parameters})!=len(self.parameters):
            raise ValueError("duplicate parameter names")
        self.renderer=renderer

    @property
    def configuration(self):
        return json.loads(self._configuration_json)

    def identity(self,values):
        if set(values)!={p.name for p in self.parameters}:
            raise ValueError("parameter values must exactly match declared names")
        for p in self.parameters: p.encode(values[p.name])
        physical={p.name:float(values[p.name]) for p in self.parameters if p.role=="render"}
        return {"schema":1,"model":asdict(self.model),"render_parameters":physical,
                "parameter_contract":[asdict(p) for p in self.parameters if p.role=="render"],
                "configuration":json.loads(canonical_json(self.configuration))}

    def get(self,values):
        identity=self.identity(values)
        key=digest(identity)
        path=self.directory/(key+".npz")
        self.directory.mkdir(parents=True,exist_ok=True)
        if path.exists():
            with np.load(path,allow_pickle=False) as archive:
                metadata=json.loads(str(archive["__metadata__"].item()))
                arrays=_validate_arrays({name:archive[name] for name in archive.files
                                         if name!="__metadata__"})
            if (metadata.get("identity")!=identity or metadata.get("key")!=key
                    or metadata.get("arrays")!={n:_array_identity(a) for n,a in arrays.items()}):
                raise ValueError(f"cache identity or payload mismatch: {path}")
            return arrays,{"key":key,"hit":True}
        produced=self.renderer(dict(identity["render_parameters"]),
                               json.loads(canonical_json(identity["configuration"])))
        arrays=_validate_arrays(produced)
        metadata={"key":key,"identity":identity,"arrays":{n:_array_identity(a) for n,a in arrays.items()}}
        tmp=None
        try:
            with NamedTemporaryFile(dir=self.directory,suffix=".npz",delete=False) as handle:
                tmp=Path(handle.name)
                np.savez_compressed(handle,__metadata__=np.asarray(canonical_json(metadata)),**arrays)
            os.replace(tmp,path)
        finally:
            if tmp is not None and tmp.exists(): tmp.unlink()
        return arrays,{"key":key,"hit":False}
