"""Verified independent KHARMA v3 model-family ensembles.

These snapshots do NOT replace the exact frozen Prather/ipole SANE
benchmark. They are a separate physical-model comparison library.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

from simularity.transfer.grmhd.coords import native_radius
from simularity.transfer.grmhd.hdf5 import read_dump
from simularity.transfer.grmhd.provenance import sha256_file

DATASET_URL="https://thz.astro.illinois.edu/v3_grmhd.html"
LICENSE="CC BY 4.0"
PAPER_DOI="10.3847/1538-4365/adaea6"


@dataclass(frozen=True)
class Snapshot:
    family: str
    spin_label: str
    index: int
    sha256: str
    time: float
    spin: float
    etag: str
    size: int=151038200
    grid: tuple[int,int,int]=(288,128,128)

    @property
    def name(self):
        return f"torus.out0.{self.index:05d}.h5"

    @property
    def url(self):
        return ("https://thz.astro.illinois.edu/v3_grmhd/"
                f"{self.family}/a{self.spin_label}/288x128x128/{self.name}")

    @property
    def relative_path(self):
        return Path(self.spin_label)/self.family/self.name

    def load(self,directory):
        path=Path(directory)/self.relative_path
        if path.stat().st_size!=self.size or sha256_file(path)!=self.sha256:
            raise ValueError(f"snapshot hash/size mismatch: {path}")
        dump=read_dump(path)
        if ((dump.n1,dump.n2,dump.n3)!=self.grid or dump.coords.system!="fmks"
                or not math.isclose(dump.coords.a,self.spin,rel_tol=0.,abs_tol=1e-10)
                or dump.time is None or not math.isclose(dump.time,self.time,rel_tol=0.,abs_tol=1e-6)
                or not math.isclose(dump.r_out,1000.,rel_tol=1e-6)
                or not math.isclose(native_radius(dump.coords,dump.stopx[0]),1000.,rel_tol=1e-6)):
            raise ValueError(f"snapshot decoded header does not match pinned model: {path}")
        return dump


SNAPSHOTS=(
    Snapshot("MAD","+0.94",5000,"e0b94f018994edd884550cb92d45a9949b3fdeac333af87c2c8c070073df9be7",25000.000153341778,.9375,"900a8f8-6238004a77863"),
    Snapshot("MAD","+0.94",5500,"970c20083689e64addda326d9c6c0c7f143852779a45c0fc471fb6ffaae2fd10",27500.004032062403,.9375,"900a8f8-623809d90e243"),
    Snapshot("MAD","+0.94",6000,"03a20a302515f8cb919a3e42c3443188c329c24b5d2ae5e553725ea295b33636",30000.,.9375,"900a8f8-62381286e3f0e"),
    Snapshot("SANE","+0.94",5000,"7e988494323ef764d69dfc195bf0969a949887e52e51e6b598f9f037d669749f",25000.00114631875,.9375,"900a8f8-623e768c11cb8"),
    Snapshot("SANE","+0.94",5500,"2b3621ad22404fea10aa8e3555e0ad0f478e2c5ab324b80df8dcb4c470879311",27500.000109186407,.9375,"900a8f8-623e7fbe44c4a"),
    Snapshot("SANE","+0.94",6000,"8d4dea39e43b7c0b76ab1163e6de132b3d5a402ca73076cb9cfc725bde80c037",30000.,.9375,"900a8f8-623e8974d4e70"),
    Snapshot("MAD","+0.5",5000,"04b1e6d6c78c2b98b9381efffc68d373e5b5a47f9520325302f9272043ed2481",25000.00060470541,0.5,"900a8f8-6238244484041"),
    Snapshot("MAD","+0.5",5500,"0c9553fe967d7904ea99e1d7ade97d4a3009950a5e1ebdc4067aeaf6c4cf96e4",27500.00577688657,0.5,"900a8f8-623833b8836b4"),
    Snapshot("MAD","+0.5",6000,"5d429c4d23299c3b621d911ded7dc8289a3aaed84ad2d9f86d4bf00a31424e77",30000,0.5,"900a8f8-6238419c5f073"),
    Snapshot("SANE","+0.5",5000,"80c258fbdae757409179b5dfcdb216ad33b9fc6d50866f441b36f08e950dc7ba",25000.00561416241,0.5,"900a8f8-623e47ee2b4ac"),
    Snapshot("SANE","+0.5",5500,"e729f5c7c7073dc1ab09239e9f948be0243ed6b65e03f10f44db512e721ce7ab",27500.004096702098,0.5,"900a8f8-623e4cb86901b"),
    Snapshot("SANE","+0.5",6000,"8e69477097c4cd5d37a36fa535b594b12572240f7146b8df3960c43015ccab8e",30000,0.5,"900a8f8-623e51761fa67"),
)


def ensemble(family,spin_label):
    """Require the complete predeclared start/middle/end time sample."""
    selected=tuple(s for s in SNAPSHOTS if s.family==family and s.spin_label==spin_label)
    if (tuple(s.index for s in selected)!=(5000,5500,6000)
            or len({s.spin for s in selected})!=1 or len({s.sha256 for s in selected})!=3):
        raise ValueError("unknown or incomplete pinned snapshot family")
    return selected
