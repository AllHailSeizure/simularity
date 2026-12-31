"""Frozen official 2017 M87* polarimetric UVFITS products.

EHT Data Product 2023-D01-01, DOI 10.25739/q46m-m857, ODC PDDL.
The mirror revision and individual bytes were checked against upstream Git
objects before any independent polarization measurements were opened.
Alternative calibration stages and bands share their session's role and
must NOT be counted as independent observations.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from simularity.instruments.eht.catalog import SESSION_ROLES

RELEASE = "2023-D01-01"
REVISION = "b71399714fdfe13579c741075d757b4ce65fd3d1"
DOI = "10.25739/q46m-m857"
LICENSE_URL = "https://opendatacommons.org/licenses/pddl/1-0/"
Stage = Literal["casa", "hops_almarot", "hops_selfcal"]
Role = Literal["train", "validation", "heldout"]
# Native FITS codes -1, -2, -3, -4, in that exact order.
CORRELATIONS = ("RR", "LL", "RL", "LR")


@dataclass(frozen=True)
class PolarimetricProduct:
    session: str
    band: str
    stage: Stage
    path: str
    bytes: int
    sha256: str
    frequency_hz: float
    group_count: int
    date_obs: str

    @property
    def role(self) -> Role:
        return SESSION_ROLES[(2017, self.session)]

    @property
    def url(self) -> str:
        return (f"https://raw.githubusercontent.com/eventhorizontelescope/"
                f"{RELEASE}/{REVISION}/{quote(self.path, safe='/')}")

    @property
    def intrinsic_v_assumed_zero(self) -> bool:
        """CASA relative R/L gain calibration assumes zero intrinsic V."""
        return self.stage == "casa"

    @property
    def self_calibrated_to_i(self) -> bool:
        return self.stage == "hops_selfcal"

    @property
    def leakage_calibration(self) -> str:
        return {"casa": "reported-paper-vii", "hops_almarot": "none",
                "hops_selfcal": "zero-baseline-partial"}[self.stage]

    def verified_bytes(self, directory: str | Path) -> bytes:
        """Read once, verify size and digest of the exact bytes to decode."""
        path = Path(directory) / self.path
        raw = path.read_bytes()
        if len(raw) != self.bytes or hashlib.sha256(raw).hexdigest() != self.sha256:
            raise ValueError(f"{self.path}: frozen polarimetry checksum/size mismatch")
        return raw


PRODUCTS = (
    PolarimetricProduct('095', 'hi', 'casa',
        'casa_data/April05/SR2_M87_2017_095_hi_casa_EVPA_rotation+dcal+ampscale+netcal+10s-avg+RLgain-amp.uvfits',
        527040, 'bb3c00e4beb6005f46ef76973483ebed7fbae3eca9afc3375fc84ea9b9fd5022', 228191789062.5, 5928, '2017-04-05'),
    PolarimetricProduct('095', 'lo', 'casa',
        'casa_data/April05/SR2_M87_2017_095_lo_casa_EVPA_rotation+dcal+ampscale+netcal+10s-avg+RLgain-amp.uvfits',
        521280, '1a20613ca6d5b4a1fa1938932066132ec3e99d09a99addafc4ba94a14e4b60e6', 226191789062.5, 5859, '2017-04-05'),
    PolarimetricProduct('096', 'hi', 'casa',
        'casa_data/April06/SR2_M87_2017_096_hi_casa_EVPA_rotation+dcal+ampscale+netcal+10s-avg+RLgain-amp.uvfits',
        812160, '508446a506de0eb54e051417b00a9bd9efe603023a7b61297c0d0643d411ae60', 228191789062.5, 9307, '2017-04-06'),
    PolarimetricProduct('096', 'lo', 'casa',
        'casa_data/April06/SR2_M87_2017_096_lo_casa_EVPA_rotation+dcal+ampscale+netcal+10s-avg+RLgain-amp.uvfits',
        774720, 'e89eea7d42a61d90a797660c0282da2713b57667b693563b567e785028e209e8', 226191789062.5, 8877, '2017-04-06'),
    PolarimetricProduct('100', 'hi', 'casa',
        'casa_data/April10/SR2_M87_2017_100_hi_casa_EVPA_rotation+dcal+ampscale+netcal+10s-avg+RLgain-amp.uvfits',
        256320, '7e5dcb16ba9584a3614a87ba6347baa758120e2bddbf62b4bbd20c4ee1dc6d96', 228191789062.5, 2689, '2017-04-10'),
    PolarimetricProduct('100', 'lo', 'casa',
        'casa_data/April10/SR2_M87_2017_100_lo_casa_EVPA_rotation+dcal+ampscale+netcal+10s-avg+RLgain-amp.uvfits',
        236160, '9d368785dd319f7490ed603f8521c78290d57c27e82532e8495ecdc105efe2ad', 226191789062.5, 2437, '2017-04-10'),
    PolarimetricProduct('101', 'hi', 'casa',
        'casa_data/April11/SR2_M87_2017_101_hi_casa_EVPA_rotation+dcal+ampscale+netcal+10s-avg+RLgain-amp.uvfits',
        711360, '7bc1d6e32a20b50464ef6e065e6a4930ee54fb553b6c123805dc62827c5efc3a', 228191789062.5, 8112, '2017-04-11'),
    PolarimetricProduct('101', 'lo', 'casa',
        'casa_data/April11/SR2_M87_2017_101_lo_casa_EVPA_rotation+dcal+ampscale+netcal+10s-avg+RLgain-amp.uvfits',
        688320, '66d484195999d98e5bd6bd76495914c69f4b7e9783c539d641144eff36c94f9b', 226191789062.5, 7834, '2017-04-11'),
    PolarimetricProduct('095', 'hi', 'hops_almarot',
        'hops_data/April05/SR2_M87_2017_095_hi_hops_ALMArot.uvfits',
        573120, '26aaff4ec83d6a4bba76c984625acb1ce6756d71d77653961c05679139dc9527', 229070703125.0, 6458, '2017-04-05'),
    PolarimetricProduct('095', 'hi', 'hops_selfcal',
        'hops_data/April05/SR2_M87_2017_095_hi_hops_zbl-dtcal+selfcal.uvfits',
        423360, '74717b9cb77f3d6c152ee5688c8187b99d077edf3edd21db337425b83520ac2a', 229070703125.0, 4688, '2017-04-05'),
    PolarimetricProduct('095', 'lo', 'hops_almarot',
        'hops_data/April05/SR2_M87_2017_095_lo_hops_ALMArot.uvfits',
        573120, 'fa2646cf92e0647e493b5d879c0c27704cba055b06090b13d201eca472f7fab6', 227070703125.0, 6453, '2017-04-05'),
    PolarimetricProduct('095', 'lo', 'hops_selfcal',
        'hops_data/April05/SR2_M87_2017_095_lo_hops_zbl-dtcal+selfcal.uvfits',
        423360, 'a749309931dbaa506b7a1575e1eef49af97b3ea62ded1fa717efadbaa2fdd5b4', 227070703125.0, 4688, '2017-04-05'),
    PolarimetricProduct('096', 'hi', 'hops_almarot',
        'hops_data/April06/SR2_M87_2017_096_hi_hops_ALMArot.uvfits',
        792000, 'c0313dc7dfc3041e64e3e8aad6ac3fcd7cc2b3408505da54a6179758b682906d', 229070703125.0, 9085, '2017-04-06'),
    PolarimetricProduct('096', 'hi', 'hops_selfcal',
        'hops_data/April06/SR2_M87_2017_096_hi_hops_zbl-dtcal+selfcal.uvfits',
        607680, 'ca4ee45a108e4e3aff758e4ddcb32dd5e97440d3796841db3d872fbd9bbd361c', 229070703125.0, 6871, '2017-04-06'),
    PolarimetricProduct('096', 'lo', 'hops_almarot',
        'hops_data/April06/SR2_M87_2017_096_lo_hops_ALMArot.uvfits',
        757440, 'c5711720e0a5a8549eaeb7cc3ecf59fae201c676735c6cee121ac4604a45c3f4', 227070703125.0, 8646, '2017-04-06'),
    PolarimetricProduct('096', 'lo', 'hops_selfcal',
        'hops_data/April06/SR2_M87_2017_096_lo_hops_zbl-dtcal+selfcal.uvfits',
        578880, '2376a3300ce49e458efc3f4403d98dce62cdd9b045f982f0ed73efd199ef6947', 227070703125.0, 6515, '2017-04-06'),
    PolarimetricProduct('100', 'hi', 'hops_almarot',
        'hops_data/April10/SR2_M87_2017_100_hi_hops_ALMArot.uvfits',
        250560, '4ff8316173899f30c2b4df8c6e38a7531d0cd58f387163bae443b305ef6f20da', 229070703125.0, 2610, '2017-04-10'),
    PolarimetricProduct('100', 'hi', 'hops_selfcal',
        'hops_data/April10/SR2_M87_2017_100_hi_hops_zbl-dtcal+selfcal.uvfits',
        198720, 'bbb67e7c6bd526e7c72baefee8470f25a0af6a15798fbebac0e3eed9fa7f11a6', 229070703125.0, 2010, '2017-04-10'),
    PolarimetricProduct('100', 'lo', 'hops_almarot',
        'hops_data/April10/SR2_M87_2017_100_lo_hops_ALMArot.uvfits',
        230400, '1d4390ea67db8ecb2ac660159229e8831a40781013611870d18ab343904f5dfc', 227070703125.0, 2367, '2017-04-10'),
    PolarimetricProduct('100', 'lo', 'hops_selfcal',
        'hops_data/April10/SR2_M87_2017_100_lo_hops_zbl-dtcal+selfcal.uvfits',
        181440, '1987e2e25ed47b90dbc13a2216a131e25fbc5b6a2a807d009e81dc579f766937', 227070703125.0, 1814, '2017-04-10'),
    PolarimetricProduct('101', 'hi', 'hops_almarot',
        'hops_data/April11/SR2_M87_2017_101_hi_hops_ALMArot.uvfits',
        708480, '184c203e275b0abd13ef8112148cec60d4304c7d841ba051de8d088cbf64b842', 229070703125.0, 8059, '2017-04-11'),
    PolarimetricProduct('101', 'hi', 'hops_selfcal',
        'hops_data/April11/SR2_M87_2017_101_hi_hops_zbl-dtcal+selfcal.uvfits',
        564480, '4c336c5c8e051ec4434f66aebb1bf1f3e8d3e16bd90988a42f52c9d30c3dbfdf', 229070703125.0, 6352, '2017-04-11'),
    PolarimetricProduct('101', 'lo', 'hops_almarot',
        'hops_data/April11/SR2_M87_2017_101_lo_hops_ALMArot.uvfits',
        656640, 'cdfb0dff2da40ecb7914160c80446d7584b1708e44cccd3fe30b25447c1324fd', 227070703125.0, 7448, '2017-04-11'),
    PolarimetricProduct('101', 'lo', 'hops_selfcal',
        'hops_data/April11/SR2_M87_2017_101_lo_hops_zbl-dtcal+selfcal.uvfits',
        524160, '5cf936dce926b5b13a0f39065096da1f836ab52ca95fdfffef581057029e8d5b', 227070703125.0, 5877, '2017-04-11'),
)


def products(*, role: Role, stage: Stage | None = None,
             band: str | None = None) -> tuple[PolarimetricProduct, ...]:
    """Require a whole-session role; select stages explicitly for analysis."""
    if role not in ("train", "validation", "heldout"):
        raise ValueError("unknown polarimetry observation role")
    if stage is not None and stage not in ("casa", "hops_almarot", "hops_selfcal"):
        raise ValueError("unknown polarimetry calibration stage")
    if band is not None and band not in ("hi", "lo"):
        raise ValueError("unknown polarimetry band")
    return tuple(p for p in PRODUCTS if p.role == role
                 and (stage is None or p.stage == stage)
                 and (band is None or p.band == band))
