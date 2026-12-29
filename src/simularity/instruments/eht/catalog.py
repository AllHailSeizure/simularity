"""Frozen real-observation data contract for the M87* fitting experiment.

Both releases license the data under ODC-PDDL 1.0. Raw files remain in
gitignored data/. No fit or held-out score was examined when defining
these partitions. Session 101 is training because its prior baseline
was already examined. All bands/pipelines of a session share its role;
secondary bands/pipelines are sensitivity checks, not independent data.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from simularity.instruments.eht.data import VisibilityTable, read_visibility_csv
from simularity.instruments.eht.provenance import sha256_file

Role = Literal["train", "validation", "heldout", "external"]
LICENSE_URL = "https://opendatacommons.org/licenses/pddl/1-0/"
RELEASES = {
    2017: ("2019-D01-01", "27ae76aacb9067a83388395c3826012b97aac371"),
    2018: ("2024-D01-01", "fda41da417419fd9b54505ea3fa70a8cf6fb60ec"),
}
SESSION_ROLES = {
    (2017, "095"): "train",
    (2017, "096"): "validation",
    (2017, "100"): "heldout",
    (2017, "101"): "train",
    (2018, "111"): "external",
    (2018, "112"): "external",
    (2018, "115"): "external",
}


@dataclass(frozen=True)
class ObservationProduct:
    year: int
    session: str
    band: str
    pipeline: str
    filename: str
    sha256: str
    bytes: int
    mjd_anchor: int
    frequency_ghz: float
    row_count: int

    @property
    def release(self) -> str:
        return RELEASES[self.year][0]

    @property
    def revision(self) -> str:
        return RELEASES[self.year][1]

    @property
    def url(self) -> str:
        return (f"https://raw.githubusercontent.com/eventhorizontelescope/"
                f"{self.release}/{self.revision}/csv/{self.filename}")

    @property
    def role(self) -> Role:
        return SESSION_ROLES[(self.year, self.session)]

    @property
    def primary(self) -> bool:
        return self.pipeline == "hops" and self.band in ("lo", "b3")

    def load(self, directory: str | Path) -> VisibilityTable:
        """Check frozen raw bytes and metadata before returning observations."""
        path = Path(directory) / self.filename
        if path.stat().st_size != self.bytes or sha256_file(path) != self.sha256:
            raise ValueError(f"{path}: frozen EHT product checksum/size mismatch")
        table = read_visibility_csv(path, release=self.release, session=self.session)
        if (table.source != "M87" or table.mjd != self.mjd_anchor
                or table.frequency_ghz != self.frequency_ghz
                or len(table) != self.row_count):
            raise ValueError(f"{path}: frozen EHT product header/count mismatch")
        return table


PRODUCTS = (
    ObservationProduct(2017, '095', 'lo', 'hops', 'SR1_M87_2017_095_lo_hops_netcal_StokesI.csv', 'e11231fbb09a29762dbb318a733be329a1dfea2ba2cad4e13a6208766b0134a8', 528479, 57848, 227.0707, 6453),
    ObservationProduct(2017, '095', 'hi', 'hops', 'SR1_M87_2017_095_hi_hops_netcal_StokesI.csv', '1e7c2a63e79b1722dcc5d7fe73d8193309adec20c4e660b0659169ee66c63541', 528840, 57848, 229.0707, 6458),
    ObservationProduct(2017, '096', 'lo', 'hops', 'SR1_M87_2017_096_lo_hops_netcal_StokesI.csv', 'fd4d1b39ab2e561f502d70c93667d67a525aa9ac4af432ceed01669e039911c5', 708585, 57849, 227.0707, 8645),
    ObservationProduct(2017, '096', 'hi', 'hops', 'SR1_M87_2017_096_hi_hops_netcal_StokesI.csv', '769e5ab12c47f3f4ad5da99e7ed44594111717e831c5aa5e4a5c366cfc0bd6b6', 742862, 57849, 229.0707, 9081),
    ObservationProduct(2017, '100', 'lo', 'hops', 'SR1_M87_2017_100_lo_hops_netcal_StokesI.csv', '1dc51e3e31a840ec34de5b5ff4d8a6af0cbb73cd8c6db85e917366ed3ec7924a', 194347, 57853, 227.0707, 2367),
    ObservationProduct(2017, '100', 'hi', 'hops', 'SR1_M87_2017_100_hi_hops_netcal_StokesI.csv', '3e6f034e12212a862632e6242b26335e4b48c68cfa87647632834cd43714a353', 213801, 57853, 229.0707, 2610),
    ObservationProduct(2017, '101', 'lo', 'hops', 'SR1_M87_2017_101_lo_hops_netcal_StokesI.csv', '6411680cdd4a0b6a651b56c8ada9069ae49659935877ff7e03acb9b173a80bb2', 610274, 57854, 227.0707, 7447),
    ObservationProduct(2017, '101', 'hi', 'hops', 'SR1_M87_2017_101_hi_hops_netcal_StokesI.csv', '7710f9a5c830ded0749e4f52ced75438435faf8bfb0b6e11b9e3adec25489b92', 660437, 57854, 229.0707, 8058),
    ObservationProduct(2018, '111', 'b3', 'hops', 'L2V1_M87_2018_111_b3_hops_netcal_10s_StokesI.csv', '79bdbcb5f8124323bff733095e6fa998071b8a5bce4edbbba26f4f83eb652187', 596302, 58228, 227.071, 7317),
    ObservationProduct(2018, '111', 'b3', 'casa', 'L2V1_M87_2018_111_b3_casa_netcal_10s_StokesI.csv', '27d795571ce58e73643007add2ed1e36190a3ddc51301ca1c1a036d81b7fdd2d', 605976, 58228, 227.1, 7427),
    ObservationProduct(2018, '112', 'b3', 'hops', 'L2V1_M87_2018_112_b3_hops_netcal_10s_StokesI.csv', '519f90e02f2a8c085ff3791cc0650d4144cdd642a8512eba5b26aa183465ed58', 119673, 58230, 227.071, 1484),
    ObservationProduct(2018, '112', 'b3', 'casa', 'L2V1_M87_2018_112_b3_casa_netcal_10s_StokesI.csv', 'a896df6c808588a46ad8923b920de727a5c311e0a3c69f94794e6b26d6ffeafa', 72592, 58230, 227.1, 917),
    ObservationProduct(2018, '115', 'b3', 'hops', 'L2V1_M87_2018_115_b3_hops_netcal_10s_StokesI.csv', 'cc0db19ee5110725d52d4dd79e9ce60daaf8a85cce60e8996d5ce50c8920a673', 420583, 58232, 227.071, 5170),
    ObservationProduct(2018, '115', 'b3', 'casa', 'L2V1_M87_2018_115_b3_casa_netcal_10s_StokesI.csv', 'b059ebf5a6329653ca05dc6040db0df33c77da4792aa61fd2f90d11d297794f6', 434151, 58232, 227.1, 5330),
)


def products(*, role: Role, primary_only: bool = True) -> tuple[ObservationProduct, ...]:
    """Explicit role selection avoids inadvertently pooling held-out data."""
    if role not in ("train", "validation", "heldout", "external"):
        raise ValueError(f"unknown observation role {role!r}")
    return tuple(p for p in PRODUCTS if p.role == role and (p.primary or not primary_only))
