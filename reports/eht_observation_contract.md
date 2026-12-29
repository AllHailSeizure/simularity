# Frozen M87* EHT observation contract

This is a pre-fit contract, not a claim of a successful model. The source
files are public ODC-PDDL data from EHT Science Release 1
(2019-D01-01) and the 2018 release (2024-D01-01). Exact revisions,
SHA-256, byte sizes, header MJD/frequency and row counts are pinned in
the catalog. Do not commit the raw files.

## Partitions (whole observing sessions)

- Training: 2017 DOY 095 and 101 (April 5 and 11). The 101 baseline
  was already examined, so it cannot serve as a blind test.
- Validation/model selection: 2017 DOY 096 (April 6).
- Held-out internal prediction: 2017 DOY 100 (April 10).
- External prediction: 2018 DOY 111, 112 and 115 (April 21, 22, 25).
  Session 112 is sparser; retain it and report sessions separately.

Use 2017 low band (227.0707 GHz) and 2018 HOPS b3 (227.071 GHz) as
primary. The 2017 high band and 2018 CASA b3 are sensitivity products,
not independent duplicate observations. Their roles match their
sessions. CASA b3 headers specify 227.1 GHz, not 227.071 GHz.
No held-out objective or fit has been evaluated in defining this split.

The header MJD anchors elapsed UTC hours. Especially for 2018, the
anchor can be the preceding calendar day; DOY 115 anchors MJD 58232
(April 24) and hour 30.59027767 is April 25 06:35:25 UTC.
Retain release-specific raw codes, map only through the documented
release table, and preserve intra-site baselines for separate diagnostic
or calibration treatment. CSV contains statistical sigma but no explicit
scan ID, systematics covariance or flag columns. Do not invent those or
treat exact timestamps as independent coherent scans. Retrieve additional
metadata before adopting a scan-level or systematic-error model.

Fetch a role and print the verified inventory (example):
    python scripts/fetch_eht_fitting.py --role train --directory data/eht_m15

## Sources

- https://github.com/eventhorizontelescope/2019-D01-01
- https://github.com/eventhorizontelescope/2024-D01-01
- https://doi.org/10.3847/2041-8213/ab0e85
- https://arxiv.org/abs/1906.11242
