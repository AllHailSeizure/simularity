# Frozen M87* comparison protocol

Freeze evaluated training candidates as immutable content-hashed JSON
receipts. The physical candidate source and engine identity must match
the installed runtime. All primary training products must match the
pinned catalog. Physically invalid and unconverged model parameters and
numerical qualification must be reported, not silently accepted as a
calibrated result. The geometric control is identified independently.
The corrected M7 comparison freezes the exact 512-by-512 230 GHz field
archive, fixed historical compact flux scale and source hash: sampling
that fixed image at near-band observing baselines is an explicit
achromatic approximation, not a fit to a new observation.

Example (use the actual full revision of each candidate runtime):

    python scripts/validate_eht_frozen.py freeze-geometry --reports TRAINING_REPORTS --label ring --source-revision FULL_COMMIT --notes "Training-only geometric control" --output ring.json
    python scripts/validate_eht_frozen.py freeze-physical --report RIAF_REPORT --trial-index INDEX --label riaf --qualification "Numerical study result" --notes "Training-only selection" --output riaf.json
    python scripts/validate_eht_frozen.py freeze-baseline --fields BASELINE_FIELDS --report BASELINE_REPORT --label corrected-M7 --source-revision FULL_COMMIT --fractional-systematic .02 --output baseline.json
    python scripts/validate_eht_frozen.py score --candidate ring.json --role validation --directory data/eht_m15 --cache data/renders --predictions ring-validation.npz --output ring-validation.json
    python scripts/validate_eht_frozen.py freeze-final --candidates CANDIDATES --validation-reports VALIDATION_RECEIPTS --output final.json
    python scripts/validate_eht_frozen.py score --candidate ring.json --role heldout --final final.json --directory data/eht_m15 --cache data/renders --predictions ring-heldout.npz --output ring-heldout.json

For the GRMHD candidate give the exact pinned snapshot directory at
scoring with --snapshots; for corrected M7 give the exact archive with
--baseline-fields. Validation is used once to rank the preselected
training candidates by lowest finite comparable data NLL, before any
heldout or external scoring. The frozen ranking includes unsuccessful
validation candidates with reasons; they cannot enter independent
scoring. Each remaining candidate may be compared on the same heldout
and external products with no physical refit or nuisance recalibration.
Unity unseen-session gains are a declared restrictive calibration
policy; the systematic floor is frozen. The GRMHD finite equal-weight
mixture and shared-state sensitivity are both reported. Do not
interpret rowwise likelihood as independent scan/epoch evidence or
assign posterior coverage without a separately calibrated uncertainty
model. All raw complex visibility predictions are saved as NPZ files
with content hashes; the JSON retains the per-product likelihood terms,
amplitude and closure residual diagnostics and render cache identity.
No output arrays belong in Git.

A receipt proves content consistency, not the order in which an
adversarial operator looked at data. Record the candidate and final
receipt hashes publicly before subsequent scoring and retain exact
training, validation and prediction artifacts.
