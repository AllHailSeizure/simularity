"""Width-normalized EPIC-pn display diagnostics, independent of the fit."""

from dataclasses import dataclass
import math

import numpy as np

from simularity.xmm.response import EpicPn, wstat_contributions


@dataclass(frozen=True)
class SpectrumGroup:
    indices: tuple[int, ...]
    intervals: tuple[tuple[float, float], ...]
    source_counts: float
    background_counts: float
    scaled_background: float
    model_counts: float
    variance: float

    @property
    def width_kev(self):
        return sum(hi - lo for lo, hi in self.intervals)

    @property
    def center_kev(self):
        remaining = self.width_kev / 2
        for lo, hi in self.intervals:
            if remaining <= hi - lo:
                return lo + remaining
            remaining -= hi - lo
        return self.intervals[-1][1]

    @property
    def net_counts(self):
        return self.source_counts - self.scaled_background

    @property
    def sigma_counts(self):
        # Preserve the existing display-only floor for empty groups.
        return math.sqrt(max(self.variance, 1.0))

    @property
    def net_density(self):
        return self.net_counts / self.width_kev

    @property
    def model_density(self):
        return self.model_counts / self.width_kev

    @property
    def sigma_density(self):
        return self.sigma_counts / self.width_kev

    @property
    def residual(self):
        return (self.net_counts - self.model_counts) / self.sigma_counts


def group_channels(epic: EpicPn, model_counts: np.ndarray, min_counts: float = 25.0):
    """Preserve the historical masked source-count groups, including the tail.

    Width is the sum of the included EBOUNDS widths, not the span across
    any rejected channels. Intervals retain gaps for display.
    """
    indices = np.flatnonzero(epic.mask)
    groups, acc = [], []
    total = 0.0
    for idx in indices:
        acc.append(int(idx))
        total += float(epic.source.counts[idx])
        if total >= min_counts:
            groups.append(acc)
            acc, total = [], 0.0
    if acc:
        if groups:
            groups[-1].extend(acc)
        else:
            groups.append(acc)
    result = []
    for ids in groups:
        intervals = tuple(
            (float(epic.rmf.ebounds_e_min[i]), float(epic.rmf.ebounds_e_max[i]))
            for i in ids
        )
        if any(not hi > lo for lo, hi in intervals):
            raise ValueError("display requires positive channel widths")
        s = epic.source.counts[ids].astype(float)
        b = epic.background.counts[ids].astype(float)
        r = epic.ratio[ids]
        result.append(SpectrumGroup(
            tuple(ids), intervals,
            float(s.sum()), float(b.sum()), float((r * b).sum()),
            float(np.asarray(model_counts)[ids].sum()),
            float((s + r * r * b).sum()),
        ))
    return result


def spectrum_display_diagnostics(epic, model_counts, groups):
    """Report whole groups and original whole masked channels overlapping 8–10 keV."""
    mask = epic.mask
    contributions = dict(zip(
        np.flatnonzero(mask),
        wstat_contributions(epic.source.counts, epic.background.counts,
                            model_counts, epic.ratio, mask),
    ))
    selected_groups, channels = [], []
    for number, group in enumerate(groups, start=1):
        if not any(lo < 10 and hi > 8 for lo, hi in group.intervals):
            continue
        selected_groups.append({
            "group": number, "lo_kev": group.intervals[0][0],
            "hi_kev": group.intervals[-1][1], "width_kev": group.width_kev,
            "n_channels": len(group.indices), "source_counts": group.source_counts,
            "background_counts": group.background_counts,
            "scaled_background_counts": group.scaled_background,
            "net_counts": group.net_counts, "model_counts": group.model_counts,
            "sigma_counts": group.sigma_counts, "net_counts_per_kev": group.net_density,
            "model_counts_per_kev": group.model_density, "sigma_counts_per_kev": group.sigma_density,
            "background_subtracted_residual_sigma": group.residual,
        })
        for i, (lo, hi) in zip(group.indices, group.intervals):
            if lo >= 10 or hi <= 8:
                continue
            s, b, r = float(epic.source.counts[i]), float(epic.background.counts[i]), float(epic.ratio[i])
            m = float(model_counts[i])
            sigma = math.sqrt(max(s + r * r * b, 1.0))
            channels.append({
                "group": number, "channel": int(epic.source.channel[i]),
                "lo_kev": lo, "hi_kev": hi, "width_kev": hi - lo,
                "source_counts": s, "background_counts": b, "background_ratio": r,
                "net_counts": s - r * b, "model_counts": m, "sigma_counts": sigma,
                "background_subtracted_residual_sigma": (s - r * b - m) / sigma,
                "wstat_contribution": float(contributions[i]),
            })
    return {
        "density_unit": "counts/keV",
        "band_kev": [8, 10],
        "band_selection": "whole masked channels overlapping band; whole display groups overlapping band",
        "residual_convention": "(source - scaled background - model) / sqrt(max(Poisson variance, 1))",
        "groups": selected_groups, "channels": channels,
        "all_masked_wstat": epic.wstat(model_counts),
        "band_wstat": sum(row["wstat_contribution"] for row in channels),
    }
