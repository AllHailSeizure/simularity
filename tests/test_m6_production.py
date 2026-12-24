"""M6.4 report-rendering tests (offline; no real data needed)."""

from simularity.xmm.fit import LOG10_PARAMS
from simularity.xmm.production import _fmt_error


def test_log_space_errors_labelled_in_dex():
    """Log10-fitted parameters must not read as linear uncertainties."""
    for name in LOG10_PARAMS:
        rendered = _fmt_error(name, 0.03241)
        assert rendered.endswith(" dex"), name
        assert "0.03241" in rendered


def test_linear_errors_have_no_dex_label():
    rendered = _fmt_error("q", 0.2341)
    assert "dex" not in rendered
    assert "0.2341" in rendered
    assert rendered.startswith("±")


def test_fixed_and_unavailable_errors():
    assert _fmt_error("n_h", None) == "fixed"
    assert _fmt_error("k_line", float("nan")) == "n/a"
