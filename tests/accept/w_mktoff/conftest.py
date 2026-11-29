import pytest


@pytest.fixture
def pod_cov_baseline():
    """The pod judge WITH the review-M13 pass (the base given the fine-tune's
    covariates), as the in-process reference path always runs it. The pod
    skips it by default since 2026-11-29 (``mkt_offload.POD_COV_BASELINE``);
    the byte-identity tests compare the two paths with it on."""
    from cascade.validator import mkt_offload as O

    old = O.POD_COV_BASELINE
    O.POD_COV_BASELINE = True
    try:
        yield
    finally:
        O.POD_COV_BASELINE = old
