from __future__ import annotations

import pytest

from ml.datasets.synthetic import SynthConfig, SyntheticDocument, generate_document


@pytest.fixture(scope="session")
def synth_full_en() -> SyntheticDocument:
    return generate_document(
        SynthConfig(
            language="en",
            border_style="full",
            multilevel_header=False,
            row_groups=False,
            font_style="sans",
        ),
        seed=101,
    )


@pytest.fixture(scope="session")
def synth_pl_merged() -> SyntheticDocument:
    return generate_document(
        SynthConfig(language="pl", border_style="full", multilevel_header=True, font_style="sans"),
        seed=3,
    )
