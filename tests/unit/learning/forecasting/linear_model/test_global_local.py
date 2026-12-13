import pytest

from macrosynergy.learning import GlobalLocalRegression


def test_init_warns_deprecation():
    with pytest.warns(DeprecationWarning, match="HierarchicalRegression"):
        GlobalLocalRegression()
