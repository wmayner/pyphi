from pyphi import measures
from pyphi.measures.distribution import composite_measures
from pyphi.measures.distribution import distribution_measures


def test_which_measures_depend_on_the_order_of_their_arguments():
    registered = {**distribution_measures, **composite_measures}
    assert {name for name, measure in registered.items() if measure.asymmetric} == {
        "KLD",
        "MP2Q",
        "AID",
        "ID",
        "GENERALIZED_INTRINSIC_DIFFERENCE",
        "INTRINSIC_INFORMATION",
        "INTRINSIC_SPECIFICATION",
    }
    assert not measures.ces.measures["EMD"].asymmetric
    assert measures.ces.measures["SUM_SMALL_PHI"].asymmetric
