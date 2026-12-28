`pyphi.optimize` stopped after two generations and returned `NaN` if the state
was unreachable for every candidate tried until then. It now searches on, and
warns if no candidate was reachable at the end.
