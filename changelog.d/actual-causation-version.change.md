The option `actual_causation.version` is gone, because PyPhi has only one version of actual
causation, that of Albantakis et al. (2019). With it go `AC2019Formalism`, whose methods are
the functions and methods of `pyphi.actual`, and `ACTUAL_CAUSATION_FORMALISM_REGISTRY`. A
configuration file that still sets the option can be read. `alpha_measure` accepts every
measure that you register in `pyphi.measures.distribution.actual_causation_measures`, and
`pyphi.config.version` is the version of IIT.
