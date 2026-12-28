# pyright: strict
"""Transition probability matrices (TPMs).

A :class:`~pyphi.core.tpm.factored.FactoredTPM` has one table for each unit and is what a
:class:`~pyphi.substrate.Substrate` stores. See :ref:`tpm-conventions` for the forms a
TPM can be given in.
"""

from .factored import FactoredTPM as FactoredTPM
