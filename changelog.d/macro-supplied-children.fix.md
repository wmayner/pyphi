`pyphi.macro.is_intrinsic_unit` now checks every supplied macro
constituent. A parent can win its own comparison yet contain an
ineligible unit. Its verdict then reports `INVALID_CONSTITUENT` with
the child and its verdict in `failed_constituent`. Both this check and
`competing_systems` reject malformed background apportionments before
evaluating a candidate. When excluding the candidate itself, both
recognize consistent changes of binary labels and constituent order.
Discovery already uses admitted constituents.
