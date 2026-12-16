Slice large dense-binary padded effect products in
`pyphi.formalism.iit4._effect_purviews` across leading output coordinates
whenever the unpadded binary product fits within `_MAX_PRODUCT_ENTRIES`
(`1 << 22`), and prepend output axes so each inner multiplication operates on
contiguous rows before transposing back after `mean(axis=0)`. Preserves exact
bitwise parity with direct per-purview evaluation while speeding dense 8–10
unit effect purview preparation `3.5×–5.4×`.
