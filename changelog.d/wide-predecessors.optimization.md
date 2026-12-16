Avoid large intermediate tables when checking whether a factored TPM can
produce a state. PyPhi tries constant inputs first and searches partial
assignments when a Boolean elimination step would exceed 4,194,304 cells.
Cause marginalization also skips averaging over background inputs that
cannot affect any retained factor. Impossible observations still raise.
