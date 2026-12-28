Removed the options `cache_repertoires` and `cache_macro_construction`. Without these caches,
computations took up to 2.5 times as long, and their peak memory was the same. To keep no
intermediate results, set `memory_ceiling_percentage` to 0.
