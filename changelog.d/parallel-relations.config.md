Removed the option `parallel_relation_evaluation` and the arguments `parallel`, `progress`,
`chunksize` and `sequential_threshold` of `pyphi.relations.all_relations`. Listing relations in
parallel took about twice as long or more, and made saved files up to 65 times larger.
`all_relations` now takes about a quarter less time, and yields the relations one at a time
instead of keeping all of them in memory.
