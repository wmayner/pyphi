Sharded distinctions now follow local congruence and tie handling. Campaigns
validate collection inputs, preserve partial map positions with
`pyphi.campaign.MISSING`, isolate Slurm array submissions and check staged
files on retries. Dask verifies task inputs and supports clusters starting
with zero workers. CLI exports support nested results from custom callables.

Campaign manifest version 2 records the new checksums. Finish existing
campaigns using the PyPhi revision that created them, or prepare a fresh
directory with this release.
