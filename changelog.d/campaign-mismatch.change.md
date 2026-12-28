A campaign task whose output doesn't belong to the campaign, for example because
its inputs were changed, counts as failed, and `Campaign.errors()` says why.
Before, one such file made `status()`, `run()` and `collect(partial=True)` raise.
A worker with another version of PyPhi reports this before it computes anything.
