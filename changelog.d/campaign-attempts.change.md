Every attempt at a campaign task writes a file of its own in `outputs/`. Results
are no longer lost on file systems without file locks, as Lustre and NFS are
often mounted, and a retry that fails can't hide what an earlier attempt
computed. HTCondor returns outputs to the same folder, so
`CampaignStatus.incoming`, `outputs/incoming/` and the `write_remaining_file`
argument of `Campaign.sync` are gone. Campaign directories have manifest
version 3.
