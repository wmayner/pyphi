"""Run many analyses as independent tasks, on one machine or on a cluster.

A campaign is a directory of task files made from a sweep, from a cause-effect
analysis divided into parts, or from a Python ``map``. Each task writes its own
output file, so a run that stops can continue with the remaining tasks. The
same directory can be run locally, with Dask, or as HTCondor or Slurm jobs.

:class:`~pyphi.campaign.Campaign` has a method for each of these steps:

1. Plan. :meth:`.Campaign.sweep`, :meth:`.Campaign.ces`, and
   :meth:`.Campaign.map` return a :class:`~pyphi.campaign.CampaignPlan`, which
   gives the number of tasks and their estimated time. Nothing is written to
   disk.
2. Write. :meth:`.CampaignPlan.write` creates the directory and returns a
   ``Campaign``. For a directory that exists, use :meth:`.Campaign.open`.
3. Run. :meth:`.Campaign.run` computes the tasks locally or with Dask. For
   HTCondor and Slurm, :meth:`.Campaign.stage` writes the job files, and
   :meth:`.Campaign.submit` writes and submits them.
4. Check. :meth:`.Campaign.status` reports which tasks are done, failed, or
   pending, and :meth:`.Campaign.errors` reports why tasks failed.
5. Collect. :meth:`.Campaign.collect` assembles the task results.

The ``pyphi-campaign`` command runs steps 3 through 5 from a shell. See
:doc:`/howto/campaigns` for a guide with examples.
"""

from pyphi.campaign.backends import CampaignBackend
from pyphi.campaign.backends import DaskBackend
from pyphi.campaign.backends import HTCondorBackend
from pyphi.campaign.backends import LocalBackend
from pyphi.campaign.backends import SlurmBackend
from pyphi.campaign.campaign import Campaign
from pyphi.campaign.models import MISSING
from pyphi.campaign.models import CalibrationResult
from pyphi.campaign.models import CampaignManifest
from pyphi.campaign.models import CampaignStatus
from pyphi.campaign.models import ScopeReport
from pyphi.campaign.models import TaskError
from pyphi.campaign.models import TaskRecord
from pyphi.campaign.plan import CampaignPlan

__all__ = [
    "MISSING",
    "CalibrationResult",
    "Campaign",
    "CampaignBackend",
    "CampaignManifest",
    "CampaignPlan",
    "CampaignStatus",
    "DaskBackend",
    "HTCondorBackend",
    "LocalBackend",
    "ScopeReport",
    "SlurmBackend",
    "TaskError",
    "TaskRecord",
]
