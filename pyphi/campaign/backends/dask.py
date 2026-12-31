"""Run a campaign's tasks on a Dask cluster.

The session that calls :meth:`DaskBackend.run` sends the inputs to the workers
and saves each output when it arrives, so the workers don't need access to the
campaign directory.
"""

from __future__ import annotations

import functools
import traceback as _traceback
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

from pyphi._progress import tqdm
from pyphi.campaign.backends.base import resolve_task_ids
from pyphi.campaign.integrity import load_artifact
from pyphi.campaign.models import CampaignStatus
from pyphi.campaign.models import CampaignTaskOutput
from pyphi.campaign.runner import execute_task_in_memory
from pyphi.campaign.runner import load_task
from pyphi.campaign.store import SHARED_FILENAME
from pyphi.campaign.store import checkpoint_output
from pyphi.campaign.store import task_filename
from pyphi.campaign.store import write_output
from pyphi.conf import config
from pyphi.conf import fallback
from pyphi.exceptions import MissingOptionalDependenciesError

if TYPE_CHECKING:
    from pyphi.campaign.campaign import Campaign

__all__ = ["DaskBackend"]


def _same(value: Any) -> Any:
    return value


@dataclass(frozen=True)
class DaskBackend:
    """Run the tasks of a campaign on a Dask cluster.

    The workers need the same version of PyPhi as this session, but no access to
    the campaign directory. This session sends them the inputs and saves each
    result when it arrives, so it has to stay connected until the run ends.

    Parameters
    ----------
    client : distributed.Client, optional
        The connection to the cluster. By default, the active one, from
        ``distributed.get_client()``.
    progress : bool, optional
        Whether to show a progress bar. By default,
        ``pyphi.config.progress_bars``.
    """

    client: Any = None
    progress: bool | None = None
    name: str = field(default="dask", init=False)

    def stage(self, campaign: Campaign) -> list[Path]:  # noqa: ARG002
        """Return an empty list, since Dask needs no job files."""
        return []

    def run(
        self,
        campaign: Campaign,
        *,
        task_ids: Sequence[int] | None = None,
    ) -> CampaignStatus:
        """Run the tasks of a campaign that are not done.

        Parameters
        ----------
        campaign : Campaign
            The campaign.
        task_ids : sequence of int, optional
            The tasks to run. By default, all that are failed or pending.

        Returns
        -------
        CampaignStatus
            The task numbers in each state afterwards.

        Raises
        ------
        MissingOptionalDependenciesError
            If the ``distributed`` package is not installed.
        ValueError
            If no client was given and none is active.
        """
        try:
            import distributed
        except ModuleNotFoundError as exc:
            raise MissingOptionalDependenciesError(
                "DaskBackend requires the distributed package; "
                'install it with `pip install "pyphi[cluster]"`.'
            ) from exc

        ids = resolve_task_ids(campaign, task_ids)
        if not ids:
            return campaign.status()

        client = self.client if self.client is not None else distributed.get_client()
        directory = campaign.directory
        outputs_dir = directory / "outputs"

        @functools.cache
        def send(path: Path) -> tuple[Any, str]:
            """Load an input and send it to the cluster, once for all tasks."""
            value, digest = load_artifact(path)
            # If the worker that has the input stops, the scheduler can repeat this
            # task. It couldn't replace data that was sent with client.scatter().
            return client.submit(_same, value, pure=False), digest

        futures: dict[Any, int] = {}
        for tid in ids:
            try:
                task, inputs, digest = load_task(
                    directory / "tasks" / task_filename(tid),
                    directory / "substrates",
                    directory / SHARED_FILENAME,
                    load=send,
                )
                if digest != campaign.manifest.tasks[tid].digest:
                    raise RuntimeError(
                        "the task or its inputs changed after the campaign was prepared"
                    )
            except Exception:
                error = CampaignTaskOutput.from_error(tid, _traceback.format_exc())
                write_output(error, outputs_dir)
            else:
                future = client.submit(
                    execute_task_in_memory, task, inputs, digest, pure=False
                )
                futures[future] = tid

        label = f"Campaign Dask ({campaign.kind})"
        show = fallback(self.progress, config.infrastructure.progress_bars)
        with tqdm(total=len(futures), desc=label, disable=not show) as progress_bar:
            for future in distributed.as_completed(list(futures)):
                # Without a reference to it, Dask forgets the result. It would keep
                # it in memory and compute it again if its worker stopped.
                tid = futures.pop(future)
                try:
                    output = future.result()
                except Exception as exc:
                    reason = "".join(_traceback.format_exception(exc))
                    output = CampaignTaskOutput.from_error(tid, reason)
                checkpoint_output(output, outputs_dir)
                progress_bar.update()

        return campaign.sync()
