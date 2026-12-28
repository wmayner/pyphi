# pyright: strict
"""Prompts that guide an assistant through common tasks with PyPhi.

A prompt is a request that is already written out. The user chooses it in the assistant's
application, for example from a menu of slash commands. The prompts here ask the
assistant to explain a result, to rewrite code for PyPhi 1.x, to turn a description of
some units into a substrate, and to plan a campaign for a large system.
"""

from __future__ import annotations

from typing import Any


def register(mcp: Any) -> None:
    """Add the prompts to a server.

    Parameters
    ----------
    mcp : FastMCP
        The server.
    """

    @mcp.prompt()
    def explain_result(result_ref: str) -> str:  # pyright: ignore[reportUnusedFunction]
        """Explain the result of an analysis in plain language.

        Parameters
        ----------
        result_ref : str
            The handle of the result, from the ``analyze`` tool.
        """
        return (
            f"Explain the result {result_ref} in plain language to someone who is "
            "new to IIT.\n\n"
            "First read the topics 'interpreting-results' and 'gotchas' with "
            "get_iit_reference. Then look at the result with explain and inspect. "
            "Cover these points:\n"
            "- What was analyzed: the units and their state, and the version of IIT "
            "if it isn't the current one.\n"
            "- What φₛ says about the system, and what Φ says about its structure. "
            "Keep the two apart. If φₛ is zero, find out why from null_reason, "
            "cause_phi, effect_phi, pre_specificity_phi and requirement_binding, "
            "and explain the reason.\n"
            "- What the most important distinctions and relations are, in terms of "
            "the units.\n"
            "- What limits the result, such as ties. Don't call the system a "
            "complex: the analysis didn't compare it with the systems that share "
            "units with it.\n\n"
            "Use a plain word wherever it is just as precise as a technical one."
        )

    @mcp.prompt()
    def migrate_code(code: str) -> str:  # pyright: ignore[reportUnusedFunction]
        """Rewrite code for PyPhi 1.x so that it works with PyPhi 2.0.

        Parameters
        ----------
        code : str
            The code to rewrite, which uses names such as ``pyphi.Network``,
            ``pyphi.Subsystem`` or ``pyphi.compute``.
        """
        return (
            "Rewrite this PyPhi code for version 2.0:\n\n"
            f"{code}\n\n"
            "First read the topics 'migration' and 'gotchas' with "
            "get_iit_reference. Keep the state, the connections, the units that are "
            "analyzed (subset=) and the version of IIT. PyPhi 1.x computed IIT 3.0 "
            'unless it was told otherwise, so pass formalism="IIT_3_0" where the '
            "code relied on that, and mention that it needs the emd extra. Use "
            "pyphi.analyze for one system, and the methods of the substrate to "
            "search for complexes. Update the settings and the way results are "
            "saved.\n\n"
            "Show the new code, and explain every change that could affect the "
            "results."
        )

    @mcp.prompt()
    def campaign_walkthrough(  # pyright: ignore[reportUnusedFunction]
        description: str = "",
    ) -> str:
        """Plan a campaign for the analysis of a large system, step by step.

        Parameters
        ----------
        description : str, optional
            What is already known: the size and dynamics of the system, the quantities
            that are wanted, and the cluster. Leave it empty to start from the beginning.
        """
        context = f"What I know so far:\n\n{description}\n\n" if description else ""
        return (
            "Help me divide a large PyPhi computation into jobs, to run on a "
            f"cluster.\n\n{context}"
            "First read the topics 'campaigns' and 'performance' with "
            "get_iit_reference. Then go through these steps with me. Ask one "
            "question at a time, and wait for my decision before you go on.\n\n"
            "1. The network and the question. Load an example with load_example, or "
            "build my network (the topic 'building-systems' explains how), and check "
            "it with describe_substrate. Find out which state I want to analyze and "
            "what I need: the structure of one system (prepare_ces_campaign), or "
            "separate analyses of many states, systems or networks "
            "(prepare_campaign).\n"
            "2. The work. Call estimate_cost for the complete computation. Tell me "
            "how long it would take on one core (total_estimated_cpu_seconds), and "
            "how long on the number of cores that I can use. For structures, the "
            "estimate is usually too high. If the computation is out of reach on any "
            "cluster, say so.\n"
            "3. A smaller question, if the complete structure is too large. Ask "
            "which mechanisms matter to me: up to a certain size, or containing "
            "certain units. Estimate again with this scope until the time is "
            "acceptable. Tell me what it leaves out, and that Φ will be the Φ of the "
            "part that is computed.\n"
            "4. φₛ. For one structure, the search for φₛ is a task of its own. If I "
            "already have that result, use it (sia_ref).\n"
            "5. The size of the tasks. Aim for about an hour each (units_per_job; for "
            "separate analyses also jobs). Prepare the campaign in a new folder, "
            "and show me the number of tasks and all warnings before I submit "
            "anything.\n"
            "6. The cluster. Give me the exact steps: build the container, copy the "
            "folder, submit it, and submit it again if tasks failed. I submit the "
            "jobs myself. After the first tasks have finished, compare how long they "
            "took with the estimate (campaign_metrics).\n"
            "7. The result. Follow the progress with campaign_status, look at "
            "failures with campaign_errors, and combine the finished tasks with "
            "collect_campaign. If the structure is incomplete, explain what the scope "
            "report says about the missing part. sum_phi_r_lower is a lower bound for "
            "the complete structure only if it has a value, and the upper bounds "
            "apply only to the distinctions that were computed."
        )

    @mcp.prompt()
    def build_system_walkthrough(  # pyright: ignore[reportUnusedFunction]
        description: str,
    ) -> str:
        """Turn a description of some units into a substrate.

        Parameters
        ----------
        description : str
            What the units are and how they influence one another, such as "three units
            A, B and C, where A turns on if B and C were both on".
        """
        return (
            "Help me build a PyPhi substrate for this system:\n\n"
            f"{description}\n\n"
            "First read the topics 'building-systems' and 'gotchas' with "
            "get_iit_reference. Then:\n"
            "1. Ask me what the description leaves open: the states of each unit, "
            "which units influence it and how, how often it deviates from its rule, "
            "how long one time step is, and which state the network is in.\n"
            "2. Build the substrate with generate_substrate (named rules, such as "
            "logic gates, and connection weights), build_sparse_substrate (many "
            "units with few inputs each) or build_substrate (a table with a row for "
            "each state). In such a table, the state of the first unit changes "
            "fastest.\n"
            "3. Check it with describe_substrate. Tell me in words what turns each "
            "unit on, and what the network will probably do next from a state that I "
            "know.\n"
            "4. Ask me whether this is what I meant before you analyze it."
        )
