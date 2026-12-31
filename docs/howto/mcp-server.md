# The PyPhi MCP server

This server lets AI assistants use PyPhi. It works with every application that supports the
[Model Context Protocol](https://modelcontextprotocol.io) (MCP). This page explains how to
connect it and what it can do. For a quick start, see {doc}`ai-assistants`.

:::{note}
The server is experimental. A minor release of PyPhi can change its tools or remove the server.
The rest of PyPhi doesn't depend on it.
:::

## Connect it

PyPhi must be installed with its `mcp` extra ({doc}`/platforms`). Add `visualize` as well if you
want figures.

### Claude Code

Run this in the folder of your project:

```bash
uv run pyphi-mcp install
```

If you don't use uv, activate your environment and run `pyphi-mcp install`. The server is then
connected for you, in this project. Some options:

| Option | What it does |
| --- | --- |
| `--scope user` | Connects the server in all your projects, and doesn't change files in this one. |
| `--scope project` | Writes the entry for the server to `.mcp.json`, which you can share with the project. It contains the path of your Python, unless you give `uvx` a package to install with `--from`. |
| `--print` | Shows what would be changed, without changing it. |
| `--force` | Replaces an earlier entry for PyPhi. Use it if you moved the project or created its environment again. |

### Claude Desktop

```bash
uv run pyphi-mcp install --client claude-desktop
```

Then start Claude Desktop again.

### Codex

Run this in the folder of your project:

```bash
uv run pyphi-mcp install --client codex
```

Codex has one list of servers for all projects, so the server is connected in the others too.

### Cursor and other applications

Add the server in the settings of the application. Most of them use this format:

```json
{
  "mcpServers": {
    "pyphi": {
      "command": "/path/to/my-iit-project/.venv/bin/python",
      "args": ["-m", "pyphi.mcp"]
    }
  }
}
```

`uv run pyphi-mcp install --print` prints this entry with the right path for your computer. The
path has to be complete, because the application doesn't know about your environment.

## What `install` changes

| Where | Change |
| --- | --- |
| The settings of the application | The entry for the server. For Claude Code and Codex, `install` runs their own command `mcp add`. |
| `AGENTS.md` | A short text with the facts about PyPhi that assistants most often get wrong |
| `CLAUDE.md` | A line that makes Claude Code read `AGENTS.md` |
| The skills folders of Claude Code, Codex and Cursor | Instructions for writing code with PyPhi, if you agree |

Your own text in these files stays as it is. `pyphi-mcp uninstall` removes the changes; use the
same `--client` and `--scope` as for `install`. If you also installed IIT Expert, it prints the
command that removes it.

To update the instructions after you upgrade PyPhi, run `install` again. In a script, answer its
two questions with `--skills` or `--no-skills`, and `--iit-expert` or `--no-iit-expert`.
`--agent codex` names the assistant to install these for, if it shouldn't be all that are found.
`--agent-path` gives the skills folder of another assistant.

If you have written a skill named `pyphi` yourself, `install` leaves it as it is and says so. Rename
it if you want to have PyPhi's as well.

## What the assistant can do

| Task | Tools |
| --- | --- |
| Get a network | `list_examples`, `load_example`, `build_substrate`, `build_sparse_substrate`, `generate_substrate`, `describe_substrate` |
| Analyze it | `estimate_cost`, `analyze`, `configure_parallel` |
| Understand a result | `inspect`, `explain`, `diff_results`, `plot` |
| Divide a large computation into jobs ({doc}`campaigns`) | `prepare_campaign`, `prepare_ces_campaign`, `campaign_status`, `campaign_errors`, `campaign_metrics`, `collect_campaign` |
| Look up how PyPhi and IIT work | `get_iit_reference` |
| Free memory | `list_results`, `forget` |

There are also four prompts, which some applications show as commands: `explain_result`,
`build_system_walkthrough`, `migrate_code` (for code from PyPhi 1.x) and
`campaign_walkthrough`.

The tools analyze one system in one state. For anything else, ask the assistant to write a
script. This includes finding complexes, searching over grains, actual causation, varying
parameters, and estimating a network from data.

## Limits

- **Large analyses.** The server refuses an analysis that is estimated to take more than five
  minutes on one core, unless you confirm it. If all units are connected, that is a complete
  analysis of 9 units or more, or one of 6 under IIT 3.0. {doc}`estimate-cost` explains the
  estimate.
- **Several analyses.** The server runs up to four at the same time, each in a process of its
  own. The other tools work meanwhile. If you cancel a request, its analysis ends.
- **Short answers.** The assistant sees counts from 10¹⁵ on as rounded numbers, and the
  probabilities of a network only if it has at most 64 states. For exact numbers and long
  tables, ask it to write a script.
- **Memory.** The server keeps the 64 results and 128 networks that were used last. The
  environment variables `PYPHI_MCP_MAX_RESULTS` and `PYPHI_MCP_MAX_SUBSTRATES` change these
  numbers. Everything is lost when the server stops.
- **Figures.** They are saved in a temporary folder, which is deleted when the server stops. To
  keep an interactive figure, copy its HTML file together with `plotly.min.js`.

## If it doesn't work

| Problem | What to do |
| --- | --- |
| The assistant has no PyPhi tools | Start it in the folder in which you ran `install`. In Claude Code, `claude mcp list` shows whether the server is connected. |
| The server no longer starts | The environment was moved or deleted. Run `uv run pyphi-mcp install --force`. |
| `install` says that `claude` or `codex` is not on PATH | Install the command line of the application. For Claude Code, you can instead save the entry that `--print` shows as `.mcp.json` in your project. |
| `install` says that the environment is temporary | Install PyPhi in your project with `uv add`. `uvx` and `uv run --with` delete their environments afterwards. |
| `plot` reports a missing package | Install the `visualize` extra. |

## Where to go next

- {doc}`ai-assistants`: a first conversation, and what to check.
- {doc}`read-result`: what the numbers in a result mean.
- {doc}`campaigns`: divide a large computation into jobs.
