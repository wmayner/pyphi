# Use PyPhi with an AI assistant

An AI assistant such as Claude Code or Codex can build networks, run analyses and explain the
results to you. Two additions help it do this correctly:

- **The PyPhi server** gives the assistant tools to build a network, estimate how long an
  analysis takes, run it, and draw the result. It runs on your computer.
- **IIT Expert** lets the assistant look up what the theory says in the IIT wiki and the papers,
  and cite its sources. It runs online. It is a work in progress, and its contents are still
  being checked against the sources.

## Set them up

These commands create a new project for [Claude Code](https://claude.com/claude-code):

```bash
uv init --python 3.13 my-iit-project
cd my-iit-project
uv add "pyphi[mcp,visualize] @ git+https://github.com/wmayner/pyphi.git@3f489b0a895d4aaceb0f7ba06c02237e1bfec7ec"
uv run pyphi-mcp install
claude
```

`pyphi-mcp install` connects the server to Claude Code in this project. It then asks whether to
install two more things: instructions for writing code with PyPhi, and IIT Expert. The first
time you start Claude Code, it asks whether you trust the server.

For Claude Desktop, Codex, Cursor, or a Python environment that you already have, see
{doc}`mcp-server`. To install IIT Expert by itself, follow
[its instructions](https://learniit.org/install).

## A first conversation

Ask in plain language. The assistant chooses the tools.

| You ask | The assistant |
| --- | --- |
| "Load the network from Figure 1A of the IIT 4.0 paper. How is it connected?" | Loads it and describes its three units. |
| "Analyze units A and B, with A off and B and C on." | Reports φₛ ≈ 0.0405 and Φ ≈ 1.56, with three distinctions and seven relations. |
| "What determines φₛ here?" | Shows the minimum partition, and explains that the intrinsic-information requirement limits φₛ. |
| "What changes if A is on?" | Analyzes that state too and compares the two: φₛ falls to 0, and two of the three distinctions are lost. |
| "Draw the cause-effect structure." | Saves an interactive figure and tells you where it is. |

## Check what it tells you

- **Ask for a script** for anything that you want to keep or publish. The server forgets its
  results when it stops, and a script shows how each number was computed.
- **Ask for sources** when it explains the theory. Assistants often know older versions of IIT,
  or what others have written about it.
- **Check the result yourself.** {doc}`read-result` explains what each number means.

Large analyses can take hours. The server estimates the work first, and doesn't start such an
analysis unless you agree.

## Without the server

An assistant that can read web pages can use this documentation directly. Give it one of these
addresses:

- <https://pyphi.readthedocs.io/en/latest/llms.txt> lists all pages with a short summary.
- <https://pyphi.readthedocs.io/en/latest/llms-full.txt> contains the text of all guides.
