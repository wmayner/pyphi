# Use PyPhi with an AI assistant

An AI assistant that can run programs, such as Claude Code or Codex, can build networks,
analyze them with PyPhi, and explain the results to you. Two additions help it do this
correctly:

- **The PyPhi skill** tells the assistant how to use your installed version of PyPhi, which
  mistakes to avoid, and which file to read for each task. It is included with PyPhi.
- **IIT Expert** lets the assistant look up the theory in the IIT wiki and papers, and cite
  its sources. It runs online. It is a work in progress, and its contents are still being
  checked against the sources.

(compute-with-an-assistant)=
## Set up the PyPhi skill

These commands create a new project for [Claude Code](https://claude.com/claude-code):

```bash
uv init --python 3.13 my-iit-project
cd my-iit-project
uv add "pyphi[visualize] @ git+https://github.com/wmayner/pyphi.git@main"
uvx library-skills --claude
claude
```

[Library Skills](https://library-skills.io) scans your project's packages for skills, asks
which ones you want, and links them in `.claude/skills` for Claude Code and in
`.agents/skills`, where Codex, Cursor, and other tools look. The links point to the installed
package, so the skill always matches your version of PyPhi. If your Windows account cannot
create links, add `--copy`. After upgrading PyPhi, delete the two copies and run the command
again.

In an existing project, run only `uvx library-skills --claude` in its folder. It finds an
environment inside that folder as well as an active conda environment. If yours is elsewhere,
set `UV_PROJECT_ENVIRONMENT` to its path first.

Without the skill, Claude Code still receives a short note when it imports PyPhi, indicating
where to find the skill's text. For another assistant, set the environment variable
`PYPHI_AGENT=1` to enable this note. Installing the skill is better, because the assistant then
reads it before writing any code.

(learn-with-an-assistant)=
## Set up IIT Expert

Follow [IIT Expert's installation instructions](https://learniit.org/install). It also works in
assistants that cannot run programs. PyPhi does not need it, and it does not need PyPhi.

## A first conversation

Ask in plain language. The assistant writes and runs the code.

| You ask | The assistant |
| --- | --- |
| "Load the network from Figure 1A of the 2023 IIT 4.0 paper. How is it connected?" | Loads it and describes its three units. |
| "Analyze units A and B, with A off and B and C on." | Reports φₛ ≈ 0.0405 and Φ ≈ 1.56, with three distinctions and seven relations. |
| "What determines φₛ here?" | Shows the minimum partition and explains that the intrinsic-information requirement limits φₛ. |
| "What changes if A is on?" | Analyzes that state too and compares the two: φₛ falls to 0, and two of the three distinctions are lost. |
| "Draw the cause-effect structure." | Saves an interactive figure and reports where it was saved. |

## Check what it tells you

- **Keep the script** for anything you want to reuse or publish. It shows how each number was
  computed.
- **Ask for sources** when it explains the theory. Assistants often know older versions of IIT
  or secondary descriptions of it.
- **Check the result yourself.** {doc}`read-result` explains what each number means.

Large analyses can take hours. The skill instructs the assistant to estimate the work first and
ask before starting a long analysis.

## Let an assistant read this documentation

An assistant that can read web pages can use one of these URLs:

- <https://pyphi.readthedocs.io/en/latest/llms.txt> lists all pages with a short summary.
- <https://pyphi.readthedocs.io/en/latest/llms-full.txt> contains the text of all guides.
