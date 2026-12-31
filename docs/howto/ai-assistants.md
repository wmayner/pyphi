# Use PyPhi with an AI assistant

An AI assistant that can run programs, such as Claude Code or Codex, can build networks,
analyze them with PyPhi and explain the results to you. Two additions help it do this
correctly:

- **The PyPhi skill** tells the assistant how to use the version of PyPhi that you have, which
  mistakes to avoid, and which file to read for which task. It comes with PyPhi.
- **IIT Expert** lets the assistant look up what the theory says in the IIT wiki and the papers,
  and cite its sources. It runs online. It is a work in progress, and its contents are still
  being checked against the sources.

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

[Library Skills](https://library-skills.io) looks through the packages of your project for
skills, asks which ones you want, and links them in `.claude/skills` for Claude Code and in
`.agents/skills`, where Codex, Cursor and others look. The links lead to the installed
package, so the skill always fits your version of PyPhi. If your account on Windows can't
create links, add `--copy`. After an upgrade of PyPhi, delete the two copies and run the
command again.

In a project that you already have, run only `uvx library-skills --claude` in its folder. It
finds an environment inside this folder and an active conda environment. If yours is in another
place, set `UV_PROJECT_ENVIRONMENT` to its path first.

Without the skill, Claude Code still gets a short note when it imports PyPhi, which says where
to find the skill's text. For another assistant, set the environment variable `PYPHI_AGENT=1`
to turn this note on. Installing the skill is better, because the assistant then reads it
before it writes any code.

(learn-with-an-assistant)=
## Set up IIT Expert

Follow [the instructions of IIT Expert](https://learniit.org/install). It also works in
assistants that can't run programs. PyPhi doesn't need it, and it doesn't need PyPhi.

## A first conversation

Ask in plain language. The assistant writes and runs the code.

| You ask | The assistant |
| --- | --- |
| "Load the network from Figure 1A of the 2023 IIT 4.0 paper. How is it connected?" | Loads it and describes its three units. |
| "Analyze units A and B, with A off and B and C on." | Reports φₛ ≈ 0.0405 and Φ ≈ 1.56, with three distinctions and seven relations. |
| "What determines φₛ here?" | Shows the minimum partition, and explains that the intrinsic-information requirement limits φₛ. |
| "What changes if A is on?" | Analyzes that state too and compares the two: φₛ falls to 0, and two of the three distinctions are lost. |
| "Draw the cause-effect structure." | Saves an interactive figure and tells you where it is. |

## Check what it tells you

- **Keep the script** for anything that you want to use again or publish. It shows how each
  number was computed.
- **Ask for sources** when it explains the theory. Assistants often know older versions of IIT,
  or what others have written about it.
- **Check the result yourself.** {doc}`read-result` explains what each number means.

Large analyses can take hours. The skill tells the assistant to estimate the work first, and to
ask you before it starts a long analysis.

## Let an assistant read this documentation

An assistant that can read web pages can use one of these addresses:

- <https://pyphi.readthedocs.io/en/latest/llms.txt> lists all pages with a short summary.
- <https://pyphi.readthedocs.io/en/latest/llms-full.txt> contains the text of all guides.
