`pyphi-mcp install` ends with status 1 if it couldn't install the skill or the plugin that `--skills` or `--iit-expert`
asks for, and says so if it finds no assistant to install them for. Ctrl-C at one of its questions stops it without a
traceback. If `AGENTS.md` isn't UTF-8, the error names the file. `uninstall` gives back an `AGENTS.md` without a line
ending at the end of the file exactly as it was.
