`pyphi-campaign stage` refuses options that belong to the other scheduler, such as `--memory`
for HTCondor. They were ignored, so jobs could run out of memory. If a command isn't possible,
for example `collect` before all tasks are done, it prints a message instead of a traceback.
