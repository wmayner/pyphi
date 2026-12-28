An error in a parallel worker that can't be sent to the main process now arrives as a
`RuntimeError` with its text and traceback. This concerns, for example, error classes of your own
whose `__init__` takes several arguments. Before, the message was that a worker had crashed.
