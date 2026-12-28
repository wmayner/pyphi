`pyphi.sweep` and campaigns check the states that you give before they compute anything. A
state that no previous state leads to is then an error at once. With `subsets="all"` it was
left out without an error, so that the table could be empty.
