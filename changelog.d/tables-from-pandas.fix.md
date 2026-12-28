A pandas table given to `Substrate` is read by the names of its rows and columns, not by their
order. pandas often sorts the states so that the last unit changes fastest, as `groupby` and
`sort_index` do. PyPhi took the rows for those of other states, and analyzed another network
without an error. If the names in the table and `unit_labels` don't agree, or if a state is
missing or occurs twice, there is now an error.
