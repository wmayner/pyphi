Passing an iterator of directions or purviews now gives the same result
as passing a tuple. Previously, state specification could exhaust the
directions before partition search, and later mechanisms or directions
could receive empty or unrestricted purview searches.
