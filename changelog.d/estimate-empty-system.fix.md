`pyphi.estimate_analysis` accepts a system without units (`subset=()`), as `pyphi.analyze` does, and estimates no work for it. It used to raise a `ValueError` about `n`.
