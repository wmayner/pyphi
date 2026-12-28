PyPhi now needs joblib 1.5.2 or later, and `pyphi[cluster]` needs Dask 2024.6.1 or
later. With older versions of Dask, a campaign never ended if a worker died while other
tasks were waiting. Older versions of joblib print many errors under current versions of
Python.
