PyPhi now needs the packages `loky` and `cloudpickle` instead of `joblib`, of which it
only used the copies of these two. joblib 1.6 no longer contains cloudpickle.

`pyphi[cluster]` needs Dask 2024.6.1 or later. With older versions, a campaign never
ended if a worker died while other tasks were waiting.
