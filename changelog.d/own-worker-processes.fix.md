Parallel computations now use worker processes of their own. They took over those that `joblib` keeps, so `joblib.Parallel`, which scikit-learn also uses, failed in the same session afterwards.

Interrupting a parallel computation now stops the workers. They used to finish the work that they had been given, and the next computation had to wait for them.

A parallel computation no longer waits forever in a process that was forked from one that had already computed something in parallel. The workers no longer print PyPhi's welcome message.
