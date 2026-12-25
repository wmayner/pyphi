Corrected the rounding of scaled relation totals when tiny contributions
decide a halfway case or survive cancellation. Very large binary exponents
also retain their full integer precision. Joint Composition searches can
now certify readings that previously required a greedy fallback because
of the risk of truncation.
