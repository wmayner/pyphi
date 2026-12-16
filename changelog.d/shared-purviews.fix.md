Mechanism and purview searches now read a shared iterator only once, even
when it appears in separate candidate lists. Reusing the same iterator
could silently turn a mechanism or purview into the empty set and return
zero integration.
