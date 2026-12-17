One-step macro units that use no background inputs now check for a
common predecessor and skip the background average. Unused source
groups copy a single probability to both rows. This avoids rounding
in repeated averages and lets compact tables with more than 32 input
axes use the same construction.
