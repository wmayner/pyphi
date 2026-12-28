If the cause or effect states that tie for a system are mirror images of each other, the tie
is now always recognized as harmless (`"extrinsic"`). PyPhi used to compare one structure
for each state. If causes or effects of mechanisms tie as well, a state has several
structures with the same Φ, and those that were compared could differ. PyPhi then judged the
tie `"nonunique"`, set φₛ to 0 and missed a complex. This happens in small symmetrical
networks. For example, let three units in a ring follow the same rule: the probability of ON
is 0.1, 0.9, 0.9, 0.5, 0.9, 0.1, 0.5 or 0.1 if the unit, the next one and the next but one
are in the states 000, 001, …, 111. If all three are ON, φₛ is 0.377, but it was given as 0.
Of 1,066 such ties in small random networks whose units all follow the same rule, 53 were
judged wrongly. PyPhi now compares all tied causes and effects of the states, and computes
only one structure for states that are mirror images.
