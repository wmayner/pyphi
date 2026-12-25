# Mask MIP Next Stage: Compact Lazy `partition_ties` & Exact-Zero Semantics Dossier

**Implementation status.** The search and lazy sequences are implemented under Policy A.
Part I records the original proposal. Current behavior is documented in
[Computational complexity](../../theory/computational-complexity.md) and
[Save and load results](../../howto/save-load.md). The implementation uses
`.size` for cardinality, independent arrays on materialized peers and
Format 5 owner references. Counting tables have polynomial storage.
Every retained exterior product interval is checked with both scoring paths.
The policy question in Part II remains open for the IIT authors.

**Base branch:** `audit/pyphi-2-integration` (`38714398`) + companion implementation branch `mask-mip-product-bounds`.
**Scope:**
- **Part I** — Design proposal for compact, canonically ordered, lazily iterable `partition_ties` preserving the complete mathematical tie set.
- **Part II** — Open theoretical question and live-verified counterexample dossier on exact-zero vs. numerical-tie semantics for the IIT authors.

---

## Historical baseline after complete-cut certification

On `mask-mip-product-bounds` (branched cleanly from `audit/pyphi-2-integration` at `38714398`), integrating the binary64 outward-rounded product-interval screen (`pyphi/formalism/iit4/_product_bounds.py`) resolves all **460** single-winner deferrals across the 3,168-case stress grid and **56 of 70** public precision-13 deferrals without modifying any selection semantics:

| Slice | Baseline deferrals (`38714398`) | With `_product_bounds` | Resolved | Remaining |
|---|---:|---:|---:|---:|
| Full stress grid (3,168 trials, prec 6/13/16) | 930 | 470 | **−460 (−49.5%)** | 470 |
| Precision 6 (1,056 trials) | 342 | 150 | **−192** | 150 |
| Precision 13 (1,056 trials) | 294 | 102 | **−192** | 102 |
| Precision 16 (1,056 trials) | 294 | 218 | **−76** | 218 |
| Public 168-call suite (precision 13) | 70 | 14 | **−56 (−80.0%)** | 14 |

At default precision 13, the **102 remaining stress-grid deferrals** (and all **14 remaining public deferrals**) partition completely into three structural classes:

1. **48 `flat` (`shortcircuit_sia=False`)**: Every joint partition in `all_joint_partitions(m, z)` has exact $\varphi = 0$ and is a final co-winner (cardinality = `joint_partition_count(|m|, |z|)`, ranging from $26{,}325$ to $> 10^{16}$).
2. **48 `drivers` (`shortcircuit_sia=False`)** — accounting for **all 14 remaining public deferrals**: Every component-preserving joint partition has exact $\varphi = 0$ and is a final co-winner:
   $$N_{\mathrm{cause}} = \sum_{k=2}^{d} S(d, k)(k + 1)^{s - d}, \qquad N_{\mathrm{effect}} = N_{\mathrm{cause}} + 2^{s - d} - 1,$$
   ranging from `191,738` (`11×4` cause) up to `4,538,437,038` (`16×8` effect) co-winners per directed specified state (across up to `4,096` tied states).
3. **6 repeated-`drivers` (`shortcircuit_sia=True`, $t > s$)**: A single first exact zero occurs at zero-based positions `360,432` to `19,516,965,612` in ordinary `all_joint_partitions` order.

No traversal budget increase can materialize billions of `RepertoireIrreducibilityAnalysis` objects in memory, and silently truncating `partition_ties` to `(winner,)` plus an integer count would break PyPhi's contract of preserving the **complete mathematical tie set**.

---

# Part I. Original proposal for compact partition ties

## 1. Design Goals & Non-Negotiable Invariants

1. **Complete mathematical tie set**: Every partition that the exhaustive search would include in `ria.partition_ties` is present, with zero missing or spurious elements.
2. **Exact canonical ordering**: Index `i` produces the exact same `JointPartition` as the `i`-th element of the exhaustive tie set in `all_joint_partitions(mechanism, purview)` order; index `0` is always identical (`is`) to the selected winning `RIA` (or `MICE`).
3. **Compact $O(m + p)$ memory**: Storing 4.5 billion co-winners takes a few hundred bytes in memory and on disk (JSON and msgpack).
4. **Lazy iteration & random access**: `iter(ties)` streams in $O(m + p)$ working space; `ties[i]`, slicing `ties[a:b:c]`, `partition in ties`, and `ties.index(...)` execute without enumerating the prefix.
5. **Arbitrary-precision counts**: Exact `ties.count -> int` never overflows `sys.maxsize` ($2^{63}-1$), which `joint_partition_count` exceeds starting around $s + t \ge 25$.
6. **Zero OOM traps across the codebase**: Every existing consumer (`RIA`, `MICE`, `diff`, `relabel`, `display`, `serialize`, `campaign`, `mcp`) operates in $O(1)$ or $O(m + p)$ time without inadvertently materializing a symbolic tie family.
7. **Soundness first**: A symbolic tie family is emitted *only* when a formal binary64 certificate proves both (a) exact loss equivalence on every member of the family and (b) strict separation of every partition outside the family under the active precision and tie-resolution cascade.

---

## 2. Public Container Abstraction: `PartitionTieSequence`

Introduce a frozen, read-only sequence type `PartitionTieSequence(Sequence[RepertoireIrreducibilityAnalysis])` in a dedicated module `pyphi/models/_lazy_ties.py` (re-exported where appropriate):

```python
class PartitionTieSequence(Sequence[RepertoireIrreducibilityAnalysis]):
    """Compact, canonically ordered, lazily iterable view of tied RIAs."""

    @property
    def count(self) -> int:
        """Exact cardinality as an arbitrary-precision Python int."""

    @property
    def partitions(self) -> PartitionFamily:
        """Lazy Sequence[JointPartition] in exact all_joint_partitions order."""

    def contains_partition(self, partition: JointPartition) -> bool:
        """O(m + p) structural membership test without materializing RIAs."""

    def partition_index(self, partition: JointPartition) -> int:
        """Exact 0-based rank in canonical order (raises ValueError if absent)."""

    def __len__(self) -> int:
        """Return self.count (raises OverflowError only if count > sys.maxsize,
        directing callers to .count)."""

    def __iter__(self) -> Iterator[RepertoireIrreducibilityAnalysis]:
        """Yield winner at index 0, then lazily materialize remaining RIAs."""

    def __getitem__(
        self, index: int | slice
    ) -> RepertoireIrreducibilityAnalysis | PartitionTieSequenceSlice:
        """O(poly(m + p)) random access; slicing returns a lazy slice view."""

    def __contains__(self, item: object) -> bool:
        """O(m + p): RIA value equality with winner + contains_partition(item.partition)."""

    def __repr__(self) -> str:
        """Constant-time summary: never iterates the family."""
```

### Materialization & Identity Semantics

- **Winner identity**: `ties[0] is winner` is guaranteed (and the first item of `iter(ties)` is `winner` itself). This preserves `tie is not self.ria` checks in `MICE` and `RIA.ties` deduplication.
- **Zero-copy shared fields**: For every index `i > 0`, materializing `ties[i]` builds a lightweight `RepertoireIrreducibilityAnalysis` sharing:
  - `_repertoire = winner._repertoire` (immutable array reference),
  - `_partitioned_repertoire = winner._repertoire` whenever the family certifies exact zero loss (partitioned repertoire equals unpartitioned repertoire identically; otherwise lazily evaluated via `evaluate_partition`),
  - `_specified_state`, `_mechanism_state`, `_current_state`, `_unit_labels`, `precision`, `_phi`, `_signed_phi`, `_selectivity`, `_reasons`,
  - `_normalized_phi` and `_signed_normalized_phi`: exact `0.0` for zero-loss families (or `signed_phi * normalization_factor(part)` for constant-nonzero families),
  - `_partition_ties = self` (shared sequence reference, zero cycle-building loop!).
- **Dynamic `_state_ties` linkage (critical OOM prevention)**:
  - In `pyphi/models/ria.py:495`, `RIA.set_state_ties(ties)` currently runs:
    ```python
    for tie in self.partition_ties:
        tie._state_ties = ties
    ```
  - When `_partition_ties` is a `PartitionTieSequence`, `RIA.set_state_ties` updates `self._state_ties = ties` (and updates `self._partition_ties._winner._state_ties = ties`) **without** iterating `self._partition_ties`. Any lazily materialized peer `ties[i]` initializes `_state_ties` from `self._winner._state_ties` (or delegates `_state_ties` via a lightweight property/slot read from the sequence's `_winner`), keeping `set_state_ties` $O(1)$ while maintaining identical semantics (`all(t.state_ties == winner.state_ties for t in ...)`).
- **Safe `MICE` wrapper: `MappedMiceTieSequence(Sequence[MaximallyIrreducibilityCauseOrEffect])`**:
  - Currently `pyphi/models/mice.py:308-318` eagerly builds `tuple(type(self)(tie) for tie in self.ria.partition_ties if tie is not self.ria)`.
  - When `isinstance(self._ria._partition_ties, PartitionTieSequence)`, `MICE.partition_ties` returns a `MappedMiceTieSequence(owner=self)` where:
    - `view[0] is self`,
    - `view[i]` constructs `type(self)(self._ria._partition_ties[i])` with `_partition_ties = view`, `_state_ties = owner._state_ties`, `_purview_ties = owner._purview_ties`, `_purview_margin = owner._purview_margin`,
    - `view.count == self._ria._partition_ties.count`,
    - `view.contains_partition(part)` delegates directly to `self._ria._partition_ties.contains_partition(part)`.

---

## 3. Symbolic `PartitionFamily` Hierarchy & Exact `all_joint_partitions` Order

Every symbolic family implements a minimal, pure combinatorial protocol over `(mechanism, purview, unit_labels)`:

```python
class PartitionFamily(Protocol):
    mechanism: tuple[int, ...]
    purview: tuple[int, ...]
    unit_labels: UnitLabels | None

    @property
    def count(self) -> int: ...
    def contains(self, partition: JointPartition) -> bool: ...
    def rank(self, partition: JointPartition) -> int: ...
    def unrank(self, index: int) -> JointPartition: ...
    def __iter__(self) -> Iterator[JointPartition]: ...
```

### 3.1 Canonical Order Reference (`pyphi/partition.py:725-755`)

`all_joint_partitions(mechanism, purview)` yields:
1. **Index `0`**: Complete cut `JointPartition(Part(mechanism, ()), Part((), purview))`.
2. **Outer loop**: `combinatorics.set_partitions(mechanism, nontrivial=True, max_blocks=len(purview) + 1)`.
   - `combinatorics._set_partitions` recurses right-to-left from `mechanism[-1]` back to `mechanism[0]` (as encoded by `combinatorics._set_partition_order`): at each step, the current element first tries attaching to existing blocks `0 .. b-1` in order, then (if `b < max_blocks`) prepends a new block.
3. **Inner loop (`_joint_assignments(purview, k)`)**:
   - For $r \in \{k - 1, k, \min(k + 1, |P|)\}$:
     - For `grouping` in `k_partitions(purview, r)` (Knuth's Gray-code `_f`/`_b` recursion, whose lexicographic key is `pyphi/partition.py:_k_partition_key`):
       - `choices = sorted(map(tuple, grouping))` (prepending `()` if $r \le k$),
       - For `assignment` in `itertools.permutations(choices)` (appending `()` if $r < k$).

### 3.2 Family 1: `AllJointPartitionsFamily` (Solves All 48 `flat` Deferrals)

- **Membership**: Every valid disintegrating `JointPartition` of `(mechanism, purview)`.
- **Count**: `combinatorics.joint_partition_count(m, p)` in $O(m + p)$.
- **Exact ranking & unranking** in $O(m^2 + p^2)$:
  - Index `0` $\leftrightarrow$ complete cut.
  - **Outer mechanism tree**: Build an $O(m^2)$ DP table $D_{\mathrm{all}}(u, b)$ counting completions of `u` remaining mechanism units starting from `b` open blocks (with $b \le p + 1$), where each leaf with $k \ge 2$ blocks carries weight:
    $$W_{\mathrm{all}}(k, p) = S(p, k - 1)\, k! + \bigl(S(p, k) + S(p, k + 1)\bigr)(k + 1)!.$$
    Walking the right-to-left suffix choices ranks/unranks the exact mechanism partition and intra-partition offset in $O(m \cdot \min(m, p))$.
  - **Middle (`r` and `k_partitions(purview, r)`)**: Subtract $S(p, r) \cdot f(r, k)$ to select $r \in \{k-1, k, k+1\}$ (where $f(k-1, k) = k!$ and $f(k, k) = f(k+1, k) = (k+1)!$). Divide/mod by $f(r, k)$ to obtain the `k_partitions` rank and the permutation rank. Walk Knuth's `_f`/`_b` recursion tree using exact Stirling subtree sizes $S(\nu - 1, \mu - 1)$ (new block) and $S(\nu - 1, \mu)$ (each of $\mu$ attachments) in $O(p \cdot r)$.
  - **Inner (`itertools.permutations`)**: Standard Lehmer code / factoradic ranking and unranking in $O(k^2)$.
- **Streaming**: Simply delegates to `all_joint_partitions(mechanism, purview, unit_labels)` from index `0` (or unranks `start` and resumes the tree generators for slices `[start:stop]`).

### 3.3 Family 2: `ComponentPreservingFamily` (Solves All 48 `drivers` / All 14 Remaining Public Deferrals)

#### Structural Representation

Given a fixed direction and state, let each target $i$ have minimal sufficient source support $M_i \subseteq S$ (defined as the smallest subset of sources such that target $i$'s factor $f_i(A)$ equals its intact factor $f_i(S)$ bit-for-bit whenever $A \supseteq M_i$). Partition the bipartite dependency graph on $M \sqcup P$ into:
- **Dependency components** $C_1, \dots, C_d$, each with nonempty mechanism slice $M_c \subseteq M$ and nonempty purview slice $P_c \subseteq P$;
- **Free mechanism units** $F_M = M \setminus \bigcup_c M_c$ (e.g., unused sources in EFFECT direction, or constant/sourceless targets in CAUSE direction);
- **Free purview units** $F_P = P \setminus \bigcup_c P_c$ (e.g., unused sources in CAUSE direction, or constant/sourceless targets in EFFECT direction).

A joint partition preserves every dependency identically iff:
1. It is a valid disintegrating partition in `all_joint_partitions(M, P)` (splits $M$ into $k \ge 2$ nonempty blocks, with at most one nonempty mechanism block assigned empty purview `()`), and
2. For every component $c \in \{1, \dots, d\}$, all units of $M_c$ and all units of $P_c$ lie in the **same** `Part`.

*(Note: when $d \ge 1$, the complete cut breaks every $C_c$ and is excluded. When $d = 0$, the family collapses to `AllJointPartitionsFamily`.)*

#### Exact Membership ($O(m + p)$)

Validate that `partition` is a canonical partition of `(M, P)` with $k \ge 2$ nonempty mechanism parts (at most one with empty purview), map each unit to its part index, and verify that every $C_c = M_c \cup P_c$ is monochromatic under that map.

#### Exact Counting, Ranking, Unranking, and Streaming in `all_joint_partitions` Order

- **Case A — EFFECT direction (or any family with $F_P = \emptyset$)**:
  - Once a permissible mechanism partition of $M$ into $k \ge 2$ blocks is chosen (such that no $M_c$ is split and at most one block consists solely of units from $F_M$), **every** purview unit belongs to some $P_c$ and is uniquely pinned to the mechanism block containing $M_c$. Hence each permissible mechanism partition maps **1-to-1** to a unique valid `JointPartition`!
  - Exact right-to-left suffix DP over `mechanism` in `combinatorics._set_partitions` order:
    - Each unit $u \in M_c$ other than the rightmost element of $M_c$ has a *forced* branch (must join the existing block already containing the rightmost element of $M_c$).
    - The rightmost element of each $M_c$ branches over existing blocks (merging with another component or adopting a free-only block, which converts it into a component-bearing block!) plus opening a new block.
    - Each unit $u \in F_M$ branches over existing component-bearing blocks, an existing free-only block (if one is already open), or opening a new free-only block (only if no free-only block is open yet, enforcing the at-most-one-empty-purview rule!).
    - DP state at position `pos` (from $m-1$ down to $0$) depends only on `(pos, comp_blocks_open, has_free_only_block)` — **$O(m^2)$ states total**!
    - Recovers the exact closed form $N_{\mathrm{effect}} = (2^{|F_M|} - 1) + \sum_{k_d=2}^{d} S(d, k_d)(k_d + 1)^{|F_M|}$, AND provides $O(m^2)$ exact ranking, unranking, and $O(1)$-amortized streaming in exact `all_joint_partitions` order!

- **Case B — CAUSE direction ($F_M = \emptyset$, $F_P$ arbitrary)**:
  - **Outer mechanism tree**: Identical constrained right-to-left suffix DP over `mechanism` ($O(m^2)$ states), where each valid $k$-block mechanism leaf ($2 \le k \le d$) carries exact weight $(k + 1)^{|F_P|}$ (every one of the $k$ mechanism blocks already contains at least one pinned $P_c \neq \emptyset$, so each free purview unit in $F_P$ independently chooses among the $k$ mechanism blocks or the empty-mechanism slot `()`).
  - **Inner purview order** (matching `_joint_assignments(purview, k)`):
    - Splits cleanly into $r = k$ (no unit of $F_P$ assigned to `()`, count $k^{|F_P|}$) followed by $r = k + 1$ (at least one unit of $F_P$ assigned to `()`, count $(k + 1)^{|F_P|} - k^{|F_P|}$).
    - Because every pinned group $G_j = \bigcup_{M_c \subseteq B_j} P_c$ is nonempty and uniquely fixes its block's destination mechanism slot $B_j$, **each valid `k_partitions(purview, r)` grouping yields exactly one valid permutation** in `itertools.permutations(choices)`.
    - **Streaming (`__iter__`)**: A constraint-pruned Knuth `_f`/`_b` traversal yields every valid grouping in exact `k_partitions` order in $O(1)$ amortized time per element, for *any* interleaving of pinned and free unit indices.
    - **Random access (`rank` / `unrank`)**:
      - Whenever every free unit $f \in F_P$ exceeds $\max_j \min(G_j)$ (true for all canonical `drivers` layouts where drivers occupy `0..d-1` and free sources occupy `d..s-1`), the leftmost elements of all $k$ pinned blocks are invariant; Knuth's `_f`/`_b` label assignments on the suffix $F_P$ depend only on `(pos, free_block_opened, dir, parity)`, giving **$O(p \cdot k)$** exact ranking and unranking!
      - When free units precede pinned block minima (general arbitrary indexings), the exact DP additionally tracks which of the $k$ pinned blocks have already been claimed by an earlier free unit ($O(p \cdot k \cdot 2^k)$ states, tiny for $k \le 8$, with a safe fallback to pruned-tree jump/iteration if $k$ is larger).

- **Case C — General mixed ($F_M \neq \emptyset$ and $F_P \neq \emptyset$)**:
  - Handled seamlessly by combining the Case A mechanism DP (tracking `has_free_only_block` $\in \{0, 1\}$; note a free-only mechanism block *may* also be populated by free purview units!) with the Case B inner purview DP. In practice, Phase 1 implements Cases A & B (covering 100% of `flat` and `drivers` plus every sourceless-free decoupled system) and cleanly declines to exhaustive fallback if a mixed case exceeds the DP state cap.

### 3.4 Soundness Certification Inside `_mask_mip`

A symbolic tie family is returned **only** after passing a two-part binary64 certificate that reuses the exact outward-rounded interval machinery in `pyphi/formalism/iit4/_product_bounds.py`:

1. **Exact zero-loss interior check**:
   - Inspect target factor tables `values.factors` (`shape = (t, 2^s)`):
     - For `flat`: verify bit-for-bit that `factors[i, mask] == factors[i, full]` for all $i, \text{mask}$.
     - For `drivers` / `ComponentPreservingFamily`: identify each target's minimal support mask $M_i$ (the intersection of all masks whose factor differs from `factors[i, full]`, then verify bit-for-bit that `factors[i, mask] == factors[i, full]` iff `(mask & M_i) == M_i`, and verify `factors` are strictly positive/normal so intact product == partitioned product bit-for-bit in every parenthesization).
     - Build connected components $C_1, \dots, C_d$ of the bipartite graph `(target i) -- (source b in M_i)` and verify `family.count >= 2` (or `>= 1` for prefix-zero).
2. **Outward-rounded exterior separation check** (for `ComponentPreservingFamily`; vacuously true for `flat` since exterior is empty):
   - Run a 2-state extension of `_product_bounds._extrema`: DP state `(target_idx, k_severed, broken)` where `broken = 0` only uses masks with `(mask & M_i) == M_i` and `broken = 1` activates as soon as any target uses a mask with `(mask & M_i) != M_i`.
   - For every $k \in [\text{first}, st]$ with reachable `broken == 1` interval `[lo_k, hi_k]`:
     - Verify using outward-rounded binary64 bounds (identical to `_product_bounds._endpoints` + `_scalar_log2_ratio` with safety pad) that **every** binary64 value in `[lo_k, hi_k]` produces:
       - raw clamped `phi > 10**-precision` (so no exterior cut can trigger early stopping or tie zero in raw $\varphi$), AND
       - clamped `normalized_phi > 10**-precision` (so no exterior cut can tie `0.0` in the primary criterion of `mip_tie_resolution`!).
   - **Why this is crucial**: Look at **Part II, Counterexample 4** (`16×4` cause `drivers` at `precision=6`): there, exterior cuts losing 1 or 2 drivers have `normalized_phi <= 10**-6`, so they DO tie `0.0` on step 1 and beat `0.0` on step 3! The exterior separation check **detects this automatically and declines**, preserving exact current selection semantics without a single false positive!
   - When certified:
     - `winner` is `family.unrank(0)`,
     - `partition_margin` is certified `0.0` whenever `family.count >= 2` (with `family.unrank(1)` as explicit zero-margin witness),
     - `_evaluate_selection` evaluates `winner` plus deterministic spot-check members (`family.unrank(1)` and `family.unrank(family.count - 1)`) through `queries.evaluate_partition` to double-check bit-exact `phi == 0.0` and `normalized_phi == 0.0`.

---

## 4. Codebase-Wide Integration & Compatibility Audit

Every `partition_ties` consumer in `pyphi/` (audited against `audit/pyphi-2-integration` `38714398`):

| Module & Location | Current Behavior | Required Change for Lazy `partition_ties` |
|---|---|---|
| `pyphi/models/ria.py:133, 504` | `_partition_ties: tuple[RIA, ...]`; `set_partition_ties` coerces `tuple(ties)` | Widen type to `tuple[RIA, ...] \| PartitionTieSequence`; preserve `PartitionTieSequence` without coercing |
| `pyphi/models/ria.py:495` | `set_state_ties` loops `for tie in self.partition_ties: tie._state_ties = ties` | Skip loop when `_partition_ties` is `PartitionTieSequence`; materialized peers read `winner._state_ties` dynamically |
| `pyphi/models/ria.py:526` | `num_partition_ties = len(self._partition_ties) - 1` | Use `self._partition_ties.count - 1` when `PartitionTieSequence` (avoids `sys.maxsize` `OverflowError`) |
| `pyphi/models/ria.py:512` | `RIA.ties` uses `unique_everseen(chain(self._state_ties, self._partition_ties))` | Already lazy! Ensure `ties[0] is self` so winner deduplicates cleanly |
| `pyphi/models/ria.py:628` | `_ties_section()` displays `Row("Partition ties", self.num_partition_ties)` | Automatically $O(1)$ once `num_partition_ties` uses `.count` |
| `pyphi/models/mice.py:67-96` | `_owned_copy()` traverses every peer in `self._partition_ties` | Rebind fresh `MappedMiceTieSequence(owner)` in $O(1)$ instead of iterating |
| `pyphi/models/mice.py:299, 347` | `set_state_ties` & `set_purview_ties` iterate `self.partition_ties` | Skip lazy partition-tie view; materialized MICE peers read `owner._state_ties` / `owner._purview_ties` dynamically |
| `pyphi/models/mice.py:308` | `MICE.partition_ties` eagerly constructs a `tuple` of wrapped `MICE` | Return `MappedMiceTieSequence(self)` when `self._ria._partition_ties` is lazy |
| `pyphi/models/diff.py:233` | `_mip_changed` builds `{t.partition.lex_key() for t in a.ties}` | Check `a._partition_ties.contains_partition(b_part)` (plus finite `_state_ties`) in $O(m + p)$ |
| `pyphi/relabel.py:140` | Drops tie back-references by contract (never reads `ria._partition_ties`) | Already safe ($O(1)$); optionally preserve relabeled `PartitionTieSequence` in a follow-up |
| `pyphi/serialize/_references.py:62, 92` | `TieTable.group` iterates `for peer in members` | Skip symbolic `_partition_ties` in `TieTable`; encode compact tagged `SymbolicPartitionTiesSchema` on `RIASchema` |
| `pyphi/serialize/schema.py:262` | `RIASchema` has `ties: TieTableSchema \| None` | Add optional `symbolic_partition_ties: SymbolicPartitionTiesSchema \| None = None` (`omit_defaults=True`, backward-compatible with v1–v4) |
| `pyphi/serialize/convert.py:727-875` | `_encode_rias`, `_decode_rias`, `_register_mice` | Encode symbolic descriptor once on owner RIA ($O(m + p)$ bytes); keep MICE `_partition_ties` unmaterialized (`None`) on wire; reattach `PartitionTieSequence` on decode |
| `pyphi/campaign/runner.py:318`, `merge.py:151` | Stride evaluation enumerates explicit finite `parts` chunks | Safe today; if campaign adds mask-solver stride mode later, carry symbolic descriptor in `StrideSummary` |
| `pyphi/formalism/iit4/_mechanism_mip.py:1217` | `_evaluate_selection` materializes `tuple(evaluate(p) for p in selection.ties)` | Support `Selection.symbolic_ties`: evaluate `winner` + spot-check samples, attach `PartitionTieSequence`, set `partition_margin = 0.0` |
| `pyphi/mcp/` | Result summary/inspection tools | Audit to ensure summaries read `num_partition_ties` and never call `list(ria.partition_ties)` |

### Serialization Wire Layout (Format 4 Additive Extension)

```python
class AllJointPartitionsTiesSchema(
    msgspec.Struct, frozen=True, tag="symbolic_ties_all_joint"
):
    """Every partition in all_joint_partitions(mechanism, purview) is tied."""
    zero_loss: bool = True


class ComponentPreservingTiesSchema(
    msgspec.Struct, frozen=True, tag="symbolic_ties_components"
):
    """Every partition keeping each (mechanism_slice, purview_slice) component intact."""
    components: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    zero_loss: bool = True


SymbolicPartitionTiesSchema = (
    AllJointPartitionsTiesSchema | ComponentPreservingTiesSchema
)
```

- Stored as `symbolic_partition_ties: SymbolicPartitionTiesSchema | None = None` on `RIASchema` (with `omit_defaults=True`, so existing serialized files are byte-for-byte unchanged and v1–v4 readers remain unaffected when no symbolic ties are present; if released after 2.0.0 final, bump `FORMAT_VERSION` to 5).
- A 4.5-billion-tie `16×8` `drivers` RIA serializes in **< 200 bytes** instead of > 1 TB, and round-trips through both JSON and msgpack with bit-identical `.count`, `.partition`, `[0]`, `[-1]`, `[i]`, `in`, and `diff()`.

---

## 5. Phased Implementation & Verification Plan

1. **Phase 1 — Core combinatorics & sequence container (`pyphi/models/_lazy_ties.py`)**:
   - Implement `AllJointPartitionsFamily`, `ComponentPreservingFamily`, `PartitionTieSequence`, `MappedMiceTieSequence`.
   - Exhaustive parity tests on all small geometries (`2×2` through `5×4`, both directions, contiguous and interleaved unit indices, with/without sourceless units): assert `list(family) == expected_subset_of_all_joint_partitions` in **exact order**, plus `family.unrank(i) == expected[i]`, `family.rank(p) == i`, `family.contains(p)` for every partition in and outside the family, and negative/slice indexing.
2. **Phase 2 — Model, diff, and serialization wiring**:
   - Update `RIA`, `MICE`, `diff._mip_changed`, and `serialize/` (`_references.py`, `schema.py`, `convert.py`).
   - Tests: `RIA.set_state_ties`, `MICE.set_purview_ties`, `MICE._owned_copy`, `a.diff(b)` (both tie-reshuffle `mip_changed=False` and genuine change `mip_changed=True`), JSON & msgpack round-trip on multi-million-tie synthetic families asserting O(1) memory and sub-millisecond runtime.
3. **Phase 3 — `_mask_mip` certification & stress-grid benchmark**:
   - Add `flat` and `ComponentPreservingFamily` detection + 2-state `_product_bounds` exterior separation certificate to `_mask_mip` / `_product_bounds`.
   - Verify **0 regressions** across all small-table exhaustive parity tests, **102 → 6** precision-13 stress-grid deferrals (all 48 `flat` + all 48 `drivers` resolved), and **14 → 0** remaining public precision-13 deferrals with zero `MechanismFallbackWarning`!
4. **Phase 4 is complete under the current selection policy.** All six repeated-driver cases at precision 13 with early stopping now resolve. The first component-preserving partition wins when all earlier cuts are separated from zero in both raw and normalized loss. Cases without this proof still defer.


---

# Part II: Exact-Zero vs. Numerical-Tie Semantics (Open Question & Counterexample Dossier)

> **Status: Open for IIT authors.** No selection semantics have been changed on `mask-mip-product-bounds` or `audit/pyphi-2-integration`. This dossier consolidates five live-verified, self-contained counterexamples (reproduced directly on `38714398` / `mask-mip-product-bounds`) to support an explicit theoretical decision.

## 1. The Core Phenomenon

Let $\tau = 10^{-p}$ be PyPhi's numerical comparison tolerance at `config.numerics.precision = p` (default $p = 13$, $\tau = 10^{-13}$). Under both IIT 4.0 presets (`iit4_2026` and `iit4_2023`), the partition-selection cascade compares candidate cuts as follows:

1. **Minimize clamped normalized loss** $\tilde{\varphi} = \varphi / k$ (where $k$ is the number of severed connections), keeping all cuts within absolute tolerance $\tau$ of the minimum $\tilde{\varphi}_{\min}$.
2. *(System level only)* **Minimize signed normalized loss** among step-1 survivors, within tolerance $\tau$.
3. **Maximize clamped raw loss** $\varphi$ among survivors, within tolerance $\tau$ (`NEGATIVE_PHI`).
4. **Final tie-breaker**: lexicographic cut matrix (`PARTITION_LEX`, systems) or retain all tied cuts in enumeration order (mechanisms).

Meanwhile, when `shortcircuit_sia=True` (the default), the search stops as soon as it encounters a cut whose **raw** clamped loss satisfies $\varphi \le \tau$ (tested via `numerics.is_zero(phi)`), and then runs the cascade over only the **prefix** of cuts visited up to and including that stop.

### Why a Zero Cut Can Lose

Suppose cut $A$ has exact zero loss ($\varphi_A = 0$, hence $\tilde{\varphi}_A = 0$), and another cut $B$ severs $k_B \ge 2$ connections with positive raw loss $\tau < \varphi_B \le k_B \tau$. Then:
- On step 1, $\tilde{\varphi}_B = \varphi_B / k_B \le \tau = \tilde{\varphi}_A + \tau$, so $B$ **ties** $A$ within tolerance.
- On step 3 (`NEGATIVE_PHI`), $\varphi_B > \tau = \varphi_A + \tau$, so $B$ **strictly beats** $A$!
- Consequently:
  - A system with an **exact-zero cut** can report $\varphi_s > \tau$ and qualify as a complex (even with `shortcircuit_sia=True` if $B$ precedes $A$, or with `shortcircuit_sia=False` regardless of order).
  - Toggling `shortcircuit_sia` (or calling `landscape` / `optimize` with a callable, which forces a full comparison to compute a margin) can **flip whether a complex exists**, change distinction counts, and change relation counts.
  - Even on a **complete sweep** (`shortcircuit_sia=False`), relabeling the exact same substrate (permuting unit order) can flip whether a complex exists when two surviving cuts sit on opposite sides of $\tau$.

### Sharp Ambiguity Ceilings (Real Arithmetic, Fixed Specified State)

From independent rational-interval analysis (`zero-trial.md`):

| Cut pool | Contains a literal clamped zero ($\varphi = 0$) | Contains a raw stopping cut ($\varphi \le \tau$) |
|---|---:|---:|
| Ordinary directed system partitions ($n \ge 2$, no total cut) | up to $n(n - 1)\,\tau$ | up to $n^2\,\tau$ |
| All disintegrating joint mechanism partitions ($m \ge 2, z \ge 1$) | up to $mz\,\tau$ | up to $m(z + 1)\,\tau$ |

With early stopping on ordinary directed system partitions ($K = n(n-1)$, $m = K - \lfloor n^2/4 \rfloor$, first stopping cut has raw score $t\tau$), the sharp ceiling is $\tau \max\{(K - 2)(1 + t/(n - 1)),\, K(1 + t/m)\}$. And on a complete sweep with an exact normalized tie on **negative** (preventative) signed losses, the lexicographic tie-breaker can vary the selected signed raw magnitude by a factor up to $(K - 1)/(n - 1)$ across unit orders (reaching $5/2$ at $n = 3$).

---

## 2. Five Live-Verified Counterexamples

All five examples below were executed directly on `audit/pyphi-2-integration` (`38714398`) / `mask-mip-product-bounds` using exact dyadic binary64 TPM entries (zero input rounding error). Every row is indexed in little-endian bit order.

### CE1 — 2-Unit Pair: Exact Zero Defeated Under Both `shortcircuit_sia` Modes

Isolates the tie-resolution cascade completely from early stopping.

- **TPM** ($u = 2^{-43}$, state `(0, 0)`, units `A, B`):

| Input `(A, B)` | `P(A'=1)` | `P(B'=1)` |
|---|---:|---:|
| `(0, 0)` | $1/8$ | $1/2$ |
| `(1, 0)` | $1/8$ | $1/2 + 3u$ |
| `(0, 1)` | $1/8$ | $1/2 + u$ |
| `(1, 1)` | $7/8$ | $7/8$ |

- **Mechanism**: Cutting `B → A` loses exact `0.0`. Cutting both `A ↔ B` ($k = 2$) precedes or competes with `B → A` and loses `1.620858436189844e-13` ($\tilde{\varphi} = 8.104292180949222 \times 10^{-14} \le 10^{-13}$).
- **Live measurements (`iit4_2026`, state `(0, 0)`)**:
  - `precision=13, shortcircuit_sia=True`: $\varphi_s = 1.620858436189844 \times 10^{-13}$, $\tilde{\varphi}_s = 8.104292180949222 \times 10^{-14}$, `complexes = [(0, 1)]`.
  - `precision=13, shortcircuit_sia=False`: **identical** (`complexes = [(0, 1)]`).
  - `precision=14` (either mode): `complexes = [(1,)]` (pair disqualified).

### CE2 — 3-Unit `ABC`: `shortcircuit_sia` Flips Complex Existence, Distinctions, and Relations

Shows how toggling early stopping (or using a public surface like `landscape` / callable `optimize` that disables stopping to compute a margin) alters both $\varphi_s$ and the $\Phi$-structure.

- **TPM** ($a = 1/4, b = 7/8, e = 3 \cdot 2^{-44}$, state `(0, 0, 0)`):

| Row | `P(A'=1)` | `P(B'=1)` | `P(C'=1)` |
|---:|---:|---:|---:|
| `0 (000)` | $a$ | $a$ | $a$ |
| `1 (100)` | $a + e$ | $a$ | $a$ |
| `2 (010)` | $a$ | $a$ | $a + 4e$ |
| `3 (110)` | $a + e$ | $a$ | $b$ |
| `4 (001)` | $a + 4e$ | $a$ | $a$ |
| `5 (101)` | $a + 5e$ | $b$ | $a$ |
| `6 (011)` | $b$ | $a$ | $a + 4e$ |
| `7 (111)` | $b + e$ | $b$ | $b$ |

- **Live measurements (`iit4_2026`, `precision=13`, state `(0, 0, 0)`)**:
  - `shortcircuit_sia=True`: stops at mask 3 (`A` outgoing, exact `0.0`) → $\varphi_s = 0.0$, `complexes = []`, mechanism effect `BC → ABC` has $\varphi = 0.0$ (6 distinctions, 48 relations on fixed candidate `ABC`).
  - `shortcircuit_sia=False`: evaluates `C` outgoing ($k = 2$, $\varphi = 1.456416624502245 \times 10^{-13}$, $\tilde{\varphi} = 0.7282\tau$) → $\varphi_s = 1.456416624502245 \times 10^{-13}$, `complexes = [(0, 1, 2)]`, mechanism effect `BC → ABC` has $\varphi = 2.767760499296718 \times 10^{-13}$ (7 distinctions, 102 relations).
  - Under unit order `BAC`, even `shortcircuit_sia=True` gives $\varphi_s = 1.456416624502245 \times 10^{-13}$ and `complexes = [(0, 1, 2)]` (6 distinctions, 43 relations).

### CE3 — 2-Unit Relabeling: Unit Order Flips Complex Existence on a Complete Sweep

Shows that disabling `shortcircuit_sia` does *not* eliminate near-tolerance eligibility sensitivity: permuting unit indices alone can turn a complex on or off.

- **TPM** ($a = 1/4, b = 3/4, u = 2^{-44}$, state `(0, 0)`):

| Input `(A, B)` | `P(A'=1)` | `P(B'=1)` |
|---|---:|---:|
| `(0, 0)` | $a$ | $b$ |
| `(1, 0)` | $a$ | $b - 5u$ |
| `(0, 1)` | $b$ | $b$ |
| `(1, 1)` | $a - 3u$ | $a$ |

- **Live measurements (`iit4_2026`, `precision=13`, `shortcircuit_sia=False`, state `(0, 0)`)**:
  - Original order `AB`: selects `B → A` → $\varphi_s = 9.22586833098434 \times 10^{-14} \le \tau$, `complexes = []`.
  - Relabeled order `BA`: selects `A → B` → $\varphi_s = 1.537644721831306 \times 10^{-13} > \tau$, `complexes = [(0, 1)]`.
  - Both orders carry the exact same fixed $\Phi$-structure worth $\Phi \approx 0.39455$ bits (2 distinctions, 2 relations); relabeling alone toggles whether that structure qualifies as a complex. Both `shortcircuit_sia=True` and `False`, and both presets, show the same flip.

### CE4 — 16×4 Mechanism (`drivers`): Precision-Sensitive Exact Zero in the Mask MIP Solver

Connects the theoretical question directly to large mechanism searches and Part I's symbolic tie families.

- **Setup**: 16 units, state `(0,)*16`; target $j \in \{0, 1, 2, 3\}$ reads source $j$ (`P = 0.625` if source $j$ is ON, `0.125` if OFF); remaining columns `0.5`. Query: `Direction.CAUSE`, mechanism `(0, 1, 2, 3)`, purview `(0, ..., 15)`, pinned all-OFF specified state.
- **Live measurements (`shortcircuit_sia=True`, identical under both `iit4_2026` and `iit4_2023`)**:
  - Ordinary sweep evaluates **37** rows (`0..36`), hitting the first exact zero at row `36` (`phi = 0.0`).
  - `precision=13`: primary survivors = `[36]`, final ties = `[36]`, selected $\varphi = 0.0$, $\tilde{\varphi} = 0.0$, `margin = None`.
  - `precision=6`: primary survivors = `[18, 30, 34, 36]`, final ties = **`[18, 30, 34]`**, selected $\varphi = 2.845482939540407 \times 10^{-5}$, $\tilde{\varphi} = 6.774959379858112 \times 10^{-7} \le 10^{-6}$, `margin = None`.
  - With `shortcircuit_sia=False` at `precision=6`, the full competition discards all `348,524,008` exact-zero partitions in favor of **`12,370,560`** partitions losing two drivers ($\varphi \approx 5.690965879080813 \times 10^{-5}$).

### CE5 — 3-Unit Weak Strictly-Positive Control vs. 10× Control

Separates a **literal-zero-only** veto from a **raw-tolerance** veto.

- **TPM** (from `zero_trial.py`, $u = 2^{-43}$, state `(0, 0, 0)`):
  - For row $x \in \{0, \dots, 7\}$ and target $j \in \{0, 1, 2\}$ with $i = (j - 1) \bmod 3$, $k = (j + 1) \bmod 3$: $P(j'=1 \mid x) = 1/4$ if $x_i = 0$, else $3/4$ if $x_k = 1$, else $1/4 + d_i$.
  - `weak`: $d = (4u, 12u, 12u)$ — **no cut has exact zero loss** (smallest raw loss is strictly positive, $0.8683\tau$).
  - `control`: $d = (40u, 120u, 120u)$ (10× increments).
- **Live measurements (`iit4_2026`, state `(0, 0, 0)`)**:

| Fixture | `prec=13, sc=True` | `prec=13, sc=False` | `prec=14` (either) |
|---|---|---|---|
| `weak` | $\varphi_s = 8.68317 \times 10^{-14}$, `complexes = []` | $\varphi_s = 2.60495 \times 10^{-13}$, `complexes = [(0, 1, 2)]` | $\varphi_s = 8.68317 \times 10^{-14}$, `complexes = [(0, 1, 2)]` |
| `control` | $\varphi_s = 8.68317 \times 10^{-13}$, `complexes = [(0, 1, 2)]` | $\varphi_s = 8.68317 \times 10^{-13}$, `complexes = [(0, 1, 2)]` | $\varphi_s = 8.68317 \times 10^{-13}$, `complexes = [(0, 1, 2)]` |

---

## 3. Policy Options for the IIT Authors

| Policy | Rule | CE1 (2u exact 0) | CE2 (3u exact 0, sc flip) | CE3 (2u order flip) | CE4 (16×4 prec 6) | CE5 (3u weak > 0, sc flip) | Preserves `sc=True` vs `False` eligibility? |
|---|---|---|---|---|---|---|---|
| **A. Current cascade** *(status quo)* | Minimize $\tilde{\varphi}$ (tol $\tau$) $\to$ maximize raw $\varphi$ (tol $\tau$) | Positive (`AB`) | Flips (`[]` vs `ABC`) | Flips (`[]` vs `AB`) | Positive (`2.85e-5`) | Flips (`[]` vs `ABC`) | No |
| **B. Literal exact-zero veto** | If any candidate has clamped $\varphi = 0$, restrict pool to $\varphi = 0$ cuts | Zero (`B`) | Zero (`[]`) | Still flips | Zero (`0.0`) | **Still flips** (`[]` vs `ABC`) | No (fails on CE5) |
| **C. Raw-tolerance veto** | If any candidate has clamped $\varphi \le \tau$, restrict the pool to these cuts | Pair ineligible (`B`) | Ineligible (`[]`) | Pair ineligible in both orders | Ineligible | Ineligible in both modes at precision 13 (`[]`) | Yes, for a fixed specified state |

Eligibility and the reported witness are distinct decisions. Under C, CE5
still has a strictly positive raw loss. It falls within tolerance, so it is
ineligible even though its raw value is nonzero. The policy alone does not
determine which witness, signed value or tied alternatives an early stop
must report. CE4 concerns a mechanism and CE1–3 and CE5 concern systems.

### Questions for the Authors

1. **System & mechanism eligibility**: Should a partition with $\varphi = 0$ (Policy B) or $\varphi \le \tau$ (Policy C) rule out any positive-$\varphi$ survivor, or is Policy A's normalized-first cascade the intended numerical rule (accepting that `shortcircuit_sia=True` is an approximation near $\tau$)?
2. **Scope symmetry**: Should systems (`sia_tie_resolution`) and mechanisms (`mip_tie_resolution`) follow the same rule?
3. **Witness identity & signed values**: Under Policy B or C, when multiple zero/near-zero cuts exist, how should the winning witness and its `signed_phi` (which can be strictly negative under preventative causes) be selected?
4. **Early stopping.** Does the search need to preserve every tied witness and signed value when the selected state is ineligible, or is the first witness sufficient?
