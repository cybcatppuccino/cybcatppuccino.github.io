# V49 modular-form normalization and quadratic-field matching

## Inputs and scope

- `rfp_V48.zip`: 18,179 models; 2,283 models over Q and 2,198 over quadratic fields (1,653 independent degree-two records).
- `wt4.zip`: 4,020 rational-coefficient weight-4 newforms, trivial character, exported levels 1–3000. Coverage is the supplied forms, not an assertion of completeness beyond those data.
- `wt4dim2.zip`: 3,444 distinct weight-4 classical newform Galois orbits of coefficient degree 2, exported levels 1–2500, including nontrivial character. Overlapping rows are deduplicated by label. These data are traces of the Galois orbit, not individual eigenvalues.
- SHA-256 digests are in `v49-source-hashes.txt`. Some original text records lack closing brackets and have trailing commas; the parser strips separators, preserves the true trace-vector lengths, and was rerun after a parser correction. The canonical mapping, Q matches, and both degree-two candidate lists were identical.

## Round 1: rational coefficients

For forms f and g, at every shared good prime p represented in both input trace vectors, require |a_p(f)|=|a_p(g)|, and then find a single quadratic character chi_D with a_p(f)=chi_D(p)a_p(g). The squareclass support is contained in the prime factors of the product of their levels, since twisting an unramified two-dimensional representation by a ramified character makes it ramified. All shared nonzero good prime traces are tested (at least 20). The canonical label is the smallest numerical level, then the character-orbit and newform-orbit indices (a,...,z,aa,...). The resulting mapping is idempotent: each representative maps to itself. This is a finite-trace equivalence search, not a Sturm-bound or Galois-representation proof of every equivalence.

The old model twist is composed with the character between the old and new canonical labels, then reduced to a fundamental discriminant. Each changed or retained in-source association is checked against all available original model traces at primes where the new form and twist are unramified. CM self-twists can make D nonunique; retaining/composing an already valid D avoids unnecessary changes.

4,020 input forms give 1,356 experimental classes (2,664 non-representatives). 2,141 previously labeled Q models were checked successfully, 10 changed labels and D, none contradicted the reference trace data. Six existing labels (five 3456.4.a.a, one 2700.4.a.j) were absent from the supplied exports, and no alternative match was found. Retain these as legacy labels, not newly verified labels. The 136 previously unlabeled Q models were searched, without a new match under the adopted constraints. Q-model labels fall from 259 to 252 distinct labels; 2,147 Q models remain labeled. See `v49-degree1-changes.csv` and `v49-degree1.json.gz`.

Example: 54.4.a.c = 54.4.a.b tensor chi_-3 in the supplied trace data. Old twist -4 becomes 12; old twist 12 becomes -4; old twist 1 becomes -3. Likewise 54.4.a.d = 54.4.a.a tensor chi_-3. The original model trace arrays are not rewritten.

## Round 2: quadratic model fields

Let K be the declared common quadratic field. At split primes the restriction of a rational-coefficient classical eigenform has a_P=a_p. At inert primes it has a_(p)=a_p^2-2p^3 (trivial character). For a degree-two coefficient field and nebentypus epsilon, it has a_(p)=a_p^2-2 epsilon(p)p^3. A quadratic twist over K multiplies these predictions by the quadratic residue character at P, not necessarily the restriction of a rational Kronecker character.

The supplied dimension-two trace vector is T_n=Tr(a_n), not a_n. For a potential rational restriction, the coefficient conjugation must be the inner twist by chi_K. The determinant after restriction is trivial only for trivial nebentypus or epsilon=chi_K (with an even character for weight 4). Character-orbit indices are reconstructed using the LMFDB character-orbit ordering (order first, then lexicographic trace vector, including odd characters). At split primes the rational coefficient must be T_p/2; rationality is checked via 2 T_(p^2)=T_p^2-4p^3 or T_(pq)=0 with a nonzero anti-invariant inert coefficient a_q. At inert p the anti-invariant case T_p=0 gives a_(p)=T_(p^2)/2-epsilon(p)p^3. All available coprime trace entries with chi_K(n)=-1 must vanish. These are finite-data inner-twist checks, not a proof of an identity of automorphic representations. A candidate with an unchecked split coefficient in the original comparison is excluded. Reference: LMFDB trace form definition, https://www.lmfdb.org/knowledge/show/cmf.trace_form ; CMFs character-orbit trace ordering, https://github.com/JohnCremona/CMFs .

For each record all degree-one-coefficient labels are considered before degree-two-coefficient labels. In each category candidates are sorted by numerical level and LMFDB orbit order. All original usable good-prime-ideal traces must agree in absolute value, with at least 12 prime ideals and 8 distinct rational primes. The two conjugate split traces must have equal absolute value. A source-level prime is excluded from this unramified test; where the model has a trace there, the missing local comparison is explicitly recorded.

For candidates passing absolute-value screening, search genuine quadratic characters. The support S contains primes over 2,3, the source level and rational primes at which an original model ideal trace is unavailable. PARI/GP bnfinit and bnfsunit generate S-unit squareclasses; for the cyclic nontrivial class groups encountered, the kernel of the S-prime class-parity map and global 2-torsion virtual units are used. There are 97 field/support groups, each computed successfully, with at most 10 generators. At each odd good prime ideal, the valuation must be even and the normalized local unit supplies the quadratic sign. A rational twist is preferred when available; otherwise a concrete delta in Q(alpha) represents K(sqrt(delta)). All compared signs must agree with one squareclass. Some characters are not uniquely distinguishable by the available traces; one matching representative is recorded, with alternative counts in the audit. The selected label is minimal among the tested, signed-matching candidates, not a universal minimum over unprovided forms or arbitrary unknown ramification support.

Initial signed candidates: 458 independent records. Recomputed 2,899 additional traces beyond the old norm bound using the V48 finite-field stalk-sum kernel, with exact arithmetic. G02748 and G02754 were rejected (8 disagreements; all four initial absolute-value candidate labels fail new traces). The remaining 456 records passed all 2,887 of their additional trace checks. 21 retained records (42 models) have one model trace at a ramified prime of the source level for which the local representation was not checked; they are labeled as experimental unramified matches, not complete local confirmations. Three absolute-value candidates failed the character test and were not assigned labels.

Final degree-two results: 285 independent records / 318 models use a rational-coefficient classical source; 171 records / 182 models use a degree-two-coefficient classical source. There are 98 distinct labels in degree two, of which 72 have coefficient degree one and 26 have coefficient degree two. 1,698 models remain unlabeled. No genuine Hilbert or Bianchi labels are assigned in this release, per scope. No modularity proof or exact conductor computation is implied by the finite trace matching.

## Reproduction

The files `v49-*.py` retain the actual computation algorithms. In a separate working directory (not inside an installed V49 site), extract the original V48 archive to `rfp/`, place the two supplied ZIPs in its parent directory as `wt4.zip` and `wt4dim2.zip`, and copy the eight Python scripts from the audit directory, removing the `v49-` prefix. Python dependencies: numpy and sympy. Set `GP` to the supplied PARI/GP executable; compile the original `rfp/audit/trace.cpp` with `g++ -O3 -std=c++17 rfp/audit/trace.cpp -o trace` and set `TRACE` to its executable path if not `./trace`.

Run in order:

```
python match.py
python scan2.py
python refine2.py
GP=/path/to/gp python twist2.py
TRACE=./trace python extra.py
```

The generated `canon.json`, `qmatch.json`, `d2match.json` and `extra.json` contain the pre-update evidence. `apply.py` is the data-shard update script (requires original inputs in the indicated locations and the eight scripts in the working directory). `v49-twists.gp` records the actual GP squareclass calculation input; the final data are in `v49-degree1.json.gz`, `v49-degree2.json.gz`, `v49-form-equivalence.json.gz`, `v49-extra-traces.json.gz` and the two CSV reports. The application does not load these audit files. The UI patches and consistency tests are included in V49.
