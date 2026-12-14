V45 — explicit equations, low-degree height reduction and prime-ideal traces

Open index.html locally in a current browser, or serve the extracted directory as a static website. No server-side GP is required. For HTTP testing run python serve.py. The catalogue index is loaded when the catalogue is opened; equation and trace shards are loaded only on model disclosure. The layout, theory and explicit equation presentation follow V44. N_i and J_i are not stored or calculated by the catalogue. The default ordering within each field degree, category, incidence and profile uses measured maximum and total coefficient heights for degrees 1–4; otherwise it uses expression complexity.

The 5,463 degree 1–4 records were processed by PARI/GP. Accepted transformations have a common base matrix and independent constant quadratic scalings, checked exactly in the number field. A second pass at 80 decimal digits verified height monotonicity, transformed equations, and the explicit colored fiber factors of every targeted record. Degree >4 records were retained unchanged from V44.

Field-degree certificates: for the ordered pair, group the homogeneous singular-fiber factors by the ordered Kodaira type pair. These factors and the two binary quartics/sextics are defined up to scalar under a common GL2 transformation. Their transvectants give covariant lines. Three distinct lines define an equivariant projective frame. In that frame the leading nonzero coefficients of A and B normalize the independent constant scalings (for A=0 or B=0 normalize the nonzero form). Thus the normalized coefficients are invariants of the geometric ordered pair. When two lines suffice only to fix 0 and infinity, eliminate the remaining diagonal action using the integer weights and Bezout; no extraction of a root is needed for the invariant coefficient expressions. Absolute transvectant ratios are another available invariant. Each nonrational degree 2–4 record has a witness whose primitive minimal polynomial has the original field degree. Any number field over which both ordered surfaces can be written with a common base must contain this invariant value, so its degree is at least the witness degree. This proves the lower bound for the ordered pair, not a descent assertion for an unordered object in which Galois may exchange the factors. The witness is evaluated again on the final equations by audit/verify_low.py. Since the current equations have that degree, their ordered coefficient field degree is minimal. No degrees changed.

Frobenius traces: at rational primes p<99 and quadratic prime ideals above rational primes p<99, the listed trace is Tr(Frob | H^1(P^1,j_*(V1 tensor V2))) with geometric Frobenius convention. For a quadratic field the labels (p, alpha-r) specify the residue of the declared alpha, while (p) at an inert prime has residue field F_{p^2}, with alpha satisfying H mod p. Traces are integers, not algebraic-number coefficients. At p>=5 a square rescaling makes the chart integral; the reduction of the colored support must be squarefree and disjoint, with the same Kodaira valuation conditions, and both discriminants must be exhausted. The local invariant-stalk traces are computed by finite-field point counts, nodal signs and averaging tame cyclic inertia for potentially good fibers. The parabolic trace is minus the stalk sum plus the H^0 and H^2 terms. Cases B and D have global invariant corrections; D uses the sign of the Frobenius action on the geometric Hom line, checked on common smooth fibers. The absolute bound 2 q^(3/2) is checked. Direct calculation is not certified here at p=2,3. A dash denotes unavailable, not zero. Rational values inherited solely by an unramified exact quadratic-character transport are marked in trace_status and in the table tooltips. The existing modular-form labels, where present, are transported with the corresponding quadratic discriminant; they are not a new modularity search.

Verification: run python verify_data.py to validate the full database and traces structurally. Run node tests/test_runtime.cjs for the catalogue/lazy-loading/detail runtime tests (simulated DOM). For the exact GP equivalence and degree witness verification against V44: python audit/verify_low.py /path/to/V44_rigid_fiber_products_18179_explicit_height.zip --gp /path/to/gp. Optional --limit N. Audit shards contain the individual certificates and height comparisons. audit/trace.cpp is the finite field trace kernel. The webpage does not load audit files.

V46 additions
-------------
The default displayed equations are exactly the V45 equations. For models with a shorter explicit representation, the Compact checkbox at the left of each surface title independently selects it. The extra parameter definitions appear in Common number field when needed, and Copy field setup follows the displayed equations. PARI/GP uses Gamma for gamma (gamma is a built-in function). The optional compact shards load only when requested. No twists, field changes, coordinate changes, or trace changes are made by the switch.
Galois conjugates identifier lists the numeric suffixes within the same fiber configuration, including the current model. The orbit audit records shared-field grouping, characteristic-zero canonical fingerprints, and modular lower-bound exclusions. This grouping is geometric, not an assignment of each catalogue rank to a specific complex embedding or a comparison of arithmetic twists.

V47 additions
-------------
The original V46 record shards, field generators, twists, singular-fiber positions, Frobenius traces and Galois identifiers are unchanged. The optional Compact expressions have been improved for 2,776 records, with independent exact GP equality checks. These are representation improvements, not changes in Weil height. There are 5,437 records with optional compact expressions in total. Both independent switches default to off. The search index includes small geometry flags and Hodge numbers, without loading any equation shards. Degree options are initialized before index loading; Reset filters explicitly clears all filter values and restores surface exchange and degree ordering. Semistable means that all singular fibers are multiplicative. Semisimple local monodromy means that each local monodromy of each surface is diagonalizable, not that the global local system is semisimple.

The resolution status refers to smooth crepant resolutions of the fiber product of relatively minimal smooth surfaces over C, not arbitrary resolutions (which exist projectively in characteristic zero). Local classification and Euler/component formulas: Burek--Cynk, arXiv:2609.12522, Table 1 and Proposition 5.2, https://arxiv.org/abs/2609.12522. The catalogue incidence cases give the rank of the geometric generic Hom. Hodge numbers use the component formula, Shioda--Tate and Euler characteristic. For analytic crepant resolutions of this projective product the Moishezon property and the ddbar lemma give the corresponding Hodge decomposition; CY-type is used in the sense of trivial canonical bundle and h^1(O)=h^2(O)=0. A separate column distinguishes projective CY threefolds. V47 left 34 global projectivity cases for further analysis; V48 supersedes those entries with the divisor-class arguments in audit/v48-projectivity.md. The classification and its reasons are in the geometry audit. The Hodge values for the analytic resolutions use the indicated local resolutions and are not numerical point-count estimates. This is not a claim to have independently constructed every global resolution.

V47 verification: python verify_data.py and node tests/test_runtime.cjs. The latter exercises the actual data loader, degree and reset filters, new geometry filters, Hodge displays and compact switching using a simulated DOM. A real Chromium navigation was blocked by the sandbox policy, so no real browser or deployed-server performance measurement was obtained. The V47 audit GP and Python files record the research algorithms; some are sandbox research scripts with dependencies on intermediate input files and are not standalone reproductions. 290 candidate searches timed out, and 82 short records were skipped; previous expressions remain intact.

V48 additions (current release; supersedes earlier Compact and geometry UI descriptions)
-------------
The database contains 18,179 models and exactly three crepant-resolution statuses over C: 161 Projective, 18,017 Yes but not projective, and 1 No. Of the former 34 pending models, 25 are classified Projective and 9 Yes but not projective. The global divisor-class proof, its hypotheses, and references are in audit/v48-projectivity.md. PARI/GP verifies exact isogeny identities for all 16 affected case-D models; see audit/v48-isogeny-check.json. The new mathematical arguments are independent derivations, not externally refereed. Other V47 classifications and all Hodge numbers are retained.
Compact is a single shared switch below the E_i equation and above both surfaces. It is present only for the 2,269 record variants that introduce at least one new intermediate parameter beyond the default field definitions (8,024 models). The 3,168 other compact records (8,156 models) have been removed from the compact data shards and map; model availability flags are synchronized. Historical audit counts describe earlier releases, not the current number of available variants.
Is defined over Q with modular form filters by the exact weight-4 modular-form label already stored in the original records. There are 259 distinct labels covering 2,147 degree-one models; selection excludes all higher-degree models. These are existing label/twist associations, not newly inferred modularity or a new LMFDB search. Any leaves the model filter unrestricted.
Mobile-only CSS uses smaller text, compact controls and horizontal scrolling for oversized formulas/numeric values rather than breaking them. Desktop styling and the introduction are otherwise unchanged. The full structural and simulated DOM runtime tests passed. Actual Chromium file navigation was blocked by the sandbox administrator policy; no real-device visual verification is claimed.
To verify the exact modular correspondences: python audit/v48-verify-isogenies.py /path/to/gp. To validate database consistency: python verify_data.py. To test the actual JS code in a simulated DOM: node tests/test_runtime.cjs.


V49 additions (current release; supersedes V48 modular-label search)
-------------
Only modular-label metadata, the modular-label filter, and the corresponding degree-two detail table have changed in the application. The equations, field generators, original Frobenius trace arrays, Compact representations, model counts, geometry and Hodge metadata and CSS are unchanged. Search is now called "with modular form" and includes degree-one and degree-two models carrying an modular-form label. There are 299 distinct selectable labels, covering 2,647 models (2,147 degree one and 500 degree two). The separate field-degree filter remains independent.
The supplied wt4.zip and wt4dim2.zip are classical newform trace exports, respectively 4,020 rational-coefficient forms and 3,444 degree-two coefficient-field Galois orbits. They are not Hilbert/Bianchi databases. The experimental matching method and limits are described in audit/v49-modularity.md. All matches over quadratic fields are candidates for a base change of a classical newform, possibly quadratically twisted over K. The label is the label of the classical source, not a Hilbert/Bianchi label. A rational D means the Kronecker character restricted to K; a nonrational delta means the quadratic extension K(sqrt(delta))/K. Equivalent twists may be nonunique.
The detailed model lists and old/new rational labels are in audit/v49-degree2-matches.csv and audit/v49-degree1-changes.csv. Compressed JSON files preserve the comparison evidence. See audit/v49-summary.json for totals. Six pre-existing rational labels are outside the supplied export; they have been retained without claiming revalidation. The new degree-two associations are experimental, not a proof of modularity or conductor.
Validation: python verify_data.py and node tests/test_runtime.cjs passed. The latter uses a simulated DOM, not a physical mobile device. See audit/v49-modularity.md for the reproduction commands.

Hilbert / Bianchi R1–R8 catalogue extension
-------------
The catalogue now displays 632 model associations (364 Hilbert, 268 Bianchi, including 8 R8 Bianchi models) under 115 local reference labels: H.sqrtD.N.a or B.sqrt-D.N.a. The suffix is assigned deterministically by reference ideal factorization and original source label within a field and norm; labels are local reference eigensystem identifiers, not LMFDB identifiers or a proof of distinct minimal-level newforms. All previous 299 classical labels remain and the new labels are appended. The original catalogue size, equations, fields, styles, and Frobenius tables are unchanged. The candidate heading and the eight requested rows are the only new detail UI. R8 is treated identically by the UI and search; the original mathematical certification status is retained in GP source data.
GP / Copy GP use the same lazy-loaded text. All 115 reference levels, ordinary class numbers and reference ray groups were recomputed with the supplied PARI/GP binary; all available Hecke eigenvalues and matched trace records are retained. Full vectors are available for all 115 reference labels (17 reconstructed in characteristic zero from the supplied quaternionic algorithms). In this compact release, 59 labels retain selected computed operator matrix blocks. Large dense blocks have been omitted to save space; full eigenvectors and original eigenvalues are retained. Archived finite-characteristic matrices are identified separately from characteristic-zero matrices and may use a different basis from the archived eigenvector. The GP data identify the original reference eigensystems; they do not independently reconstruct all omitted matrices or create native PARI automorphic-form objects.  R8 includes the original complete principal operator coset inputs and full-vector certificates, not dense matrices. No independent Atkin–Lehner eigenvalues were located in the matched packets; these are not fabricated. For 126 of the 128 distinct field/twist pairs the finite conductor and ray group data were precomputed; the two very large original squareclass representatives are preserved and GP contains the computation command, not a fabricated precomputed result. Class number and level norms use the original RFP quadratic generator. These finite-trace associations and original R8 candidate certificates do not themselves constitute proofs of modularity, newness or minimal conductor.
Validation: python verify_data.py and node tests/test_runtime.cjs pass; all 115 GP payloads were executed with the supplied PARI/GP, with the expensive ray computation omitted only for the two large representatives. All 632 model IDs, 115 label mappings and archived signed trace comparisons were checked. The JS runtime tests exercise all new search options and GP disclosure/copy via a simulated DOM, not a physical browser.

Compact release: GP and Copy GP occupy a separate left-aligned row below Quadratic twist. 2,986 additional exact reference-form/prime-ideal eigenvalues were computed for 113 labels using the supplied Hecke algorithms and checked against existing eigenvalues. The target is rational primes below 200; some split primes over Q(sqrt(2)) (191, 199) and Q(sqrt(5)) (149, 151, 179, 181, 191, 199) were not completed because of PARI enumeration limits. The two R8 labels over Q(sqrt(-15)) retain their previous data without extension. See audit/hb-compact-summary.json for counts. No additional geometry data were changed.


Classical rational newform targeted search (round 11)
--------------
The degree-one Parabolic Frobenius section includes 19 additional models matched to six rational weight-4, trivial-character reference eigensystems at levels 3018, 3054 (two distinct twist classes), 3132, 3240 and 3930. The signed quadratic twists agree at all 412 available original good-prime traces. Their local labels use N.4.a.?j; at a level with more than one selected reference eigensystem, ?j follows first-discovery order. The six legacy associations at levels 2700 and 3456 are retained and relabeled 2700.4.a.?1 and 3456.4.a.?1; their old twist values are unchanged and were not revalidated in this round.

The extension into levels 4001--6000 found no additional trace matches in the completed screens. A mod-101 modular-symbols sieve completed 96 level/group tests across levels 4056, 4140, 4284, 4368, 4428, 4572, 4788, 4940, 5148, 5220, 5460 and 5580, with no surviving candidates. PARI/GP exact rational-newform searches at levels 4032, 4116, 4320, 4500, 4860 and 6000 found respectively 52, 0, 8, 0, 0 and 0 rational newforms; none matched the target traces. At level 5292, mfinit completed with newspace dimension 164, but mfsplit did not finish within 7.5 minutes. Candidate levels were prioritized using source bad-prime support and newspace dimension; this was not an exhaustive search of every level or every possible twist support. A negative finite-field screen is not treated as a global nonexistence proof.

The record payload changes are limited to modular-form label and quadratic twist D; the original Frobenius trace arrays and all other model data are unchanged. See audit/classical-round11-summary.json, audit/classical-round11-label-twist-changes.csv and audit/classical-round11-search-levels.csv.

Classical round 12 (levels 2500–3000): G00914 -> 2604.4.a.?1, D=1. Exact rational newspace at level 2604, 20 stored traces and 21 independently computed higher-prime geometric traces match with signs. Higher-prime traces and all coverage evidence are audit-only. No changes to original traces, UI source, or other labels. See audit/classical-round12-summary.json and search-levels CSV for incomplete coverage. Local ?j labels are provisional.

Round 14: merged three analytic experiments and recomputed geometric bad-prime / collision / valuation screening from elliptic-surface equations. 93 new model labels (46 distinct provisional local newform identifiers); 23 rational models remain unlabelled. All classical matches now include a full untwisted Modular form trace row at the 25 rational primes p<99, including source bad primes. Degree-two coefficient fields use Galois-orbit traces, repeated at underlying rational prime columns, not base-change prime-ideal traces. Candidate associations and geometry estimates are experimental, not proofs. See audit/classical-round14-summary.json, all116 CSV, bad-reduction CSV, label-twist changes, form trace data and reproduction archive.

Round 26: geometric isogeny catalogue (Model information / Isogeny)
-----------------------------------------------------------------
All 5,483 orbit entries now have an Isogeny subsection. The previously
certified 2,872 geometric classes and 991 classes on the rational subcatalogue
are unchanged. Each listed key consists of source orbit, target orbit, ordered
cyclic degrees, and possible exchange of the factors. Trivial (1,1) self-maps
without a CM factor, including automorphisms, and arbitrary scalar
multiplications are not separately listed. Isotrivial CM factors are marked;
the CM degree sentinel is shown as 1 (CM), the geometric degree-one
representative, rather than as a degree-zero isogeny. Additional CM
endomorphisms are not exhaustively enumerated.

The Compare/Hide button expands/collapses a table of the actual paired Kodaira
fiber types, with root multiplicity, for each distinct certified correspondence
of fiber types. Target pairs are in mapped source-factor order; the surface
correspondence column identifies their order in the target representative.
For orbit entries whose displayed record differs from the proof representative,
the source orientation is transported only when uniquely determined by the
fiber-type signature; otherwise the representative order is explicitly
identified. No identification of individual complex Galois embeddings is
asserted. Root counts are grouped by identical paired Kodaira types, not by
an arbitrary ordering of roots of the support polynomials.

Of 21,371 displayed directed keys, 21,250 are individually certified and
121 remain finite-field candidates. All certified class-level targets are
listed. 49 distinct unordered orbit pairs still have composition-only proof
rather than an individual direct degree certificate. Candidate rows use a
Status button and never fabricate an exact fiber comparison. New targeted
characteristic-zero proofs certified 639 formerly candidate directed keys
(549 new witnesses, 548 recorded constant twist pairs). Exact homogeneous
support intersections were checked by PARI/GP for 14,916 witnesses, including
points at infinity, with no failed checks. These support checks supplement
the isogeny proofs; equality of support alone does not prove an isogeny.
The exact fiber correspondences yield 21,358 displayed comparison variants.

The ten new compressed shards and small orbit map use the original offline
lazy loader. Original model equations, geometry/field records, orbit IDs,
modular labels, traces, introduction and search filters are unchanged.
See audit/round26-isogeny-reproduction.zip for prior input tables, new proof
logs, exact-support scripts and matrices, generation code, and validation
reports. Run `python tests/verify_isogeny.py` for a complete new-data audit
and `node tests/test_runtime.cjs` for the existing and new interaction tests.
The old verify_data.py has an inherited stale Hilbert/Bianchi count assertion
at line 186, which also fails on the unmodified Round 23 input; this unrelated
assertion and the underlying data were not changed in Round 26.

Round 27: completed all Round 26 isogeny degree keys
-----------------------------------------------------
All 121 remaining directed keys (70 independent degree conditions, including
19 self keys) now have characteristic-zero witnesses. Each new witness was
independently checked from the original Weierstrass equations and its exact
field embedding/PGL matrix: both modular polynomial identities, all
homogeneous Kodaira support intersections (including infinity), and the two
constant differential/Kummer ratios. 88 distinct newly recorded witnesses,
all 88 checks passed. The 49 previously composition-only distinct orbit pairs
now have direct degree certificates as well. The scope remains the finite
cyclic/CM representative catalogue of Round 26, not an enumeration of all
scalar multiples, CM endomorphisms, or individual complex Galois embeddings.

All 21,371 directed keys now have exact fiber-pair comparison tables; 601
are self keys. 21,479 comparison variants and 15,004 verified witness IDs.
There are zero unverified isogeny degree keys in the Round 27 UI. Only the
candidate-specific Isogeny messages, badges, Status button and disclosure
branch were removed. The normal Compare/Hide controls, table columns,
default collapsed state, representative-orientation notes, and all other
UI/data are retained. The 5,483 orbits, 18,179 Geometry entries, 2,872 global
classes and 991 rational-subcatalogue classes are unchanged.

See audit/round27-isogeny-reproduction.zip for the targeted search, exact
certificate data, independent GP checks, twist ratios, alignment matrices,
rebuild scripts and verification report. The historical Round 26 reproduction
archive remains unchanged. Run python tests/verify_isogeny.py and
node tests/test_runtime.cjs. The inherited unrelated verify_data.py assertion
noted above is unchanged.
