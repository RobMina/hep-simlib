# Response and interaction libraries: one core, one vocabulary

Every tabulated, pooled or fitted artifact that a fast stage loads and queries in place of a simulation step is a
**library**: optical photon tables, a calorimeter digi response or shower library, tracker response tables and row
pools, albedo and delta-ray libraries, a flash response, geometry-portable interaction banks, beam tables. Each
subsystem keeps its own libraries in its own package. All of them are
built on the shared core `hepsimlib.library` and follow the conventions below, so that a library can be checked,
cited, distributed and compared in the same way whichever subsystem owns it.

The core is NumPy and the standard library only; the JAX helpers import JAX when called. Modules:

| Module | What it holds |
|---|---|
| `hashing` | canonical JSON, file sha256, array content hash, short digests |
| `fingerprint` | content fingerprint and read-only freezing of an in-memory setup |
| `axes` | `Axis` (key, unit, frame, edges, out-of-domain policy), `Grid` (row-major cells), NumPy and JAX bin lookup |
| `domain` | `OutOfDomain` (loud refusal) and `DomainCounter` (declared clips and fallbacks, counted) |
| `manifest` | the manifest schema and its checks |
| `store` | `.npz` files with an embedded or sidecar manifest; `load()` and `verify()` check everything they can |
| `registry` | shipped names, registry JSON, release assets and the download cache |
| `dtypes` | the float32/float64 compute policy and device copies |
| `fidelity` | status levels, metrics, criteria, validation records and the performance entry |
| `inputs` | checksum-pinned input manifests: inventory, check and an opt-in, atomic local or HTTPS fetch (section 4) |

`python3 -m hepsimlib.library check|describe|hash FILE` runs the load checks, prints the manifest, or prints the
file sha256 and the content hash.

## 1. Contract

A library module exposes the same small surface, whatever it tabulates:

```python
lib = load(spec)                       # spec: a shipped name, a file, or a registry identifier; checked (section 5)
out = lookup_numpy(lib, keys...)       # deterministic answer (expected value, interpolation), host, float64
out = sample_numpy(lib, rng, keys...)  # one draw per row, host: rng is a numpy.random.Generator
dl  = to_device(lib, dtype)            # device copy: floating arrays in dtype, indices int32
out = lookup(dl, keys...)              # device twin of lookup_numpy (jit-able)
out = sample(dl, key, keys...)         # device twin of sample_numpy: key is a jax.random key
counter = domain_counts(lib, keys...)  # DomainCounter: what was clipped, refused or served by a fallback
```

A library has `lookup*`, `sample*` or both, as its kind requires (section 3). The rules:

- **Batch shapes.** Keys are arrays with a leading row axis `[n]` (vectors `[n, 3]`); every output has the same
  leading axis, one answer per row. A row that is not a lookup (no tracker entry, a padded lane) is selected by a
  boolean mask `[n]` and gets a declared null answer (0 or NaN, named in the manifest `outputs`). Device functions
  take fixed shapes: padding and capacity are the caller's, and an overflow is reported, never truncated silently.
- **Dtypes.** Floating arrays are stored as built: float64 unless the manifest declares a smaller storage dtype for
  size (float32 pools, uint8 weights). Host code computes in float64 and returns int64 indices. Device code computes
  in the dtype the caller passes, **float32 or float64; every library supports both** and lists them in
  `dtype.compute`. Floating tables are cast once, when the device copy is made (`dtypes.device_arrays`); index arrays
  become int32 and a table that does not fit int32 is refused. `dtypes.compute_dtype(None)` is the run's device float
  (the profile's variable, section 7). Bin edges are cast to the key dtype, so a float32 key within
  one float32 step of an edge can fall in the neighbouring bin compared with float64; the float32-vs-float64
  comparison of the validation (section 6) covers that.
- **Random numbers.** Host functions take a `numpy.random.Generator` argument; device functions take a
  `jax.random` key. No library seeds itself, reads global random state or keeps a stream between calls. The number
  of draws per row is fixed and declared (`rng.draws_per_row`), so that turning an option on does not move the draws
  of others. A library that needs several streams derives them inside, with `jax.random.split` / `fold_in` on the
  device or `Generator(bit_generator.jumped())` on the host, and declares them in `rng.streams`; the caller derives
  the key it passes with `fold_in(chain_key, <stream id>)` and the chain documents its stream ids. Host and device
  twins draw the same distribution, not the same numbers.
- **Refusal before drawing.** A row that the library refuses (section 5) raises before any random number is drawn,
  so a refusal never shifts the draws of the other rows.

## 2. Description: keys, axes, units, frames

Every key of a library is an `Axis`: a name (the keyword the lookup takes), a unit (`"mm"`, `"MeV/c"`, `"ns"`,
`"1"` for dimensionless), a frame or definition (`"detector"`, `"tracker entry helix"`, `"bar-local, SiPM 0"`,
`"disk-entry incident frame"`), the edges (stored in the library under `Axis.array`), how the edges were chosen
(`scale`: linear, log, irregular, quantile, categorical) and the out-of-domain policy.

- **Bins.** Bin `k` is `edges[k] <= v < edges[k + 1]` (`searchsorted(..., side="right") - 1`), one convention for
  every library; `axes.locate` and `axes.locate_jax` give the same indices for the same edges and values in the
  same dtype. The last edge belongs to the overflow side. A NaN key is reported as nonfinite (its bin is
  backend-dependent and never used).
- **Cells.** A multi-key library indexes cells row-major in the order of its axes: `(i0 * n1 + i1) * n2 + i2`
  (`Grid.ravel`).
- **Units and frames** are Geant4's: mm, ns, MeV, MeV/c, in the experiment's global frame unless the axis says
  otherwise. Local frames (a bar, a component, an incident direction) are defined in the axis `frame` text and the
  library's own documentation, with the transformation from the global frame.
- **Outputs** are described the same way in the manifest `outputs`: name, unit, dtype, and the null answer.

## 3. Manifest

A manifest is a JSON object, stored in the library file (section 4), with every field below present. A field whose
value is not known, typically for a library built before this scheme, is `null` and is listed in `unrecorded` with
the reason. A manifest with nothing unrecorded is **complete**. A new library must be complete; a migrated one
carries its gaps openly and never invents provenance.

| Field | Content |
|---|---|
| `schema` | manifest schema, 1 |
| `name` | `<subsystem>.<what>.<configuration>`, e.g. `calo.response.run1` |
| `subsystem` | a lower-case identifier the profile allows (section 7) |
| `version` | positive integer, raised on every change of content |
| `kind` | `binned` (per-cell values or distributions), `pool` (per-cell donors drawn whole), `parametric` (fitted constants), `interpolation` (a curve or grid interpolated), `replay` (whole recorded interactions placed and replayed), `transfer` (whole recorded passages through a component: per donor its entrance state and its exit state or no exit, drawn by nearest donor and placed at the query by a declared symmetry; needs a boolean exit-flag output, docs/donors.md) |
| `description` | one paragraph: what question the library answers |
| `axes` | the keys, as `Axis.describe()`: name, unit, frame, array, scale, policy, nbins, lo, hi |
| `outputs` | what a lookup returns: name, unit, dtype, description (with the null answer) |
| `arrays` | every stored array: dtype and shape |
| `content_hash` | sha256 over the arrays (section 4) |
| `source` | the source samples: dataset names, selections, event counts |
| `generator` | what produced them: program, release, physics list, configuration |
| `release` | the code that built the library: repository, commit, entry point |
| `seeds` | every seed of the source samples and of the build |
| `geometry` | geometry or configuration identity: tag and hash |
| `config_hash` | digest of the build configuration, when one exists |
| `split` | training and held-out samples and the rule that keeps them disjoint |
| `dtype` | storage dtypes, the compute dtypes supported (float32 and float64) |
| `rng` | host and device conventions, streams, draws per row |
| `domain` | the covered domain in words and the declared fallbacks (name, levels) |
| `validation` | the status (section 6) and where the validation record is |
| `unrecorded` | `{field: reason}` for every null field |
| `legacy` (optional) | the format the library had before its manifest (its own schema number) |
| `interpolation` (optional) | how a lookup combines cells: `{method: nearest \| linear, axes: [...]}`; fixed for a validation |
| `assumptions` (optional) | modelling assumptions the library makes beyond its keys, each `{name, description, tested}` |

`manifest.create` builds and checks one; `manifest.validate` lists every problem at once.

## 4. Storage and distribution

- **Format.** A library file is a NumPy `.npz`, read with `allow_pickle=False`: plain arrays, no objects. The
  manifest is the array `__manifest__`, a string holding its canonical JSON. A frozen file that predates the scheme
  (a shipped file whose bytes are already pinned) keeps its bytes and carries the same manifest as a sidecar,
  `<stem>.manifest.json`; a file with both must hold the same manifest in each.
- **Other containers.** Libraries that live in another container (ROOT trees, binary lookup tables on a shared file
  system) carry a sidecar manifest in the repository, and their loader calls `store.verify(manifest, arrays)` on the
  arrays it decoded: the same checks as `load`.
- **Hashes** (`hashing`), one definition each:
  - `file_sha256`: sha256 of the file bytes. This is what a registry entry and a release asset pin.
  - `content_hash`: sha256 over the arrays, with names sorted; each array contributes its name, dtype (byte order
    included), shape and C-order bytes, length-prefixed. Two files with the same content hash hold the same arrays
    bit for bit, whatever their compression or container.
  - `digest`: sha256 of the canonical JSON (`sort_keys`, no spaces, NaN refused), cut to 16 hex digits. This is the
    short identifier of what a library was built from.
  - `fingerprint.content_fingerprint`: not a file or library hash but an audit of a setup held in memory (geometry,
    tables, caches): an order-sensitive sha256 over nested containers, dataclasses, NumPy, pandas and JAX arrays (the
    last by identity and placement, never copied to the host). Fingerprint a setup before and after a run to prove it
    did not change; `freeze_arrays` marks its NumPy buffers read-only. A fingerprint of a value with JAX arrays is only
    valid in its process. pandas is needed for pandas values and for NumPy object arrays (string labels). The
    digest is stable within one environment but not guaranteed across Python, NumPy or pandas versions (it binds
    their type and dtype details): a digest recorded in another environment may miss (forcing a rebuild) and must not
    be relied on to match.
- **Load checks** (`store.load`): a manifest is present and passes the schema; the arrays are exactly the declared
  ones, with the declared dtypes and shapes; the content hash matches; the stored axis edges agree with the
  manifest; every field of `expect` (name, version, a pinned content hash, the legacy schema) matches. Every problem
  is listed in one `LibraryError`; the arrays come back read-only.
- **Shipped names.** A small library ships in git under `<package>/data/` and is resolved by name (`NAMED`). Its
  `data/README.md` describes the inputs in words for readers. The manifest is the record that is checked.
- **Registry and release assets.** A large or per-configuration library is not in git. The package's registry JSON
  (`{"schema": 1, "entries": {id: entry}}`, or a bare `{id: entry}` layout)
  maps an identifier to `file`, `sha256`, `url`, and the manifest's `name`, `version`, `content_hash` and
  `config_hash`. `Registry.resolve(spec)` takes a shipped name, an existing path, an id, `name@version`, `name` (the
  highest version) or a unique hash prefix. The file is downloaded into the cache when missing, and its sha256 is
  checked on every resolution, cached or not; a mismatch is refused. Cache: the package's own variable, else the
  profile's (section 7). Release assets of new libraries go under the tag `lib-<name>-v<version>`
  (`registry.release_url`, with the profile's URL template).

### Input manifests

The input files a release runs on (samples, geometry and conditions files, tables in external containers) are
pinned by an input manifest (`library.inputs`): `{"schema_version": 1, "release": ..., "files": [...]}`, one row per
file with a relative POSIX `path`, `size_bytes`, `sha256`, and non-empty `provenance` and `redistribution` texts.
The root is always given by the caller, never defaulted.

- `inventory(spec)` hashes explicit source files into a manifest (refused if a file changes while it is hashed);
  `check(manifest, root)` reports each file as `ok`, `missing`, `size-mismatch`, `hash-mismatch` or `unreadable`.
- `fetch(manifest, root, source_dir=... | base_url=..., execute=False)` is a dry run unless `execute`. It fetches
  only missing files of rows whose `redistribution` is `approved`, from exactly one local directory or HTTPS base
  URL (no credentials, query or fragment; redirects off HTTPS refused). Each file is streamed to a temporary file
  beside its destination, its size and sha256 are checked, and only then is it hard-linked into place. A present
  file that does not match is reported and never overwritten; paths that escape the root (`..`, absolute paths,
  symbolic links) are refused.
- `python3 -m hepsimlib.library.inputs inventory|check-inputs|fetch-inputs` prints JSON and exits 0 when every file
  is ok or fetched, 1 otherwise, 2 on an error.

### Pinning in run configurations

Some libraries have test doubles or development copies with the production name: a synthetic stand-in for a
lookup table, or a copy of a table staged on a node. For these, the pin belongs to the **run configuration**, not to the library's name.

- **Pinned loads.** A production run configuration lists every library it uses with its content hash, in an asset set
  in the repository. A chain that loads through the run configuration checks the content hash of what
  it decoded against that list and refuses a mismatch, or a library missing from the set. A container that is
  pinned byte for byte may use its file sha256 as the pin instead.
- **Ad hoc loads.** A load by path or name, as in development work or with a test double, is allowed. Its content hash
  is still computed and recorded, with the status `unpinned`.
- **Provenance.** Every load is entered in `library.provenance` (`record`, `loaded`, `summary`, `all_pinned`) and
  carried on the loaded object. An output's provenance takes that record, so an output can never claim it ran on a
  pinned library when it did not.
- **Domain.** Out-of-domain and fallback counting is the same as for any other library.

This is the general rule for libraries in external containers, such as binary tables or ROOT files on a shared
file system, and for anything else a test double with a production name can stand in for. Libraries in the repository's
own `.npz` format keep the stricter rule above: the manifest is checked on every load, and a file without one is
refused.

## 5. Domain

Every library declares its domain, and nothing out of it is answered silently:

- **Per key** (the axis `policy`):
  - `refuse`: the lookup raises `OutOfDomain` naming the rows, before drawing;
  - `clip`: the end bin answers, and this is declared;
  - `nan`: the output is NaN, and this is declared.
  No policy extrapolates.
- **Per cell** (`domain.fallbacks`): where the training sample is sparse, a declared fallback answers. Examples are
  a coarser cell, the nearest filled bin, or the whole sample. The library records which level served each cell
  (`cell_level`, `level`, `empty_bins`).
- **Counters.** `domain_counts(...)` returns a `DomainCounter`: lookups, values below, above and nonfinite per axis,
  rows served at each fallback level, and refusals. A device lookup returns its per-row codes
  (`axes.domain_codes_jax`) or levels next to its output, and the caller adds them after the device sync.
  `DomainCounter.record()` gives counts plus the **coverage** (1 minus the out-of-domain fraction, per axis) and the
  **out-of-domain fraction**. These two numbers go into the validation record and, for production outputs, into
  the output's provenance.
- **Capacity** (device buffers sized ahead) is not domain. An overflow is reported and the batch redone or refused,
  never truncated.

## 6. Validation and the common vocabulary

Each library carries a **validation record** (`fidelity.ValidationRecord`), named in its manifest. The record holds
the library identity (`Library.provenance()`), the criteria, the held-out sample, the results per dtype, any
reference comparisons, the performance entries and the status. The words below have one meaning across the
project, and they are the words used when a library is discussed.

The manifest's `validation.status` is the status **when the file was written**. It is not updated afterwards,
because rewriting the manifest changes the file sha256 that registries and release assets pin. A validation run
after the build writes its own record, identified by the library's content hash. That record holds the
**current** status, and it is the one to quote. For example, a library built `not validated` whose first
held-out comparison fails is **tested, not closed** in its record, while its file still says `not validated`. The
next version of the library names its record in the manifest.

### Status levels

One per library and dtype, strongest first; a library's status is the weaker of its two dtypes.

| Status | Meaning |
|---|---|
| **bit-identical** | the outputs equal a reference bit for bit, for the same inputs, keys and dtype (a migration, a refactor, a port) |
| **exact** | deterministic outputs equal a reference within a declared numerical tolerance (e.g. 1e-9 mm) |
| **statistically equivalent** | every criterion declared before the held-out read passes on the held-out sample, in float32 and in float64 |
| **tested, not closed** | measured, but a criterion fails, one dtype is missing, or a criterion was declared after the read |
| **not validated** | nothing measured yet |

"Statistically equivalent" covers what the criteria test, and no more. The record says which observables were
tested.

### Criteria are declared before the held-out read

A criterion (`fidelity.Criterion`) names the observable, the metric, the quantity compared and the rule:
`within_sigma` (|value − target| ≤ k·err + allowance), `abs_le`, `ge` or `le`. `ValidationRecord.declare` hashes it
and time-stamps it. `read_held_out` marks the first read of the held-out sample, and after that no criterion can be
added. A criterion chosen after looking is recorded in the notes, and the status stays **tested, not closed**. The
held-out sample is disjoint from the training sample by the manifest's `split` rule.

### Metrics

The definitions, collected in `fidelity`:

| Metric | Definition | Use |
|---|---|---|
| **paired ratio ± error** | `paired_ratio(ref, cand)`: ratio of sums over units (events or shards) seen by both arms, with error `sqrt(n var(cand − R ref)) / sum(ref)`. Zero-activity units count | yields, efficiencies, rates (e.g. "stops per input 0.906 ± 0.037") |
| **paired shape** | `paired_shape(F, R)`: per tail-merged bin, the summed difference over shards, its paired error and pull; chi2/ndf with its null (n−1)/(n−3) | shapes measured on the same events |
| **shape chi2/ndf against a stock-vs-stock null** | `shape_test(cand, ref, ref_a, ref_b)`: two-sample chi2/ndf (ROOT "UU") of fast vs stock, next to the chi2/ndf of two stock realizations (e.g. two halves); `excess` = their ratio | shapes from independent samples; a value is read against its null, never against 1 alone |
| **realization spread** | `realization_spread(values)`: mean, standard deviation and error of the mean over seeds or donor sets | pool and library fluctuations; the noise floor of the other metrics |
| **rank correlation** | `rank_correlation(a, b)`: Spearman with average ranks | where only the ordering matters (design ranking) |
| **coverage and out-of-domain fractions** | `coverage(DomainCounter.record())` | how much of the held-out sample the library actually answered |

A comparison is **paired** when both arms see the same inputs and keys, and **held-out** when the inputs are
disjoint from the training sample. The agreement line of a result says both.

### Performance

Speed uses one bench vocabulary. `fidelity.performance(bench_json, stock_rate=..., match=...)` turns a bench report
(a dict with `warm_rate`, `setup_s`, `n10`) into the entry:

- **warm rate**: events/s over passes 2 and 3, device synchronised;
- **setup**: pass 1 minus the mean warm pass, which includes the library load;
- **N10** = 9 × setup × warm rate, the job size at which setup is 10 % of the wall time;
- **× stock at the same boundary**: warm rate over the full simulation's ("stock") events/s per single-core
  batch slot, for the same input → output.

When the stock number is not at the same boundary, the entry carries the label instead of a bare multiplier:
**stage** (a sub-stage only), **proxy** (another sample's timing at the same stages) or **partial** (some stages
missing). For example, `stage (38x)`. Records in this repository carry no billing units, and `check_public` refuses
them.

## 7. Experiment profiles

The few settings that differ between experiments live in a `hepsimlib.profile.Profile`, installed once per process by
the experiment package (`profile.configure(...)`; `profile.using(...)` for a block):

| Setting | Generic profile | What it controls |
|---|---|---|
| `subsystems` | `None`: any lower-case identifier | the manifest `subsystem` values `manifest.validate` accepts |
| `dtype_env`, `default_dtype` | `HEPSIMLIB_DEVICE_FLOAT`, float64 | `dtypes.compute_dtype(None)`, the run's device float |
| `cache_env`, `cache_dir` | `HEPSIMLIB_LIBRARY_CACHE`, `~/.cache/hepsimlib/libraries` | `registry.default_cache()` |
| `release_url` | none | the default URL of a registry entry, `{tag}` = `lib-<name>-v<version>` |
| `bank_subsystem`, `bank_prefix` | `component`, `component.` | the subsystem and name prefix of component banks |
| `bank_reasons`, `bank_validation_reason` | neutral texts | default `unrecorded` reasons of a bank manifest and why it is not admissible |

A profile changes names, texts and defaults, never arrays: the same bank saved under two profiles has the same content
hash. A manifest is checked against the current profile, so a library of a subsystem the profile does not list is
refused on load.

## 8. Component interaction banks

`hepsimlib.component.Library` holds complete local trials per component ([component response](component-response.md)). As a library:

- **kind**: `replay`;
- **storage**: one `.npz`, with the column tables flattened under prefixes (`entrances_*`, `particles_*`, `steps_*`,
  `exits_*`) plus the three offset arrays; the constructor's checks run after `store.load`;
- **geometry**: the component's construction label and a hash of its construction and materials;
- **generator**: the physics label, plus the physics-list, material and cut hashes the capture records;
- **domain**: `UnsupportedEntrance` becomes the `refuse` policy, raised before any draw and counted by
  `DomainCounter`;
- **manifest completeness**: the bank is admissible only when its manifest is complete. A recorder's open items
  (physics-list, material and cut hashes, energy accounting) are exactly its `unrecorded` fields until they close
  ([component training](component-training.md));
- **validation**: nominal and moved or rotated reference modules, with the vocabulary above.
- **name**: `<bank_prefix><geometry>` (the profile's prefix; generic `component.<geometry>`), extended by a configuration (`.<pattern>.<state>` or a campaign
  label) whenever banks of one component differ in content, so that no two banks share `name@version`;
- **writer**: `save_library` takes provenance, `version`, the name's configuration and the validation `status` and
  `record` from the caller. What the replay code defines (kind, axes, outputs, dtype, rng, domain) and
  `bank_admissible` cannot be replaced;
- **dtypes**: replay in float64 (the reference) or float32. The match and the draw are float64 in both, so the trials
  are the same.
