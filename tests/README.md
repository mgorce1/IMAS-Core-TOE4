# Running the tests

Everything here is driven through the presets in [`CMakePresets.json`](../CMakePresets.json)
— the same entry points CI uses, so a local run reproduces a CI leg exactly.

```sh
cmake --preset tests           # configure (AL_BUILD_TESTS=ON, no Python bindings)
cmake --build --preset tests   # build libal + test binaries
ctest --preset unit            # fast hermetic inner loop (< 1 s)
ctest --preset tests           # everything the test build registers
```

For the tiers that need a Docker backend (MDSplus, UDA), the [`./test`](../test)
dispatcher at the repo root wraps the image build + `docker run` recipes behind
one verb and delegates all cmake/ctest flags to these same presets:

```sh
./test common      # host-native: the three preset commands above
./test mdsplus     # Docker: bake the DD model tree, run the mdsplus tier
./test uda         # Docker: assemble the UDA reference stack, run the uda tier
./test all         # every tier + a PASS/FAIL summary table
```

## What lives where

| Suite | Location | Framework | Purpose |
|---|---|---|---|
| Smoke tests | `tests/testlowlevel.cpp`, `tests/testlowlevel_c.c` | none (plain executables) | End-to-end C ABI exercise; the `.c` build doubles as a compile canary that `al_lowlevel.h` stays C-compatible. |
| Contract suite | `tests/contract/` | GoogleTest + CTest | Pins the behavior of the public C ABI (`al_lowlevel.h` + `al_const.h`) capability by capability. The coverage ledger is [`tests/contract/TRACEABILITY.md`](contract/TRACEABILITY.md). |
| Python binding tests | `python/tests/` | pytest | Bindings-level checks (import, exceptions, `imasdef` constants, HDF5 permissions). |

## Scope

What the contract suite exercises, in short. A known defect has a `DISABLED_`
test that holds the correct behavior; [TRACEABILITY.md](contract/TRACEABILITY.md)
lists these tests, with the row-by-row coverage.

- **Backends.** Memory, ASCII and Flexbuffers are always built and HDF5 is
  built by default; the blocking and sanitizer legs run all four on Linux.
  Flexbuffers is a serializer, not a pulse store: the suite checks that a write
  followed by a read in the same session is refused. MDSplus and UDA are
  compile-guarded tiers, run in informational legs.
- **Data types and ranks.** `RoundTripMatrix` covers the four datatypes of the
  C ABI (CHAR, INTEGER, DOUBLE, COMPLEX) from scalar to 7-D (`MAXDIM`) through
  GLOBAL_OP. Memory returns every cell. HDF5 and ASCII refuse CHAR above 2-D,
  and four cells are known defects: the HDF5 CHAR scalar, and ASCII INTEGER,
  DOUBLE and COMPLEX at 7-D.
- **Time-dependent access**, on INTEGER, DOUBLE and COMPLEX signals at ranks 1
  and 3. SLICE_OP on HDF5 and Memory: CLOSEST and PREVIOUS on every type,
  LINEAR on DOUBLE, and on COMPLEX for Memory only. put_slice after a GLOBAL
  put, on HDF5 and Memory. TIMERANGE_OP on HDF5, the only default backend that
  grants it: windows on every type (one starting after the first sample at
  rank 1 only), resampling on DOUBLE. On HDF5, COMPLEX LINEAR slices, the later
  window at rank 3 and INTEGER and COMPLEX resampling are known defects.
- **Arrays of structures**, on HDF5, Memory and ASCII. The four topologies
  (static and dynamic at top level, each nested in the other) through
  GLOBAL_OP; ASCII passes only because the test first reads the leaf stored
  right before the AoS. Coarse data, where some elements lack some leaves,
  through GLOBAL_OP, and through SLICE_OP on HDF5 and Memory, with known
  defects on HDF5 COMPLEX scalars, on LINEAR slices and on most put_slices
  that skip a leaf.
- **Paths and Data Dictionary.** HDF5, Memory, ASCII and Flexbuffers treat DD
  paths as opaque strings, so most tests write synthetic paths and need no DD
  file. MDSplus and UDA resolve paths against a DD: `MdsplusRealPathMatrix` and
  `UdaRealPathMatrix` take one real path per datatype and rank from
  `contract/real_dd_path_catalog.h`, where DD 4.1.1 has such a field, and skip
  a few of them with a reason. The UDA one only reads, from data seeded through
  HDF5. The
  catalog, the reduced `equilibrium` seed (`fixtures/equilibrium_seed.h`) and
  `RealDynamicInStaticAos` are written against DD 4.1.1. The MDSplus CI leg and
  the UDA image pin that version (the image also ships DD 3.42.0 for its
  runtime DD loading tests); a local `mdsplus` configure pins it only with
  `-DDD_VERSION=4.1.1`.
- **Not in the suite.** Performance benchmarks, and full physics IDSs: tests
  that follow the DD write reduced structures or single leaves.

## Test tiers (CTest labels)

Every contract test carries exactly one tier, assigned post-discovery by
`tests/contract/assign_contract_labels.cmake.in` (the tier definitions live
there) and verified disjoint by `tests/contract/check_label_partition.sh`.

| `ctest --preset …` | Label | What runs | Needs |
|---|---|---|---|
| `unit` | `unit` | Pure lookups (`Introspection.*`), the in-RAM Memory backend matrix, plugin registry lifecycle + ABI death tests, URI ownership | Nothing — hermetic, no disk |
| `integration` | `integration` | HDF5 / ASCII / Flexbuffers round trips on disk | Disk only |
| `tests` / `tests-debug` | *(all)* | Contract suite + smoke tests, in the build mode CI's blocking legs use (both modes matter: the dlopen-failure plugin pin is build-mode dependent) | — |
| `sanitize` | `contract` | The suite under ASan/UBSan (`AL_CONTRACT_SANITIZE=ON`). A leak or a UBSan report fails the test unless `contract/sanitizer_suppressions.txt` or `contract/ubsan_suppressions.txt` covers it. Excludes `Death`, `CurrentlyCorrupts` and `ViaUnsafeCast` cases and the cells with a known libal leak — see the comments in `sanitizers.yml` for why | Linux, for leak detection. The preset sets `ASAN_OPTIONS` itself: a value from the shell is ignored |
| `sanitize-known-leaks` | `contract` | Only the cells `sanitize` leaves out for a known libal leak, under ASan/UBSan with leak detection off | Same build as `sanitize` |
| `mdsplus` | `mdsplus` | MDSplus tier against the DD model tree the `mdsplus` configure preset bakes | MDSplus installed; configure downloads the DD (`-DDD_VERSION=<tag>` to pin) |
| *(no preset)* | `uda` | UDA tier against the pinned reference stack | `./test uda` (or `docker/uda/run.sh` inside the container — see `docker/uda/README.md`); there is deliberately no host preset |

Each test preset (except the run-everything ones' smoke tests) fails on an
empty selection (`noTestsAction: error`), so a broken label partition can't
pass silently.

For a one-off finer cut, plain CTest still works from the build directory:
`ctest -R Introspection`, `ctest -L integration -E Ascii`, etc.

## Reading the output

The suite encodes its own status vocabulary (full definitions in the
[TRACEABILITY.md preamble](contract/TRACEABILITY.md)):

- **`DISABLED_…` test + a paired `CurrentlyCorrupts`/tripwire test** — an
  *xfail*: the disabled test asserts the *correct* behavior of a known defect,
  the tripwire pins today's wrong behavior. The tripwire going red means
  someone fixed the defect — flip the pair, don't "fix the test".
- **`GTEST_SKIP()`** — either a legitimate backend *divergence* (the test
  shape doesn't transfer to that backend) or an unconfigured optional backend
  (e.g. `MDSPLUS_MODELS_PATH` / `UDA_HOST` unset). The skip message says which.

## CI legs

| Workflow | Preset(s) | Gate |
|---|---|---|
| `contract-tests.yml` | `tests`, `tests-debug` | **Blocking** on every PR |
| `sanitizers.yml` | `sanitize`, `sanitize-known-leaks` | Fails on any sanitizer finding |
| `mdsplus-contract.yml` | `mdsplus` (in Docker, DD pinned in the workflow) | Informational |
| `uda-contract.yml` | — (`docker/uda/run.sh`) | Informational |

Each leg keeps its CTest JUnit report as a `junit-*` artifact of the run and
adds a summary to the job page, written by `contract/junit_summary.py`: the
counts, then every failed test with the start of its sanitizer or GoogleTest
output. The first failures also appear as annotations on the pull request
(GitHub shows ten per step).

## Python tests

```sh
pip install .[test]
pytest            # testpaths is rooted at python/tests in pyproject.toml
```

## Fixture tools

Two build-gated helper executables prepare states that must *not* be reachable
through the public C ABI (out-of-band file/tree surgery); the tests invoke
them as subprocesses: `hdf5_fixture_tool.cpp` (rewrites the stored
HDF5 backend version) and `mdsplus_fixture_tool.cpp` (rewrites the model
tree's version node). They are fixture *preparation*, never assertion — the
contract suite asserts only through the C ABI.
