# Versioning and releases

This document says what a version number promises, how the next one is
chosen, and how a release reaches users. Part 1 is the same in every
project of this family; part 2 is this project's own.

## Part 1: the rules

### Semantic versioning

Versions follow [Semantic Versioning 2.0](https://semver.org):
`MAJOR.MINOR.PATCH`, for example `1.4.2`. The number is a promise about the
**public surface**, the things users rely on. Part 2 lists them for this
project. Anything not on that list can change in any release.

| Bump | When | Examples |
|---|---|---|
| **Major** (1.4.2 → 2.0.0) | Something on the public surface is removed, renamed or behaves differently, so a user may have to change their code, config, data or commands | an endpoint or flag removed, a default changed, a response field renamed, a file format the new version cannot read without help |
| **Minor** (1.4.2 → 1.5.0) | Something new is added and everything existing keeps working; or something is deprecated; or a minimum requirement goes up | a new endpoint, flag, option or function; a deprecation warning; Go, Node or Python minimum raised; a data migration that old versions cannot undo |
| **Patch** (1.4.2 → 1.4.3) | Nothing is added or changed on purpose: the code is brought back in line with its documentation | a bug fix, a security fix, a speed-up, a dependency update, a clearer error message |

When in doubt between two levels, take the higher one.

A few cases decided once, so they are not argued again:

- **A bug fix that changes documented behaviour** is a fix if the
  documentation was what we meant, and a breaking change if the bug was what
  we documented. Fixing behaviour to match the docs is a patch.
- **A security fix** is a patch even if it refuses something that used to
  work, when that something was the vulnerability. The changelog says so in
  bold.
- **Documentation only** needs no release: the documentation site publishes
  `main` as the `dev` version.
- **Tests, refactoring, CI and tooling** need no release on their own.

### Before 1.0

All projects start at `0.1.0`. While the major version is `0`, the levels
shift down by one (as Cargo and many others do):

- a breaking change bumps the **minor**: `0.4.2` → `0.5.0`;
- everything else, new features included, bumps the **patch**: `0.4.2` → `0.4.3`.

So `0.4.x` releases are always safe to take, and a new `0.y` means "read
the changelog first".

A project goes to `1.0.0` when its public surface is written down in part 2
and we are willing to keep it working for a while. That is a decision, not
a milestone in features.

### Deprecation

Nothing on the public surface disappears without warning. It is first
deprecated in a minor release (a patch before 1.0): it keeps working, the
documentation marks it, and using it logs or prints a warning naming its
replacement. It is removed no earlier than the next major (the next minor
before 1.0), and the changelog entry for the removal says what to use
instead.

### Prereleases

A version may carry a suffix: `2.0.0-rc.1` comes before `2.0.0`. Only
`-alpha.N`, `-beta.N` and `-rc.N` are used, because Python packages can
express exactly those (`2.0.0rc1`; `scripts/changelog.sh pep440` converts).
Prereleases are published but never become the default (`latest` on npm and
the image registries; pip skips them unless asked). Every major release
after 1.0 goes out as at least one release candidate first.

### The changelog decides

`CHANGELOG.md` follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Every pull request that changes what users get adds an entry under
`## [Unreleased]`, in one of six sections. CI checks this; a change nobody
can notice gets the `no-changelog` label instead.

| Section | Meaning | Bump (from 1.0) | Bump (before 1.0) |
|---|---|---|---|
| Removed | something on the public surface is gone | major | minor |
| Changed | existing behaviour differs; mark breaking entries **Breaking:** | major if any entry is breaking, otherwise minor | minor if breaking, otherwise patch |
| Added | something new | minor | patch |
| Deprecated | still works, will go | minor | patch |
| Fixed | behaviour brought back to what is documented | patch | patch |
| Security | a vulnerability closed | patch | patch |

The next version is the highest bump any entry asks for. Entries are
written for users: what they can now do or must now change, not which file
moved.

### How a release happens

The tag is the release, and nobody pushes it by hand:

1. **Choose.** The `/release` skill compares `main` with the latest tag:
   the `[Unreleased]` entries, the changes to the public surface it can see
   in the code, the commits. It proposes a version and the reasons for it,
   and flags anything that disagrees (say, only "Fixed" entries but a
   removed flag).
2. **Release pull request.** After the maintainer agrees, it opens a pull
   request that only renames `## [Unreleased]` to `## [X.Y.Z] - <date>`,
   starts a new empty `[Unreleased]`, updates the comparison links, and
   bumps the version in any file that holds one. Its title is
   `Release vX.Y.Z`. The maintainer reviews it and merges it. Closing it
   releases nothing.
3. **Tag.** On `main`, `.github/workflows/tag.yml` sees a merged
   `Release vX.Y.Z` commit, checks that the changelog's newest version is
   `X.Y.Z`, untagged and newer than every tag, and that every file holding
   the version agrees, then tags the merge commit `vX.Y.Z` and starts the
   release workflow. Any other commit to `main` releases nothing, even one
   that edits the changelog's version headings.
   Where a ruleset protects `v*` tags, the GitHub Actions app needs a
   bypass for creating them, or `tag.yml` is refused.
4. **Publish.** `.github/workflows/release.yml` runs all of CI on the tag,
   then publishes every artefact (part 2) and a GitHub release whose notes
   are that version's changelog section.
5. **Documentation.** The documentation site reads the tags: a new minor
   gets its own documentation version, a patch updates the docs of its
   minor.

A published version is never changed or reused. A broken release is fixed
by the next patch; a dangerous one is also yanked or deprecated on the
registries.

## Part 2: hone-taste

### What is released

One Python package, `hone-taste`, on PyPI (`pip install hone-taste`, extras `cli`, `openai`, `text`,
`detect`, `images`, `songs`), and a GitHub release with the same files and the changelog section. The
version is written in one place, `__version__` in `src/hone_taste/__init__.py`; `pyproject.toml` reads it
through hatch. The core needs only pydantic; it never imports an extra or another honeworks package.

### The public surface

1. **The Python API** (design §2 to §5, `docs/guide.md`): the names in `hone_taste.__all__` (scorer
   factories, `Score`, `Scorer`, `AudiencePanel`, `Profile`, `Weights`, `Fingerprint`,
   `StyleCalibration`, `AgreementReport`, `Spread`, `combine`, `agreement`, `spread`, the registry,
   the sinks and `recording`); the `Score` fields and the scorer attributes (`name`, `family`,
   `accepts`, `license`, `source_data`) with the input kinds (design §2); `hone_taste.errors`
   (`HoneTasteError`, `ConfigError`, `MissingExtra`, `LicenseNotAccepted`, `ModelUnavailable`) and what
   they mean; `hone_taste.normalize` (`reference_set`, `normalized`); and
   `hone_taste.adapters.openai.OpenAITextClient` (extra `openai`).
2. **The candidate-scorer shape** (design §5): what `for_select` and `for_select_pairwise` read from a
   candidate and what they return, which hone-select relies on.
3. **The ports** (design §6, `docs/adapters.md`, `hone_taste.ports`): `TextClient`, `TextResult`,
   `DecisionClient`, `GpuLease`, `RecordSink`, the taste-model backend and image embedder shapes, the
   `score` and `choice` question and answer shapes, the trace context keys and `PORTS_VERSION`.
   Changing a shape is breaking and raises `PORTS_VERSION`.
4. **Files it reads** (design §4.5, §4.7, §4.3): persona files (TOML with `personas = [...]`),
   reference sets (`{"good", "bad", "source"}`, packaged under `references/<domain>/<scorer>.json`)
   and the `wordlists=` folder of upstream slop lists.
5. **Files it writes** (design §4.6, §4.3): profiles at `$HONE_HOME/taste/profiles/<name>.json` (picks,
   examples, fitted weights, dates) and the SongEval checkpoint at
   `$HONE_HOME/taste/models/songeval/`. A new version reads profiles written by every earlier version of
   the same major.
6. **Records** (design §7, `docs/records.md`): the span `hone.taste.score`, its attributes,
   `hone.schema_version`, and the store (`$HONE_HOME/taste/spans.db` and its tables, or JSONL). A new
   attribute is minor; renaming or removing one is breaking.
7. **The command line** (design §8, `docs/cli.md`, extra `cli`, `hone-taste = hone_taste.cli:app`):
   `score`, `profile ask`, `agreement` and `models`, their flags, defaults, `--json` output and exit
   codes.
8. **Settings from the environment**: `HONE_HOME`, `HONE_CAPTURE_CONTENT`, `OTEL_SERVICE_NAME`, and which
   variable names are treated as secrets (ending in `API_KEY`, `TOKEN`, `SECRET`, `PASSWORD`).
9. **The registry** (design §4.3, `src/hone_taste/data/models.toml`): model names, their default
   model ids, and which models need `accept_license=True`. Putting a gate on a model is breaking.
10. `hone_taste.testing` (design §6): the fakes (`FakeTextClient`, `FakeDecisionClient`,
    `FakeTasteModel`, `FakeEmbedder`, `FakeGpuLease`, `ScriptedIO`) and the contract checkers in
    `contracts`, for other packages' tests.
11. The extras and the supported Python versions in `pyproject.toml` (3.11 and up).

**Defaults that change outputs** (a scorer's default model, the slop word lists, weights and reference
maxima, `patterns`' `max_hits`, the Binoculars threshold, the packaged reference sets and the
normalization mode, the panel prompt and anchors, `character_consistency`'s floor, the `audio_checks`
limits, the profile fit, `style_match`'s weights) change the value for the same input: such a change is
minor and its changelog entry says so.

Not on the public surface: modules starting with `_` (`_records.py`, `_tracing.py`) apart from the names
`__init__.py` exports from them, names not exported, the text of `reason` and of log and error messages,
the CLI's table layout (the `--json` output is public), examples and tests.

### Where to check a change

| Surface | Look at |
|---|---|
| Python API | `src/hone_taste/__init__.py`, `src/hone_taste/types.py`, `src/hone_taste/errors.py`, design §2 and §3 |
| Candidate-scorer shape | `src/hone_taste/bridge.py`, design §5 |
| Ports | `src/hone_taste/ports.py`, `src/hone_taste/adapters/openai.py`, design §6, `docs/adapters.md` |
| Scorers and their defaults | `src/hone_taste/scorers/`, `src/hone_taste/audience.py`, `src/hone_taste/style.py`, design §4 |
| Files it reads and writes | `src/hone_taste/profile.py`, `src/hone_taste/normalize.py`, `src/hone_taste/references/`, design §4.6 and §4.7 |
| Registry | `src/hone_taste/registry.py`, `src/hone_taste/data/models.toml`, design §4.3 |
| Records | `src/hone_taste/_records.py`, `src/hone_taste/_tracing.py`, design §7, `docs/records.md` |
| Command line | `src/hone_taste/cli.py`, design §8, `docs/cli.md` |
| Testing helpers | `src/hone_taste/testing/`, design §6 |
| Extras, Python versions | `pyproject.toml` |
