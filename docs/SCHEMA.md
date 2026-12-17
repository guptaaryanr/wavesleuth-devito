# Artifact schema

The current artifact schema version is `1.0.0`. Fresh artifacts use the same
value as the package version through `ARTIFACT_SCHEMA_VERSION` in
`wavesleuth_devito.metadata`.

## Compatibility policy

- Fresh worlds, reconstructions, challenge manifests, challenge summaries,
  active summaries, and release suite summaries emit the current schema.
- Supported older artifacts remain readable.
- Normal validation identifies historical schemas without treating them as
  errors.
- `validate --strict` warns when regeneration would move an artifact to the
  current schema.
- Artifacts produced by a newer schema are reported explicitly.

## Execution provenance

Phase 0.5 adds optional fields without changing the v1 schema or the world
used for scoring. New simulation NPZ files store `backend` as a scalar
string identifying the implementation that generated the traces.
Reconstructions use `backend` for the forward predictions and
`observation_backend` for the archived observations. Challenge manifests,
summaries and active rounds keep both. Aggregates report `mixed` if the
individual identities differ. Missing provenance in historical files reads
as `unknown`. Loading an observation never selects a solver.

The identifiers are `devito`, `native` (serial reference), `optimized`
(optimised serial), `openmp` (shared memory), `cuda-baseline` (global-memory
GPU reference) and `cuda` (optimised GPU). Both GPU identifiers require
actual CUDA execution. The playground keeps its float32 arrays throughout.
Native float64 fields are available in
the standalone library and through the direct `Forward64` binding.

## Core artifacts

### World JSON

Contains grid, physical extent, medium parameters, anomaly description,
acquisition geometry, and simulation settings.

### Run NPZ

Contains receiver traces, time, velocity model or redacted background model,
source and receiver coordinates, optional wavefield products, and serialized
world metadata.

Sequential active artifacts use a stable trace layout:

```text
(shot, time, receiver)
```

Ordinary single shot `simulate_world()` remains backward compatible and may
return `(time, receiver)` in memory. Inversion accepts both forms of a
single gather and leaves the archived layout intact.

### Reconstruction JSON

Contains method, target kind, candidates or selected cells, objective settings,
best candidate, mismatch information, uncertainty summaries where available,
and physical scoring when answer metadata is available.

Opt-in [native circle populations](phase4/README.md) add a `workload`
object. It records strategy, requested limits, effective capacity and
workers, workspace bytes, submission counts, timings and transfer bytes.
`requested` counts grid entries submitted before truncation. `evaluated`
charges every scored entry against the budget, including `cache_hits`.
`unique` counts new parameter keys. `simulations` counts the independent
candidate gathers. The background is accounted for separately in
`candidate_grid`. Challenge settings retain the requested options.

### Challenge manifest

Contains public paths, blind state metadata, difficulty, schema, and secret
hashes when blind mode is enabled.

### Challenge summary

Uses:

```text
physical_score
challenge_score
```

`score` remains a compatibility alias for the physical score.

### Active summary

Contains strategy, source history, per round trace metadata, per round physical
scores and uncertainty diagnostics, final physical score, and score change.

### Release suite summary

Uses the stable suite identifier:

```text
standard-challenge-suite
```

Package/schema versions are stored separately.

## Blind artifacts

Public blind worlds expose top level markers:

```json
{
  "blind": true,
  "answer_hidden": true,
  "blind_schema_version": "1.0.0"
}
```

The nested `blind_public_metadata` object retains richer redaction notes.
Secret file byte and canonical hashes are stored separately.
