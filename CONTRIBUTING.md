# Contributing

Trommel is maintained independently at `afermg/trommel`. Changes belong in this
repository, not in `broadinstitute/monorepo/libs/trommel`.

## Development

```bash
uv sync --locked --group dev --python 3.11
uv run pytest test
uv run ruff check src test
uv run ruff format --check src test
uv build
uvx --from twine twine check --strict dist/*
```

CI tests Python 3.10–3.14, minimum dependencies, installed distributions, and
numeric round-trips against the original JUMP Spherize implementation. The
original module is downloaded from a pinned commit and its SHA-256 is checked
before importing it. Nothing in the runtime package depends on that download.

## Trusted publisher registration

The existing PyPI project is `trommel`. An owner must register the following
GitHub publisher under **Manage project → Publishing**:

| Field | Value |
| --- | --- |
| Owner | `afermg` |
| Repository | `trommel` |
| Workflow filename | `release.yml` |
| Environment | `pypi` |

Registration is an external PyPI account setting: committing these files does
not register it. Do not create a pending publisher for this existing project.
Inspect existing publishers and remove obsolete publishers only after verifying
the replacement works. Do not create or store a long-lived PyPI API token.

The GitHub `pypi` environment should allow only `v*` tags and require approval
from `afermg`. Self-review is allowed for the single-maintainer release workflow;
approval remains a separate explicit step. Only the publish job receives
`id-token: write`; it downloads the artifacts built and checked by CI and does
not check out or execute repository code. PyPA publishing uses OIDC and default
artifact attestations.

## Release

1. Update `pyproject.toml`, `src/trommel/__init__.py` and `CHANGELOG.md` together.
2. Refresh `uv.lock`, run validation and merge the intended release commit.
3. Publish a GitHub release with a matching `v<version>` tag, such as `v0.2.0`.
4. The workflow verifies the tag, reruns CI and builds the distributions.
5. Review and approve the `pypi` deployment, then verify the published package.

Normal pushes, pull requests and manually dispatched CI runs never publish.
Creating the repository and configuring publishing do not authorize a release.

## Extraction provenance

The package was extracted from the working tree based on monorepo commit
`704c365e621e456e9b5ad8d43f72dfb5c5fad4d0`, including the then-uncommitted 0.2.0
redesign. Earlier history remains in the monorepo; this is a new standalone
repository, not a rewritten copy of the monorepo's full history.
