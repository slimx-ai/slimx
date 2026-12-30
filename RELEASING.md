# Releasing SlimX

Choose a version for the reviewed changes and record compatibility and migration notes
in the changelog. Use the exact source commit to identify a build.

## Version lives in two places

Keep these in sync on every release (the README shows the version via its PyPI badge, so
there's nothing to bump there):

1. `pyproject.toml` → `version = "X.Y.Z"`
2. `slimx/__init__.py` → `__version__ = "X.Y.Z"`

## Prepare the change

Update both version fields, add a dated changelog entry and refresh `uv.lock` with
`uv lock`. Commit the reviewed files on a branch. Run the tests and integrate the
change through review.

## Verify the approved commit

Start from a clean checkout of the approved commit. Set `VERSION` to the reviewed
version without the `v` prefix and `RELEASE_COMMIT` to the full approved SHA.

```bash
set -euo pipefail
test "$(git rev-parse HEAD)" = "$RELEASE_COMMIT"
test -z "$(git status --porcelain)"
test ! -e dist
uv sync --locked --extra dev
uv run --locked --extra dev python -c 'from importlib.metadata import version; import slimx,sys; assert version("slimx") == slimx.__version__ == sys.argv[1]' "$VERSION"
uv run --locked --extra dev ruff check .
uv run --locked --extra dev pyright
uv run --locked --extra dev pytest -q
uv run --locked --extra dev python -m build
uv run --locked --extra dev twine check dist/*
```

## Publish the verified build

Continue in the same shell after approval. If any step fails, stop and inspect the
local and remote identities before retrying.

```bash
set -euo pipefail
test "$(git rev-parse HEAD)" = "$RELEASE_COMMIT"
tag="v$VERSION"
git tag -a "$tag" -m "$tag" "$RELEASE_COMMIT"
git push origin "refs/tags/$tag"
remote_commit=$(git ls-remote --exit-code origin "refs/tags/$tag^{}" | cut -f1)
test "$remote_commit" = "$RELEASE_COMMIT"
uv run --locked --extra dev twine upload dist/*
```

## Notes

- **Run `pyright` over the whole repo**, not just `slimx/` — CI checks the tests too.
- **Tag each release once.** Check `git tag --list 'v*'` before choosing a version.
  Never move a published tag or reuse a version for different bytes. A stack tag records
  which source a downstream product used. It does not publish a SlimX package.
- **Docs site.** If the change touches `docs/`, publish with `uv run mkdocs gh-deploy`
  (or let the docs workflow handle it). Mermaid diagrams render via the
  `pymdownx.superfences` config in `mkdocs.yml`.
- **Don't rewrite pushed history.** If a past commit is mislabeled (e.g. a lockfile
  bump titled "release: v0.7.0"), leave it — a cosmetic label isn't worth a force-push.
