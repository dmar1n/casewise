# Contributing

Bug reports, ideas and pull requests are welcome. For larger changes, please open an issue first, so that we can agree on the approach before you spend time on it.

## Set up

You need [uv](https://docs.astral.sh/uv/). It installs the right Python version and all dependencies:

```console
git clone https://github.com/dmar1n/casewise.git
cd casewise
uv sync
uv run pre-commit install
```

## Test

```console
uv run pytest                          # tests on one Python version
uv run pytest --cov                    # the same, and list the code that no test runs
uv run tox run -m test                 # tests on every supported Python version
uv run tox run-parallel                # everything that runs on GitHub
uv run tox run -e docs                 # build the documentation and test its examples
uv run pre-commit run --all-files      # lint, format, type and security checks
```

tox downloads the Python versions you do not have.

GitHub runs everything for pull requests and releases. A push to `main` only runs the tests on Python 3.11 and the lint, format, type and security checks.

## Before you open a pull request

- Add a test that fails without your change.
- Add a line under *Unreleased* in [CHANGELOG.md](CHANGELOG.md) if users will notice the change.
- Update the documentation in `docs/source/` if you change a command, a setting or the Python API.
- Do not add language-specific rules. casewise learns these differences from the corpus.
- If a change can affect accuracy or speed, include results from the [benchmarks](benchmarks/README.md).

Only add text to the repository, for example in tests, if its licence allows that.

## Release a version

Maintainers only. The version number follows [Semantic Versioning](https://semver.org/).

1. Set the new version with `uv version 0.2.0`.
2. In `CHANGELOG.md`, rename *Unreleased* to `[0.2.0] - YYYY-MM-DD`, add an empty *Unreleased* section above it and update the links at the end of the file.
3. Merge these changes into `main`.
4. Tag the merged commit and push the tag:

   ```console
   git tag 0.2.0
   git push origin 0.2.0
   ```

GitHub then runs all tests, publishes the package on PyPI and creates a release with the text from the changelog. It stops before publishing if the tag, the version and the changelog do not match.
