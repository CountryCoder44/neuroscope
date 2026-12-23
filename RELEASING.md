# Releasing

Nothing has been published yet. Uploading to PyPI is permanent: a version number
can never be reused, even after deleting it. Only the project owner does this.

## Before the first release

1. Decide the name in the copyright line of [NOTICE](NOTICE), and in the copy in
   each package.
2. Check on [pypi.org](https://pypi.org) that these names are free:
   `neuroscope-contracts`, `neuroscope-core`, `neuroscope-monitor`, `neuroscope-studio`.
3. Create a PyPI account and turn on two-factor authentication.

## Every release

1. Set the same version in the four `packages/*/pyproject.toml` files. When the
   second number changes, also change the `==0.1.*` requirements.
2. Date the version in [CHANGELOG.md](CHANGELOG.md), run `uv lock`, and wait for CI to
   pass on `main`.
3. Build: `uv build --all-packages --clear -o dist`. Expect eight files.
4. Test them in a new environment, away from this folder:

   ```
   uv venv release-test
   uv pip install --python release-test --find-links dist neuroscope-studio
   ```

   Start `neuroscope-studio` from that environment and train an example.
5. Try the upload on [TestPyPI](https://test.pypi.org) first:
   `uv publish --publish-url https://test.pypi.org/legacy/ dist/*`
6. Publish: `uv publish dist/*`. It asks for an API token. Never commit the token.
7. Tag the commit, for example `git tag v0.1.0`, and push the tag.
