# Releasing 0.1.0

The local archives are review builds. No publication occurs on a branch push. The release workflow starts on a v-prefixed tag and checks the tag against pyproject.toml. Do not create the tag until the release is approved.

## Before tagging

1. Review the distribution contents, version and license. Verify the project name separately on TestPyPI and PyPI. A missing listing does not reserve the name.
2. Confirm green hosted checks on Linux, Windows and macOS. Have a new user try the quickstart and record the time to first view.
3. On GitHub create environments named testpypi and pypi. Restrict deployment to release tags and require a human reviewer on pypi. The environment name alone does not enforce approval. If reviewers are unavailable, leave production publishing disabled.
4. At both indexes configure a trusted publisher for project neuratrace. Use a pending publisher for a new project. Specify owner pressnoll, repository Neural_Workbench, workflow release.yml and the matching environment. Update those values if the repository moves. Do not store an API token.
5. After explicit authorization, tag the approved commit v0.1.0. The workflow runs CI, builds from the source archive and uploads the wheel and source distribution. Only the two publishing jobs request an OIDC token.

## Index verification

The workflow uploads to TestPyPI first. It downloads only the exact project wheel with dependencies disabled, compares its bytes with the CI artifact, installs dependencies from their normal sources and checks the installed CLI, SDK, HTML snapshot and loopback server. Review these results and the exact artifacts before approving the production environment. Both jobs publish the same CI artifacts. Do not replace an existing public version.

## Local verification

Build the browser assets with pnpm -C web build after installing the locked frontend dependencies. Run python -m build in a clean checkout, then python -m twine check --strict dist/*. Use a fresh environment with CPU PyTorch, install the wheel and run python scripts/smoke_release.py. It runs installed commands outside the checkout with only the environment's executables on PATH and verifies Node is absent.

References: [Python Packaging User Guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/) and [PyPI trusted publishers](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/).
