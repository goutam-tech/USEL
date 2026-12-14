# Changelog

All notable changes to USEL are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.1.3] - 2026-12-14

### Added
- MkDocs configuration and API pages for the Schrödinger, Dirac, Maxwell and Black-Scholes packages.
- `test` optional dependency group.

### Changed
- `pytest` is no longer a runtime dependency.
- Updated Pillow to fix known vulnerabilities.
- CI runs `pip-audit` and no longer lists Python 3.10.
- Website and README now describe only implemented features.

### Fixed
- `Matrix` no longer discards the imaginary part of complex data, including complex eigenvectors.
- README quickstart parameters and expected output.
- Misspelled Schrödinger example filenames.

## [1.1.2] - 2026-10-25

### Added
- Added improvements to package version consistency validation.

### Changed
- Updated the release workflow to run after `USEL CI` succeeds on `main`.
- Pinned third-party GitHub Actions to full commit SHAs.

### Fixed
- Fixed package version consistency between `pyproject.toml` and `usel.__version__`.

## [1.1.1] - 2026-10-25

### Fixed
- Synchronized the package version with `pyproject.toml`.
- Improved package version consistency checks.

## [1.1.0] - 2026-10-25

### Added
- Added version consistency checks for project metadata, package version, and changelog sections.

### Changed
- Updated the project version to 1.1.0.

## [1.0.9]

### Added
- Added the frontend page for the GitHub repository (#10).

### Changed
- Updated the HTML filename and project version.
- Updated the GitHub star count in `index.html`.

### Fixed
- Fixed formatting issues.
- Fixed deployment issues.