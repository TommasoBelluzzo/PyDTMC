# Contributing to PyDTMC

Contributions to PyDTMC are welcome. They may include bug reports, feature requests, code fixes and enhancements, additional tests, documentation improvements, and usage examples.

## Issues

Use the [issue tracker](https://github.com/TommasoBelluzzo/PyDTMC/issues) to report bugs or request features.\
Before opening an issue, check whether a similar issue already exists.

When reporting a bug, use the bug report template and provide the following information:
* A minimal, reproducible example.
* The expected and actual behavior, including any relevant error messages.
* The current working environment.

When proposing new functionality or substantial changes, open an issue before beginning the implementation to discuss the scope and approach.\
For scientific contributions, include relevant mathematical definitions, methodological details, and bibliographic references where applicable.

## Development

Fork the [repository](https://github.com/TommasoBelluzzo/PyDTMC), clone your fork, and create a virtual environment:

```bash
git clone https://github.com/YOUR-USERNAME/PyDTMC.git
cd PyDTMC
python -m venv .venv
```

Activate the virtual environment:
* Linux & MacOS: `source .venv/bin/activate`
* Windows: `.venv\Scripts\Activate.ps1`

Install PyDTMC in editable mode with its development dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[lint,docs,package,build,tests]"
```

The development dependency groups are defined in `pyproject.toml`.\
[Graphviz](https://graphviz.org/) must be installed separately and available on the system path for extended graph rendering.

Create a branch from `master` for your changes:

```bash
git switch -c descriptive-branch-name master
```

## Project Structure

| Path              | Description                                      |
| ----------------- |--------------------------------------------------|
| `pydtmc/`         | Public API and internal implementations.         |
| `docs/source/`    | Sphinx documentation configuration and sources.  |
| `examples/`       | Standalone usage examples and Jupyter notebooks. |
| `tests/`          | Unit tests and supporting test utilities.        |

## Coding Conventions

Adopt these general guidelines:
* Follow the naming, formatting, type annotation, and organizational conventions established in the existing source code.
* Keep changes focused and avoid unrelated refactoring.
* Preserve backward compatibility whenever possible.
* Numerical implementations should ensure mathematical correctness, account for relevant boundary cases, and maintain numerical stability.

PyDTMC uses `Flake8` and `Pylint` for static code analysis.\
Run the following checks from the repository root before submitting code changes:

```bash
python -m flake8 .
python -m pylint pydtmc/
python -m pylint docs/
python -m pylint tests/
```

## Testing

PyDTMC uses `pytest` for unit testing and `pytest-benchmark` for performance benchmarking.\
Many tests are automatically parametrized using JSON fixtures located in the `tests/fixtures/` directory.\
The fixture-loading mechanism is implemented in `tests/conftest.py`.

Follow these general guidelines:
* Include appropriate tests for new functionality and regression tests for bug fixes.
* Cover relevant edge cases and boundary conditions.
* Use fixed random seeds for reproducible stochastic tests.
* Follow the existing numerical tolerance conventions.
* Modify expected values only when justified by a correction or an intentional change in behavior.
* When changing fixture files, preserve the existing field names, field ordering, and formatting conventions.

Run the test suite from the repository root:

```bash
python -m pytest --benchmark-skip tests/
```

To generate a coverage report using the project configuration:

```bash
python -m pytest --benchmark-skip --cov --cov-config=pyproject.toml tests/
```

## Documentation

PyDTMC uses `Sphinx` and `reStructuredText` to generate its official documentation.

Follow these general guidelines:
* Update the relevant docstrings, documentation pages, and examples when introducing new functionality or changing existing behavior.
* Document mathematical notation, input parameters, return values, applicability conditions, and exceptions where relevant.
* Include scientific references for specialized algorithms, methodologies, models, and theoretical foundations.
* Include general background references in the bibliography rather than in individual docstrings.
* Ensure that publications cited in docstrings also appear in `docs/source/bibliography.rst`, without duplicate entries and with consistent bibliographic details.

Build and validate the documentation locally:

```bash
cd docs
python -m sphinx -b html -anW --keep-going source build/html
python -m sphinx -b doctest -an source build/doctest
python -m sphinx -b linkcheck -an source build/linkcheck
python -m sphinx -b coverage -an source build/coverage
```

The generated HTML documentation is available at `docs/build/html/index.html` relative to the repository root.\
Investigate external link failures before adding exceptions to `docs/source/conf.py`.

## Pull Requests

Before submitting a pull request, ensure that:
* The changes follow the existing coding and documentation conventions.
* The changes are limited to the intended scope.
* Backward compatibility has been considered.
* All existing and newly added tests pass locally.
* Documentation and examples have been updated where applicable.

To submit a pull request:
* Commit your changes to the dedicated branch and push it to your fork.
* Open a pull request against the `master` branch of the main repository.
* Complete the pull request template appropriately.
* Reference related issues where applicable.

The [continuous integration workflow](https://github.com/TommasoBelluzzo/PyDTMC/actions/workflows/continuous_integration.yml) validates the package across supported Python versions and operating systems.\
Address any continuous integration failures related to your changes and respond to review feedback before the pull request is merged.