# Contributing

Bug reports, questions and pull requests are welcome, including from people who
have never contributed to a software project.

## Ask a question or report a problem

Open an [issue](https://github.com/annefou/healpix-connector/issues). For a wrong
or surprising result, please include:

- the code you ran, reduced as far as you can;
- what you expected and what you got;
- the result's `provenance`, which holds the version, query and taxonomy;
- the level you worked at.

Repositories change their services without notice, so a connector that worked last
month and fails today is worth reporting.

Support is provided through issues by the maintainer, Anne Fouilloux (LifeWatch
ERIC), as time allows. There is no guaranteed response time.

## Set up

Development uses [pixi](https://pixi.sh), which installs everything from the
committed lock file:

```bash
git clone https://github.com/annefou/healpix-connector
cd healpix-connector
pixi run -e test test
```

The tests run offline, on synthetic fields and recorded responses. The Climate DT
tests need a larger environment: `pixi run -e climatedt test`.

## Make a change

1. For anything larger than a fix, open an issue first so we can agree on the approach.
2. Work on a branch and open a pull request against `main`.
3. Add a test. Where a published value exists, test against it rather than against
   this package's own output.
4. Give anything public a docstring: the API reference is generated from them when the
   site is built (`pixi run -e docs docs` to see it). If you changed a tutorial, edit its
   `.py` file and run `pixi run -e notebooks notebooks`.
5. Add a line to `CHANGELOG.md` under *Unreleased*.
6. If you used an AI assistant, say so in the pull request, with its name and version.

If you add a dependency, put it in `pixi.toml` and commit the updated `pixi.lock`.

## Rules that keep results correct

Breaking one of these gives wrong numbers without an error:

- Cell ids are always in NESTED order.
- Always pass `ellipsoid="WGS84"` to healpix-geo, whose default is a sphere. Use
  `healpix_connector.conventions.ELLIPSOID`.
- Records are matched in time on `eventDate`, never on publication date.
- Records are read on request and never stored in this repository.
- A repository's own quality flags are passed through, not used as filters.

## Add a connector

`normalise` must return every field in `connectors._common.CORE_FIELDS`, plus the
repository's own fields, and the connector should reuse the helpers in that module.
Add it to `CONNECTORS` in `tests/test_connector_contract.py`, which checks this.
