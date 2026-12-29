# AI usage disclosure

Draft for the JOSS submission, written 29 December 2026. **Not final: the items
marked CONFIRM can only be answered by the author, and one of them is the whole
point of the disclosure.** This file is the working text; JOSS expects the
disclosure as part of the submission, so the final wording belongs in `paper.md`
or the submission form rather than here.

JOSS requires two things of a submission developed with generative AI: a
disclosure naming the tools and versions and where they were used, and an
affirmation that human team members thoroughly reviewed, modified and validated
all AI-generated content while making the primary architectural and design
decisions. Both are statements of fact. They are not formalities, and the second
one in particular should be read carefully before it is signed.

## Tools and versions

Development used **Claude Code**, Anthropic's command line coding assistant.

CONFIRM: the full list of model versions. The repository records only one. Twelve
commits, all dated 4 November 2026, carry `Co-Authored-By: Claude Opus 5.5`. The
other 102 commits carry no trailer, so the history does not say which model was
used for them, and the sessions themselves are not in the repository. The author
is the only person who can state what was used between 21 September and 29
December 2026. Do not let this draft guess it.

CONFIRM: whether any other assistant was used at any point.

## Where it was used

AI assistance was used across the repository: library code under `src/`, the test
suite under `tests/`, the worked examples under `examples/`, the tutorial
notebooks under `notebooks/`, the documentation, and the drafting of this paper.
There is no part of the package to which it did not contribute.

It is **not** used at runtime. The package contains no model call, no inference
step and no LLM in any pipeline: the command line interface and the MCP server
are thin wrappers over library functions, which is a design constraint recorded
in the repository's own contributor guidance rather than an afterthought.

## Human review and validation

Every change reached `main` through a pull request opened for review and merged
by the author. No commit was pushed to `main` directly.

The validation that matters for a scientific claim was done against numbers
published by an outside authority, not against the package's own output:

- WGS84 surface area, against the published figure 5.100656217e14 m2 rather than
  against a restatement of the formula used to compute it.
- ICES statistical rectangles, against 6,000 rectangles fetched live from the
  ICES reference layer service.
- ICES area polygons, against ICES's own published `Area_km2` for all 66 areas.
  This check is what exposed two defects in the polygon handling, because the
  computed bounds fell on the impossible side of the published figure.
- ICES ecoregions, against EMODnet's independent per-c-square ecoregion labels,
  agreeing on 99.872 per cent of 34,038 c-squares.
- EEA reference grid cell codes, against a published example code.
- UTM zone assignment, against the published zone exceptions for Norway and
  Svalbard. This check found two wrong zones, one of them a zone that does not
  exist in that latitude band at all.
- CHELSA's published bioclimatic layers, against CHELSA's own monthly layers.
  This check found that `bio4` is one hundred times the population standard
  deviation and that `bio15` is a coefficient of variation in percent rather than
  the documented unit, neither of which is stated in the data's own
  specification.

The test suite stands at 274 tests. Several regression tests were verified by
reintroducing the defect they describe and confirming that they fail, rather than
by assuming that a passing test proves anything.

Three errors of the author's own were found and corrected in this way during
development, each recorded in the commit that fixed it: an explanation asserted
in a test docstring before it had been verified, a guard test whose assertions
ran over an empty set, and a test whose expected value had been taken from the
buggy behaviour it was meant to catch.

## Primary architectural and design decisions

These were made by the author. They are listed because JOSS's 2026 scope criteria
ask for evidence of problem framing and key design decisions rather than for
proxies of effort, and because several of them were made by rejecting what the
assistant proposed:

- The problem framing: delivering data onto statutory reporting grids such as the
  EEA reference grid on demand from a single equal-area store, rather than
  storing a separate datacube per reporting grid.
- NESTED ordering only, and `ellipsoid="WGS84"` passed explicitly everywhere,
  because the underlying library defaults to a sphere and a wrong ellipsoid is
  silent rather than loud.
- Occurrence records are read on request and never mirrored, so the package
  converts data rather than redistributing it. This was extended to a rule for
  restricted sources: a credential path lets whoever has access convert their own
  extract, and nothing restricted enters the repository. Protected Planet was
  rejected as a source on these grounds, because its terms bar sub-licensing
  within derivative works.
- Library first. The command line interface and MCP server wrap library
  functions, and no LLM appears in any pipeline.
- Tutorials belong in this repository; scientific use cases belong in their own
  repositories, so that the library's documentation does not become the argument
  for a particular result.
- Features before evidence: the capability is built and validated first, and the
  scientific claim is made afterwards from measurements, not alongside them.
- An optional dependency on `h3-py`, added by the assistant for a grid
  comparison, was removed as unjustified.
- A planned study using hourly Climate DT data was abandoned by the author after
  the baseline periods were found not to overlap the target study's at all, which
  made the proposed threshold underivable. The repository created for it was
  deleted rather than left standing with an invalid premise.
- Five further use cases proposed by the assistant were rejected by the author as
  questions about the grid rather than about nature.

CONFIRM: whether to name the rejected proposals at this level of detail in the
final text. It is honest and it is evidence, but it is also unusual in a software
paper, and the author may prefer a shorter statement.

## What this disclosure does not claim

It does not claim the software would exist without the assistant, and it does not
claim the assistant could have produced it without the author. The record shows
both: a large volume of code written quickly, and a sequence of design decisions,
rejections and external validations that came from the author.
