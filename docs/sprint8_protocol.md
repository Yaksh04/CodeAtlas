# Sprint 8: onboarding tours — protocol

Written 2026-11-30, **before** `codeatlas.tours` existed. Results are appended at the end; the
parts above them are not edited to fit.

## Question
Does a tour built from the code graph recover the main flows of a repository?

## Check sets
- `datasets/flask_flows.jsonl`: 10 flows of Flask 3.1.3 (the target repository).
- `datasets/steam_flows.jsonl`: 5 flows of the second repository.

A flow is a set of 3 to 7 definitions that matter in it. Both sets were **written by Claude (AI)**
from reading the source. The same AI then designed the generator, so the sets are not
independent of it, and Flask is well known to the model. The spec asks for hand-written flows: a
teammate should write their own **without looking at a generated tour** and rerun
`codeatlas eval-tour`.

## Generator, fixed before the first run
- **Entry points** (library code only, tests excluded): `main` functions, `__main__` blocks,
  command-line decorators, route decorators, scripts that no module imports, and the public API
  (names a top-level package re-exports; for a class, `__call__` and its public methods).
- **Reach** of an entry point: definitions reachable through *resolved* calls, at most 6 deep.
- **Choice of walkthroughs**: entry points by reach, largest first; one is skipped when it is
  already a step of a chosen walkthrough, or when 70% or more of what it reaches (itself
  included) is already shown. Entry points that reach nothing are ignored. At most **8**.
- Applying a decorator is not counted as a step of the decorated function. `docs/` and
  `examples/` folders are not library code. "Public methods" of a class include inherited ones.
- **Steps** of a walkthrough: start at the entry point; repeatedly add the called definition with
  the largest reach among those called by a step already chosen (ties: shallower, then earlier
  call line), at most **10** steps; present them depth first in call-line order.

## Metrics
- **Step recall** of a flow: the largest share of its definitions found in any one walkthrough.
- **Flow recovered**: step recall of at least 0.5.
- **Steps shown anywhere**: share of all flow definitions that appear in some walkthrough.

Order within a walkthrough is not scored.

## Comparisons
- `breadth_first`: the same walkthrough choice and size, but steps added breadth first in
  call-line order (no preference for reach).
- `central`: as many definitions as the tour shows in total, taken by PageRank on the resolved
  call graph. Only "steps shown anywhere" applies.

With 10 and 5 flows no difference can be called reliable; counts are reported as counts.

## Rules
- The first run on both repositories is reported whatever it shows.
- Any later change to the generator is listed as a deviation, with the first numbers kept.
- Done in the spec also needs every step's citation to pass the checker (reported) and a user
  test with people new to the repository ([user_test.md](user_test.md), not yet run).

## Results: first run (2026-11-30)
| | Flask, 10 flows | second repository, 5 flows |
|---|---|---|
| walkthroughs, definitions shown | 8, 36 | 8, 62 |
| flows recovered: tour | 4 | 4 |
| flows recovered: breadth first | 4 | 3 |
| mean step recall: tour / breadth first | 0.378 / 0.313 | 0.767 / 0.527 |
| flow definitions shown anywhere: tour / breadth first / central list | 0.447 / 0.362 / 0.128 | 0.800 / 0.600 / 0.440 |
| citation checks: steps, call lines | 40/40, 32/32 | 66/66, 58/58 |

Flask flows recovered: request handling (1.00), error handling (0.83), development server (1.00),
URL building (0.75). Missed: route registration, blueprint registration, `flask run`, template
rendering, session, configuration. Second repository: only the training pipeline was missed.

With 10 and 5 flows these are counts, not reliable differences.

### Why flows were missed (exploratory: looked at after the run)
| question | Flask | second repository |
|---|---|---|
| recovered if **every** entry point had a walkthrough | 8 of 10 (mean step recall 0.69) | 4 of 5 |

- **The limit of 8 walkthroughs.** Flask has 72 entry points that call something, nearly all from
  its public API. Choosing by reach fills the places with large and near-duplicate paths (two
  `send_static_file`, two template registration methods); small flows that matter, such as
  configuration, rank 30th or lower.
- **Dynamic calls.** `flask run` and the session flow cross calls through objects whose type the
  graph cannot know (ambiguous edges), which walkthroughs do not follow. The second repository's
  pipeline calls its stages through a list of functions, so there is no edge at all.
- No route decorator was found on Flask, as expected of a library.

Untried ideas, to be tested on flows written by someone else: skip a walkthrough that resembles a
chosen one; take at most a few entry points per class; let the reader pick any entry point in the
page; follow ambiguous calls, marked as guesses.

## Deviations
1. After the first run, wording was changed: reStructuredText removed from descriptions, plain
   names where nothing has a docstring, the left-over group named "Other files", single lines
   cited as one number, and each step now carries its first lines of code. The selection of groups,
   entry points and steps is unchanged and all figures above were reproduced afterwards.
2. The generator was **not** changed to recover more flows.

## Reproduce
```
codeatlas eval-tour --flows datasets/flask_flows.jsonl datasets/steam_flows.jsonl --results-dir results/sprint8
```

## Part 2: model wording
Added 2026-12-01, **before** any model was asked to narrate a tour.
`codeatlas tour --narrate` on both repositories (`gemini-3.5-flash-lite`, tour prompt version 1,
unchanged), one run each. Reported: sentences offered, sentences rejected by the citation check,
failed calls, and the faithfulness judge's labels for the kept sentences
([faithfulness_protocol.md](faithfulness_protocol.md); same limits). The choice of groups and
steps does not change, so flow coverage is not re-measured.

### First narration (2026-12-02, tour prompt version 1)
| | Flask | second repository |
|---|---|---|
| sentences offered / rejected | 44 / 12 (27%) | 69 / 35 (51%) |
| groups narrated | 4 of 5 | 2 of 4 |
| steps narrated | 28 of 40 | 32 of 66 |
| failed calls | 0 | 0 |
| kept sentences judged supported / partly / unsupported | 32 / 4 / 0 of 36 | 32 / 5 / 0 of 37 |

The judge got one call per group or walkthrough.

**All 47 rejections had the same cause** (found by replaying the replies from the cache): the model
wrote `[path lines 10-24]`, copying the heading of the excerpts, and the checker reads only
`[path:10-24]`.

3. **Deviation:** after that run the narration prompt (now version 2) spells out the citation form
   with an example. The checker was not changed. Answers are not affected by the change, and their
   saved runs hold only 2 citations in the unread form.

### Second narration (2026-12-02, prompt version 2)
| | Flask | second repository |
|---|---|---|
| sentences offered / rejected | 44 / 0 | 69 / 0 |
| groups narrated | 4 of 5 | 3 of 4 |
| steps narrated | 40 of 40 | 66 of 66 |
| kept sentences judged supported / partly / unsupported | 44 / 4 / 0 of 48 | 64 / 10 / 0 of 74 |

A passing citation did not make every sentence true: the judge found about 1 in 10 only partly
shown by its lines, and no person has checked the judge. Choice of groups and steps is unchanged.

## Not done
- Flows written by a person (see "Check sets").
- The user test.
