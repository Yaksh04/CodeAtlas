# User test: are the tours useful?

Spec F6 is done only when a few classmates who are new to the repository rate its tour useful.
**Not yet run.** Takes about 30 minutes per person.

## Who
At least 4 people who can read Python and have not worked on the target repository. Use Flask
only for people who do not know Flask well; otherwise use another indexed Python project. People
who built CodeAtlas do not count.

## Setup
1. Index the repository and, if there is quota, add the model's wording:
   `codeatlas tour <repository> --rev <commit> --narrate`
2. `codeatlas serve`, open the page, choose **Tour the code**.

Write down the commit, and whether the tour was narrated.

## Tasks (15 minutes)
Half the people (A) use the tour; the other half (B) use only the files in an editor. Give both
the same questions, in the same order, and time each.

For the second repository, replace these with five questions written by its author **before**
looking at the tour.

| # | question about Flask |
|---|---|
| 1 | Name the main parts of the project and what each does. |
| 2 | Which function receives an incoming request first, and what does it call next? |
| 3 | Where would you add behaviour that runs before every request? |
| 4 | Which file would you read first to understand command-line handling? |
| 5 | Where is a response built from a view's return value? |

Mark each answer right, partly or wrong against the code, without knowing which group gave it.

## Rating (group A, then group B after they have also seen the tour)
1 = strongly disagree, 5 = strongly agree.

1. The map helped me see how the project is divided.
2. The walkthroughs followed paths that matter.
3. The descriptions were accurate.
4. The reading list is where I would want to start.
5. I would use this on my first week in a new codebase.

Then ask: what was missing? What was wrong or misleading? (write it down word for word)

## Report
Number of people; right answers and time per group; the five ratings (every value, and the
median); all comments. With this few people, report them as observations: no difference between
the groups can be called reliable. Decide **before** running what counts as "useful"; suggested:
median of at least 4 on questions 2 and 5.

## Care
Participation is voluntary, no names in the results, and people may stop at any time. If the
results leave the course, ask your supervisor whether consent in writing is needed.
