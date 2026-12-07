# CodeAtlas web page

Next.js (static export), the Monaco code viewer and a React Flow code graph, served by
`codeatlas serve`.

```
codeatlas index <repo> --rev <sha>       # the page lists what is already indexed
python scripts/web.py install            # npm packages, kept outside the checkout
python scripts/web.py build              # -> <data dir>/web-dist
codeatlas serve                          # http://127.0.0.1:8000
```

While changing the page: run `codeatlas serve` and `python scripts/web.py dev`, then open
http://127.0.0.1:3000. `python scripts/web.py test` runs the unit tests and the type check.
Outside a synced folder, plain `npm install`, `npm test` and `npm run build` work here too.

| path | contents |
|---|---|
| `app/page.tsx` | the one page: ask or tour on the left, code and graph on the right |
| `components/` | answer with citation buttons, trace panel, tour, code viewer, graph |
| `lib/` | API calls, the event-stream parser, citation splitting, graph and map layout (tested) |
