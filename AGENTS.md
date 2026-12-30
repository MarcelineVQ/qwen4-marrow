# Rules for changes to the engine

- **Record every change that is meant to make programs for the card faster, before a long speed test:** the version before and the new one with `check/record.sh`, then
  `python3 check/programs.py BEFORE.sqlite AFTER.sqlite`. It shows what each program takes in a writing round, down to 0.1 ms, which words a second can't, and whether others got slower.
  A small test that repeats one program can promise two or three times too much. Report the gain in the engine, not that of the small test.
- **Every change goes through `check/change.py FOLDER BEFORE AFTER` before it is added to main**. One command shows whether
  the results are the same to the last digit and if not, whether they got worse, how fast it reads and writes at each length, gains of 1% in turns, and that the server works. Don't run single
  checks for what it covers. The full coding test in Pi is for milestones: one run of it varies by several hidden tests, as even the time of a folder sends it another way.
- **`STACK` must be 0** for every program that runs while writing: `cuobjdump -res-usage build/kernels.fatbin`. An array or the arguments, indexed with a number that isn't constant, go to slow
  memory: 8 bytes cost 1.5 us a start, 128 cost 8. Give a joined program its own name, as adding to a shared one can slow its other uses down.
- Small tests without the model first; the full model for what passes them.
- Same text, same answer: a new way must give the same bits, or the user decides.
- What helps writing is also measured on reading, and the other way round.
- Unload the card as soon as a test is done.
- A version is made only when something is published: `VERSION` in `main.blood`, a part in `CHANGELOG.md`, and the git tag `vX.Y.Z` on that commit of `main`. Push the tag by its name, never `--tags`.
