# An averaged set posterior — short design

Status: APPROVED by the owner, 2026-12-07.

## Intent

The development training of the sets design missed the pass rule twice: at two seeds of three, the 95 % interval of
one or two parameters (mostly the time scale, at its low end) is slightly too narrow, 1 to 7 cells in 1,000 short; the
third seed, less sharp, passes. Single trained networks of this kind are known to come out over-sure in their tails, and
averaging several is the usual remedy. The owner chose, on 2026-12-07: combine several trainings into one posterior that
draws from each in turn, judge it by the same pass rule, and, if it passes, confirm with three fresh seeds before
stage 3 and the deletions.

## Goals

- One posterior made from several set trainings of the same design, saved as a record of its own and used by name, like
  any set posterior, by `sets sbc`, `sets ppc`, `sets step` and `sets infer`.
- Its draws: each draw comes from one member, chosen at random with equal chance (so a correct averaged posterior gives
  evenly spread ranks); its density is the members' densities averaged.
- Judged by the unchanged pass rule (calibration at the three designs, the floor, the predictive check).

## Non-goals and anti-goals

- No change to how a set is trained, to `fit_state.FIT_CODE`/`FIT_CONSTANTS`, to `set_fit_state.SET_FIT_CODE`'s code,
  to `core/Solvers/sdeint.py` or `core/Simulator/`; nothing today's path computes changes; no window control yet.
- Not weighted averaging, not picking the best seed, not a distilled single network.
- A narrowing round from an averaged posterior, and `sets input-use` on one (which measures what one network reads), are
  refused, under the posterior, naming why; the members' own input-use records stand.
- Anti-goal: an averaged posterior that passes only because it is vague. The floor (0.69 of the prior's spread) still
  binds, and the verdict reports its narrowing beside each member's.

## The design

- A new mode, `python -m core sets average --posterior A --posterior B --posterior C --name N` (two or more), writes a
  record of kind `posterior`, mode `sets`, whose body names its members in order and copies their shared conditioning;
  its parents are the prior and the members. Refused before anything is written, under the posterior: fewer than two
  members, a member named twice, a narrowed member, members of another model, box, experiment, statistic sets, encoder or
  flow shape, prior, simulator version, record clock or step divisor than each other, or one that does not load.
- Reading it loads each member through today's loader (every check it makes) and refuses, under the posterior, a member
  missing or changed since. The averaged posterior holds the members' networks; each member reads the recordings through
  its own encoder; draws and densities are put in the first member's z-scored coordinates (the members' differ by seed).
- An observation's in-distribution warning fires when any member's would.
- The verdict's runs (all from the command line, scratch store `dev-store`, each run alone on the card): average the
  three long trainings and run `sets sbc` and `sets ppc` at the three designs and `sets step` at bench, judged; average
  the three one-hour trainings and run the same, reported (does averaging rescue shorter trainings?). On a pass, three
  fresh long trainings (seeds 4, 5, 6, the same command and 6-hour guard, about 18 hours on the card), averaged and
  judged the same way; stage 3 waits for that.

## Approaches considered

1. **A saved averaged posterior, read by every command by its name** (chosen): one id for the averaged answer, so a
   check's or an inference's record names one parent, and the later window can list it like any posterior.
2. A flag naming several posteriors on each command: no new record, but every check's record would carry several
   parents and every command would grow the flag; inference would have to repeat the list each time.
3. Averaging inside the checks only (each check draws from each training in turn): the cheapest build, but it gives
   no posterior anyone can infer with, so a pass would not carry to stage 3.

## Left to the builder

The record's exact layout inside the store's posterior body keys; how the averaged reading presents the members to the
checks (the checks reading it as they read one posterior, with the fewest edits); the tests (a two-member average of
the tiny test posteriors, its draws' member shares, its density against the members' by hand, every refusal, a card
test); the guide pages (`command-line.md`, `science.md`, `testing.md`) and the refusal registry's count.
