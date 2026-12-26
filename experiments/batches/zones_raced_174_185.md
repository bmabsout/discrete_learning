# zones_raced_174_185: how the rule is read (fixed 2026-12-26 07:08 UTC, before any run)

Condition (4) in the list contradicted itself; the session that runs the test noticed it before starting. It is read as follows:

- A race that was won is sound if no true region is spread over two zones. True regions that are still joined are allowed.
- A region goes by its letter: on `aba` the two outer stretches are one region, so different zones for them are unsound.
- The whole division at the moment the race is won is judged, not only the new cut and not the end.
- If no race is won, (4) is not met.
- (3) is the plain mean over the 12 seeds for each task, at most +10.0 nats.

The verdict is computed by raced_verdict.py (now beside this file), sha256 de800cf39254037c2570b486d65e64f4cc8e7562d8ffb163cedd62bdf35be141, which needs all 120 runs.
