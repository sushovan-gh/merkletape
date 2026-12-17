"""Real time sources captured at import time.

Merkletape's own observational timing uses these references so that an active BoundaryGuard
(which patches time.time and friends for user code) never sees or affects internal reads.
"""

import time

wall_ns = time.time_ns
monotonic_ns = time.monotonic_ns
perf_ns = time.perf_counter_ns
