# Interview notes

## Stage 0: baseline

The server runs the PyTorch model on one request at a time, with PyTorch's default thread settings. A lock makes other requests wait their turn, so under load most of the latency is time spent in the queue. It is simple and predictable, and it gives every later stage something fair to be compared with.

The benchmark container is pinned to specific CPUs instead of being given a CPU quota. With a quota, PyTorch can start a thread for every core it sees and then get throttled, which would make the baseline look worse than it is and the later speedups look better.

Load test users wait for each answer before sending the next request. That means latency and throughput are linked: with 64 users and one request processed at a time, each user waits behind roughly 63 others.
