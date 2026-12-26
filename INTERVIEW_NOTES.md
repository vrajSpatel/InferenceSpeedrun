# Interview notes

Numbers are for 32 concurrent users unless stated. They all come from METRICS.md.

## 0. Baseline: 27 req/s

One request at a time through the PyTorch model with default threads. Everyone else queues, so at 32 users most of the latency is waiting. The profiler shows 98% of the work is the model itself, so tokenization and JSON were not worth optimizing.

## 1. Tuned PyTorch: 30 req/s

Inference mode skips the bookkeeping PyTorch keeps for training, and warm-up moves slow first calls to startup. The thread sweep picked 8, which was already the default, so the gain was about 10% and the runs overlap with the baseline. The lesson is that a sensible default can leave nothing to tune.

## 2. ONNX Runtime: 58 req/s

The model becomes a fixed graph, and ONNX Runtime merges operations (for example, LayerNorm with the addition before it) and uses its own CPU kernels. It nearly doubled throughput with identical labels. The trade-off is an export step that can go wrong silently. My first export passed the same tensor as both inputs, so the exporter merged them and the model answered NEGATIVE to everything. The label comparison test caught it.

## 3. INT8: 93 req/s

Weights are stored as 8-bit integers, which cuts the file from 269 MB to 67 MB and makes the matrix maths cheaper. It cost 0.8 points of accuracy (7 of 872 sentences). This CPU has AVX2 but not VNNI, so 8-bit products can overflow a 16-bit intermediate. Per-channel weights without reduced range changed 2,055 of 4,000 labels, and with reduced range only 6.

## 4. Dynamic batching: 99 req/s

A queue groups up to 4 requests or waits up to 10 ms. The ranges overlap with INT8, so I don't claim a gain. All 8 threads were already busy with one request, and short sentences get padded to the longest in the batch. A lone user's median went from 11 to 32 ms, because of the wait. Batching pays off more on GPUs, which have parallel capacity that one request can't fill.

## 5. Cache: 99 req/s with no repeats, 133 at 30%, 232 at 60%

An LRU cache returns stored answers for repeated text. The gain depends entirely on traffic, so it is reported separately and left out of the headline. The trade-offs are memory and having to clear it when the model changes.

## 6. Parallel workers: 188 req/s

Eight worker threads share one copy of the model and each runs one request on a single thread. Splitting one small inference over 8 threads wastes time on coordination, while separate requests are independent. Throughput doubled. The trade-off is that a lone user waits 24 ms instead of 11 ms, because one request can no longer use every core.

## Ten questions

**1. What was the biggest win?**
ONNX Runtime and parallel workers each roughly doubled throughput. INT8 added about 60%.

**2. Why did batching not help?**
A single request already kept the CPU busy, and padding adds wasted work. On a GPU I would expect a different result.

**3. Why report p95 and not the average?**
An average hides the slow requests. p95 shows what the slower end of users actually see.

**4. How are latency and throughput related in your test?**
Each user waits for an answer before sending again, so users = throughput x latency. At 32 users, 32 / 27.3 is about 1.17 seconds, which matches the baseline p50.

**5. What is the weakness of that kind of load test?**
When the server slows down, users send less, so it hides how bad an overload would get. A fixed arrival rate would show that.

**6. How do you know quantization didn't break the model?**
I ran all 872 validation sentences at every stage, counted changed labels, and test 200 fixed sentences on every push. I chose the INT8 settings on other sentences, so the accuracy number isn't biased by that choice.

**7. Why did you raise the INT8 test limit from 2% to 3%?**
An early INT8 setup differed on 5 of the 200 sentences. I compared seven recipes and none was clearly better at a practical size. INT8 changes about 1.7% of labels overall, so 2% was too close to the true rate for a sample of 200.

**8. How does the batcher avoid mixing up responses?**
Every text is queued with its own future, and results are matched to futures by position. A test sends 500 concurrent requests with random timing and checks each answer.

**9. Why can threads run Python inference in parallel despite the GIL?**
ONNX Runtime releases the GIL while the model runs, and that is 98% of the work.

**10. What would you do for production?**
Limit the queue and reject requests when it is full, run on Linux containers with VNNI CPUs, test with real traffic and a fixed arrival rate, and choose threads by load. If traffic were high enough, I would compare cost per request with a GPU.
