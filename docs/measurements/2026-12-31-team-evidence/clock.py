import datetime
import json
import time

d = datetime.datetime.now(datetime.UTC)
v = time.time_ns()
last = time.perf_counter_ns()
start = last
jumps = []
i = 0
while time.perf_counter_ns() - start < 75_000_000_000:
    time.sleep(0.002)
    n = time.time_ns()
    now = time.perf_counter_ns()
    if n < v or abs(n - v - (now - last)) > 100_000_000:
        jumps.append([i, v, n, now - last])
    v, last = n, now
    i += 1
print(json.dumps(dict(initial=d.isoformat(), samples=i, jumps=jumps)))
