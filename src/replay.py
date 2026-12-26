"""Real loopback tests, with offline checks performed only after the server responds."""

import json
import threading
import time
import urllib.error as exc
import urllib.request as req

import numpy as np
import pandas as pd

from online import examples, make_http, payload
from project import CODE, LOG, RES, csvout, digest, dump, note, now


def main():
    demo = examples()
    output = []
    faults = []
    restarts = []
    reference = {}
    saved = pd.read_csv(RES / "HPS_predictions.csv", dtype={"window": str})
    joined = saved[saved.arm == "RealAE"].set_index(["sample", "window"])
    ref = pd.read_csv(RES / "duplicate_predictions.csv").set_index(["sample", "scheme"])
    opener = req.build_opener(req.ProxyHandler({}))

    def post(packet):
        data = packet if isinstance(packet, bytes) else json.dumps(packet).encode()
        r = req.Request(url, data, headers={"Content-Type": "application/json"})
        t = time.perf_counter_ns()
        try:
            with opener.open(r, timeout=10) as f:
                code = f.status
                v = json.loads(f.read())
        except exc.HTTPError as e:
            code = e.code
            v = json.loads(e.read())
        return code, v, (time.perf_counter_ns() - t) * 1e-6

    note("http_start", program=digest(CODE / "online.py"))
    order = list(demo)
    for attempt in range(3):
        with make_http(0) as server:
            url = f"http://127.0.0.1:{server.server_port}/predict"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                note("listening", address=url, reload=attempt)
                if attempt:
                    for sid in order[::10] + ["HPS-TE00102", "HPS-TE00050"]:
                        c, o, d = post(payload(demo[sid]))
                        same = reference[sid] == o
                        restarts.append(
                            dict(cycle=attempt, sample=sid, code=c, identical=same, elapsed_ms=d)
                        )
                        assert c == 200 and same
                    continue
                with (LOG / "requests.jsonl").open("w", encoding="utf8") as f:
                    for sid, s in demo.items():
                        earlier = []
                        for j in [1, 2, 3, 4]:
                            pkt = payload(s, j)
                            c, o, d = post(pkt)
                            assert c == 200
                            r = o["tracks"][-1]
                            hat = r["xy"]
                            before = joined.loc[(sid, str(j))]
                            diff = np.linalg.norm(
                                np.array(hat) - np.array([before.pred_x, before.pred_y])
                            )
                            # Compare earlier coordinates under re-batching with no query look-ahead.
                            gap = max(
                                [
                                    np.linalg.norm(np.array(t["xy"]) - old)
                                    for t, old in zip(o["tracks"][:-1], earlier)
                                ]
                                + [0]
                            )
                            assert max(gap, diff) < 1.0e-4, (sid, j, gap, diff)
                            earlier.append(hat)
                            if j == 4:
                                assert (
                                    o["stop"] == ref.loc[(sid, "Stop"), "n"]
                                    and o["guard"] == ref.loc[(sid, "Guard"), "n"]
                                )
                                reference[sid] = o
                            output.append(
                                [
                                    sid,
                                    j,
                                    *s["truth"],
                                    *hat,
                                    np.linalg.norm(np.array(hat) - s["truth"]),
                                    diff,
                                    gap,
                                    d,
                                    o["stop"],
                                    o["guard"],
                                ]
                            )
                            f.write(
                                json.dumps(
                                    dict(
                                        time=now(),
                                        sample=sid,
                                        input=pkt,
                                        response=o,
                                        code=c,
                                        elapsed_ms=d,
                                    )
                                )
                                + "\n"
                            )
                valid = payload(demo[order[0]], 1)
                tests = [
                    (b"{", "JSON"),
                    ({}, "SIZE"),
                    ({"frames": []}, "SIZE"),
                    ({"frames": [{}]}, "FRAME"),
                    ({"frames": [dict(ms=0, signals={})]}, "EMPTY"),
                    ({"frames": [dict(ms=0, signals={"unknown": -65})]}, "NO_OVERLAP"),
                    ({**valid, "k": 0}, "K"),
                    ({**valid, "k": 21}, "K"),
                    ({**valid, "truth": [0, 0]}, "FIELDS"),
                    ({"frames": valid["frames"] * 2}, "TIME"),
                    ({"frames": valid["frames"] * 5}, "SIZE"),
                ]
                for bad in [True, 5, 0, -128, "-72", None]:
                    tests.append(({"frames": [dict(ms=1, signals={"WAP_001": bad})]}, "RSSI"))
                for h, (p, k) in enumerate(tests):
                    c, v, d = post(p)
                    faults.append([h + 1, k, c, v.get("error"), k == v.get("error"), d])
                    assert c in (400, 422) and k == v.get("error")
            finally:
                server.shutdown()
                thread.join()
    a = pd.DataFrame(
        output,
        columns="sample n true_x true_y pred_x pred_y error offline_gap prefix_gap elapsed_ms stop guard".split(),
    )
    csvout(a, RES / "HTTP_positions.csv")
    csvout(restarts, LOG / "restart.csv")
    csvout(
        pd.DataFrame(faults, columns="case expected status actual passed elapsed_ms".split()),
        LOG / "faults.csv",
    )
    summary = dict(
        normal=len(a),
        faults=len(faults),
        restart=len(restarts),
        cycles=2,
        max_gap=a.offline_gap.max(),
        max_prefix_gap=a.prefix_gap.max(),
        median_ms=a.elapsed_ms.median(),
        p95_ms=a.elapsed_ms.quantile(0.95),
    )
    dump(summary, LOG / "service.json")
    note("http_done", **summary)


if __name__ == "__main__":
    main()
