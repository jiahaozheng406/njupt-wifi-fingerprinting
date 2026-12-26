"""Local inference for genuine, ordered OpenHPS scans. JSON requests contain no target coordinates."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd

from actions import wknn
from model import forward, members
from project import CODE, LOG, PRE, RAW, getsite, load


class Problem(ValueError):
    pass


def examples():
    d, m = getsite("HPS", "test")
    src = pd.read_csv(RAW / "OpenHPS/test/raw/wlan_fingerprints.csv")
    pos = pd.read_csv(PRE / "HPS_test_link.csv")
    keys = d["features"]
    x = src.reindex(columns=keys).to_numpy()
    out = {}
    for i, (name, ix) in enumerate(pos.groupby("sample", sort=False)):
        rows = []
        for z in list(ix.itertuples())[:4]:
            v = x[z.raw_line - 2]
            rows.append(
                dict(
                    ms=int(z.utc_ms - ix.iloc[0].utc_ms),
                    signals={
                        key: float(a) for key, a in zip(keys, v) if np.isfinite(a) and a != 100
                    },
                )
            )
        out[name] = dict(id=name, angle=int(m.angle[i]), truth=d["y"][i].tolist(), frames=rows)
    return out


def payload(example, n=4, delta=0.0, drop=None, k=5):
    sub = []
    for frame in example["frames"][:n]:
        sub.append(
            dict(
                ms=frame["ms"],
                signals={
                    q: max(-127.0, min(-1.0, v + delta))
                    for q, v in frame["signals"].items()
                    if q != drop
                },
            )
        )
    return dict(frames=sub, k=k)


class Engine:
    def __init__(self):
        self.models = members("HPS", "RealAE")
        self.names = {k: i for i, k in enumerate(self.models[0].keys)}
        self.rule = load(LOG / "policies.json")["HPS"]
        self.training, _ = getsite("HPS", "train")

    def process(self, body):
        if not isinstance(body, dict) or set(body) - {"frames", "k"}:
            raise Problem("FIELDS")
        k = body.get("k", 5)
        if type(k) is not int or not 1 <= k <= 20:
            raise Problem("K")
        f = body.get("frames")
        if not isinstance(f, list) or not 1 <= len(f) <= 4:
            raise Problem("SIZE")
        x = np.full((len(f), len(self.names)), np.nan, dtype="float64")
        times = []
        for j, b in enumerate(f):
            if not isinstance(b, dict) or set(b) != {"ms", "signals"}:
                raise Problem("FRAME")
            t = b["ms"]
            if type(t) is not int or t < 0 or t > 10**16 or (times and times[-1] >= t):
                raise Problem("TIME")
            times.append(t)
            if not isinstance(b["signals"], dict) or not b["signals"]:
                raise Problem("EMPTY")
            for key, v in b["signals"].items():
                if type(v) not in (float, int) or not -127 <= v < 0:
                    raise Problem("RSSI")
                if key in self.names:
                    x[j, self.names[key]] = v
            if not np.isfinite(x[j]).any():
                raise Problem("NO_OVERLAP")
        count = np.cumsum(np.isfinite(x), axis=0)
        s = np.nancumsum(x, axis=0)
        q = np.divide(s, count, out=np.full_like(s, np.nan), where=count > 0).astype("float32")
        p = forward(self.models, q).mean(0)
        nearest = wknn(self.training["x"][:, 4], self.training["y"], q, k)
        tracks = []
        first = guard = None
        haschange = False
        for i, a in enumerate(q):
            if i:
                diff = ~((x[0] == x[i]) | (np.isnan(x[0]) & np.isnan(x[i])))
                haschange = haschange or bool(diff.any())
                delta = float(np.linalg.norm(p[i] - p[i - 1]))
                new = int(((count[i] > 0) & (count[i - 1] == 0)).sum())
                ratio = new / max((count[i] > 0).sum(), 1)
                stable = delta <= self.rule["d"] and ratio <= self.rule["q"]
            else:
                delta = None
                new = None
                ratio = None
                stable = False
            if (stable or i == 3) and first is None:
                first = i + 1
            # The stabilisation trigger is latched, but a stop is withheld until a distinct observation.
            if first and (haschange or i == 3) and guard is None:
                guard = i + 1
            tracks.append(
                dict(
                    t=i + 1,
                    ms=times[i] - times[0],
                    visible=int(np.isfinite(x[i]).sum()),
                    known=int((count[i] > 0).sum()),
                    xy=p[i].tolist(),
                    knn=nearest[i].tolist(),
                    distance=delta,
                    new=new,
                    novel=ratio,
                    changed=haschange,
                )
            )
        return dict(
            policy="RealAE",
            k=k,
            stop=first,
            guard=guard,
            tracks=tracks,
            thresholds=[self.rule["q"], self.rule["d"]],
        )


def make_http(port=0):
    engine = Engine()
    demo = examples()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_data(self, obj, status=200, fmt="application/json; charset=utf-8"):
            data = (
                obj
                if isinstance(obj, bytes)
                else json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
            )
            self.send_response(status)
            self.send_header("Content-Type", fmt)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            t = urlsplit(self.path)
            if t.path == "/":
                return self.send_data(
                    (CODE / "index.html").read_bytes(), fmt="text/html; charset=utf-8"
                )
            if t.path == "/floor.png":
                return self.send_data(
                    (RAW / "OpenHPS/misc/floorplan_medium.png").read_bytes(), fmt="image/png"
                )
            if t.path == "/sample":
                sid = parse_qs(t.query).get("id", [""])[0]
                if sid in demo:
                    return self.send_data(demo[sid])
            return self.send_data({"error": "NOT_FOUND"}, 404)

        def do_POST(self):
            if self.path != "/predict":
                return self.send_data({"error": "NOT_FOUND"}, 404)
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 96000:
                    raise Problem("BODY")
                self.send_data(engine.process(json.loads(self.rfile.read(size))))
            except Problem as e:
                self.send_data({"error": str(e)}, 422)
            except (ValueError, UnicodeError):
                self.send_data({"error": "JSON"}, 400)

    return HTTPServer(("127.0.0.1", port), Handler)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--serve", action="store_true")
    pa.add_argument("--port", type=int, default=8799)
    pa.add_argument("--id", default="HPS-TE00102")
    pa.add_argument("--n", type=int, choices=range(1, 5), default=4)
    pa.add_argument("--k", type=int, default=5)
    pa.add_argument("--drop")
    pa.add_argument("--bias", type=float, default=0.0)
    arg = pa.parse_args()
    if arg.serve:
        with make_http(arg.port) as s:
            print("http://127.0.0.1:" + str(s.server_port), flush=True)
            try:
                s.serve_forever()
            except KeyboardInterrupt:
                pass
    else:
        data = examples()[arg.id]
        req = payload(data, arg.n, arg.bias, arg.drop, arg.k)
        out = Engine().process(req)
        print("ID", arg.id, "Truth (m)", data["truth"])
        for item in out["tracks"]:
            item.update(error_m=float(np.linalg.norm(np.asarray(item["xy"]) - data["truth"])))
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
