"""Two case studies plus a reproducible live change, drawn from HPS physical scans."""

import numpy as np
import pandas as pd

from online import Engine, examples, payload
from project import RES, csvout, digest, note


def main():
    note("cases_start", source=digest(__file__))
    db = examples()
    predictor = Engine()
    rec = []
    for n in ("HPS-TE00102", "HPS-TE00050"):
        case = db[n]
        orig = payload(case, 4, 0, None, 5)
        seen = orig["frames"][0]["signals"]
        strongest = max(seen, key=seen.get)
        for tag, drop, bias, k in [
            ("baseline", None, 0, 5),
            ("k1", None, 0, 1),
            ("k9", None, 0, 9),
            ("remove", strongest, 0, 5),
            ("up", None, 6, 5),
            ("down", None, -6, 5),
            ("browser", "WAP_001", 6, 1),
        ]:
            out = predictor.process(payload(case, 4, bias, drop, k))
            for a in out["tracks"]:
                u = case["truth"]
                x = np.asarray(a["xy"])
                y = np.asarray(a["knn"])
                rec.append(
                    [
                        n,
                        tag,
                        k,
                        bias,
                        drop or "-",
                        out["stop"],
                        out["guard"],
                        a["t"],
                        a["ms"],
                        *u,
                        *x,
                        float(np.linalg.norm(u - x)),
                        *y,
                        float(np.linalg.norm(u - y)),
                    ]
                )
    df = pd.DataFrame(
        rec,
        columns="sample mode k bias_dB removed stop guard frame time_ms true_x true_y dae_x dae_y dae_error knn_x knn_y knn_error".split(),
    )
    csvout(df, RES / "live_cases.csv")
    print(
        df[df.frame == 3][["sample", "mode", "k", "bias_dB", "removed", "dae_error", "knn_error"]]
        .round(4)
        .to_string(index=False)
    )
    note("cases_done", outputs=len(df))


if __name__ == "__main__":
    main()
