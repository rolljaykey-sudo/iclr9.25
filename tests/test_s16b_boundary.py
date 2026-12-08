"""Stage 1.6B protocol boundaries and end-to-end routing -> evaluation -> summary integration."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from comor_v2.runtime import fingerprint, write_json
from comor_v2.stage16_io import source_protocol as s16a_protocol
from comor_v2.stage16b import evaluation as ev, io, routing, summary
from test_s16b_evaluation import Small, fixture
from test_s16b_routing import sample


class BoundaryIntegrationTests(unittest.TestCase):
    def test_stage16a_archive_fingerprint_unchanged(self):
        # Inside disposable checkout outputs_stage16 may not exist, so check source_protocol only when archive exists.
        archive_lock = io.PROJECT / "outputs_stage15" / "locks" / "mosi.json"
        if archive_lock.is_file():
            self.assertEqual(fingerprint(s16a_protocol()), io.ARCHIVE)

    def test_fit_routes_evaluate_and_summarize_end_to_end(self):
        io.ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=io.ROOT) as tmp:
            root = Path(tmp) / "proto16b"
            write_json(root / "protocol.json", {"test": 1})
            for ds in io.DATASETS:
                d = sample()
                with patch.object(routing, "LAMBDAS", (0.01, np.inf)):
                    fits = routing.fit_routes(d, ds)
                routes_path = io.checked(root / "fits" / ds / "routes.json")
                write_json(routes_path, {"dataset": ds, "protocol": root.name, "table_sha256": "t", "fits": fits})
                cp = io.choice_path(root, ds)
                write_json(cp, {"aux_vision_weight": 0.0})
                for k in (f"{ds}/preflight/0", f"{ds}/pilot/0"):
                    f = root / "syn" / (k + ".json")
                    write_json(f, {"ok": 1})
                    io.seal(root, k, [f])
                io.seal(root, f"{ds}/lock", [cp])
                for fk in range(5):
                    inf = root / "syn" / f"{ds}_in_{fk}.json"
                    write_json(inf, {"ok": 1})
                    io.seal(root, f"{ds}/inner/{fk}", [inf])
                    rff = root / "syn" / f"{ds}_rf_{fk}.json"
                    write_json(rff, {"ok": 1})
                    io.seal(root, f"{ds}/refit/{fk}", [rff])
                mf = root / "syn" / f"{ds}_merge.json"
                write_json(mf, {"ok": 1})
                io.seal(root, f"{ds}/merge", [mf])
                io.seal(root, f"{ds}/fit", [routes_path])
                for s in (2222, 3333):
                    df = root / "syn" / f"{ds}_dep_{s}.json"
                    write_json(df, {"ok": 1})
                    io.seal(root, f"{ds}/deploy/{s}", [df])
                ctx = fixture()
                ctx.dataset = ds
                ctx.spec.scale = 3.0 if ds == "mosi" else 1.0
                for s in io.SEEDS:
                    paths = ev.evaluate(root, ds, s, "valid", ctx, {}, Small(), fits)
                    io.seal(root, f"{ds}/valid/{s}", paths)
                cost_path = io.checked(root / "costs" / f"{ds}.json")
                write_json(cost_path, {"dataset": ds, "methods": {}})
                io.seal(root, f"{ds}/profile", [cost_path])

            out_paths = summary.summarize(root, "valid")
            io.seal(root, "summary", out_paths)
            rep = io.read(out_paths[0])
            self.assertTrue(rep["complete"])
            self.assertIn("safe_m/C_pred", rep["datasets"]["mosi"]["runs"])
            self.assertIn("safe_tilde/C_pred", rep["datasets"]["mosi"]["runs"])
            self.assertIn("plain/V_corrob", rep["datasets"]["sims"]["runs"])


if __name__ == "__main__":
    unittest.main()
