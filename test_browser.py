"""Compare browser scores and classifications to the fitted Python models."""
import json
import subprocess
import unittest

import numpy as np
import pandas as pd
from engine import MODELS, ROOT, load


class BrowserParity(unittest.TestCase):
    def test_all_models(self):
        x = pd.read_csv(ROOT / "data/X_test.csv").astype(float)
        script = """
        const {probability}=require('./ui/inference.js');
        const params=require('./ui/models-v1.json');
        const {rows,names}=JSON.parse(require('fs').readFileSync(0,'utf8'));
        console.log(JSON.stringify(names.map(n=>rows.map(r=>probability(params,n,r)))));
        """
        values = json.loads(subprocess.check_output(
            ["node", "-e", script], cwd=ROOT, text=True,
            input=json.dumps(dict(rows=x.values.tolist(), names=list(MODELS)))))
        for name, scores in zip(MODELS, values):
            with self.subTest(model=name):
                model = load(MODELS[name])
                np.testing.assert_array_equal(np.array(scores) > .5, model.predict(x))
                np.testing.assert_allclose(scores, model.predict_proba(x)[:, 1], atol=1e-8)


if __name__ == "__main__":
    unittest.main()
