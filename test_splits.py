"""Synthetic split checks. No downloads or model fitting."""
import numpy as np
import pandas as pd
from splits import freeze, kssl

def check(parts, ids):
    assert len(parts) == 5
    assert sorted(x for p in parts for x in p['test']) == sorted(ids)
    for p in parts:
        assert all(p[r] for r in ('fit', 'val', 'test'))
        assert sorted(p['fit'] + p['val'] + p['test']) == sorted(ids)

if __name__ == '__main__':
    i = np.arange(500)
    d = pd.DataFrame(dict(POINT_ID=i, OC_gkg=i / 10, country=i % 10,
                          x_laea=i % 20, y_laea=i // 20, region=i % 15))
    d['id.layer_uuid_txt'] = 'synthetic-' + d.POINT_ID.astype(str)
    for mode in ('country', 'random', 'spatial'):
        check(freeze('example', d, mode), d.POINT_ID)
    for mode in ('state', 'random'):
        check(kssl(d, mode), d['id.layer_uuid_txt'])
    print('All five split schemes passed.')
