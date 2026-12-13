import json
import numpy as np
import pytest
from scripts.download_midl import git_blob_sha1, verify, download
from scripts.inspect_midl import inspect, write_report


def test_git_blob():
    assert git_blob_sha1(b'hello\n') == 'ce013625030ba8dba906f756967f9e9ca394464a'
    assert not verify(b'x', {'size': 1, 'git_blob_sha1': 'bad'})


def test_local_acquisition_and_inspection(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    arrays = {'covs.npy': np.array([2,2]), 'loads.npy': np.array([2,2,2]),
              'loads-lb.npy': np.array([0,0,0]), 'scores.npy': np.array([[0.,1.,-1.],[.5,np.nan,1.]])}
    expected = {}
    for name, data in arrays.items():
        path = raw / name
        np.save(path, data)
        blob = path.read_bytes()
        expected[name] = {'size': len(blob), 'git_blob_sha1': git_blob_sha1(blob)}
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'repository':'synthetic-test','commit':'test','directory':'data/midl','files':expected}))
    # No network: existing verified local files are reused.
    provenance = download(raw, manifest)
    assert len(provenance['files']) == 4
    report = inspect(raw, manifest)
    assert report['arrays']['scores.npy']['nan'] == 1
    assert report['arrays']['scores.npy']['negative'] == 1
    assert report['inferred_dimensions']['shape_compatible_orientations'] == ['paper_by_reviewer']
    write_report(report, tmp_path / 'report')
    assert (tmp_path / 'report/midl_inspection.md').exists()
    (raw / 'scores.npy').write_bytes(b'corrupt')
    with pytest.raises(ValueError): download(raw, manifest)
    with pytest.raises(ValueError): inspect(raw, manifest)
