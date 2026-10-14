from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import pytest
import tarfile

from test_transfer import config, catalogue, local_downloader, FakeHF
from anyhand_toolkit import write_shard
from anyhand_toolkit.test_transfer import TestRunner as SplitRunner, make_test_readme, MANIFEST, SUMMARY
from anyhand_toolkit.transfer_layout import shard_remote_path, LayoutCollisionError
from anyhand_toolkit.transfer_worker import index_bundle, extract_and_validate


class InventoryHF(FakeHF):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.token = None
        self.committed_paths = []

    def create_commit(self, **kwargs):
        from huggingface_hub import CommitOperationAdd
        for operation in kwargs['operations']:
            self.committed_paths.append(operation.path_in_repo)
            if isinstance(operation, CommitOperationAdd):
                with operation.as_file() as stream:
                    self.files[operation.path_in_repo] = stream.read()
        self.sha += '-metadata'
        return SimpleNamespace(oid=self.sha)


def split_config(root):
    return {**config(root, pool=1), 'target_split': 'test', 'network_retries': 1}


def bundle_fixture(tmp_path, sample, *, count=3, bad=False):
    standard = tmp_path/'standard.tar'
    write_shard(standard, [sample, replace(sample, key='00000001')])
    bundle = tmp_path/'bundle.tar'
    with tarfile.open(bundle, 'w') as archive:
        for number in range(count):
            archive.add(standard, arcname=f'{number:06d}.tar')
        if bad:
            broken = tmp_path/'bad.tar'
            broken.write_bytes(b'bad archive')
            archive.add(broken, arcname='bad.tar')
    return standard, bundle


def split_catalogue(path, folder='test/dpx_envmap'):
    cat = catalogue(path)
    cat['bundles'][0]['directory'] = folder
    return cat


def inline_worker(request, scratch, **kwargs):
    if request['action'] == 'health':
        return {}
    if request['action'] == 'index':
        return index_bundle(request)
    if request['action'] == 'extract':
        return extract_and_validate(request)
    raise AssertionError(request['action'])


@pytest.mark.parametrize('directory,category', [
    ('test/dpx_envmap', 'single-env'), ('test/dpx_indoor', 'single-indoor'),
    ('test/graspxl_envmap', 'interact-env'), ('test/graspxl_indoor', 'interact-indoor'),
    ('dpx_envmap', 'single-env'), ('eval/eval_benchmark/dpx_envmap', 'single-env'),
])
def test_test_folder_mapping_and_root_split(directory, category):
    assert shard_remote_path(dict(directory=directory, filename='bundle.tar'), 'prefix/000000.tar', 'test') == f'data/test/{category}/000000.tar'


def test_member_folder_fallback_and_indoor_filename_prefix_preserved():
    assert shard_remote_path(dict(directory='test', filename='bundle.tar'),
                             'graspxl_indoor/indoor_001090.tar', 'test') == 'data/test/interact-indoor/indoor_001090.tar'
    with pytest.raises(LayoutCollisionError, match='training source'):
        shard_remote_path(dict(directory='train/dpx_envmap', filename='bundle.tar'), '000000.tar', 'test')
    with pytest.raises(LayoutCollisionError, match='one test category'):
        shard_remote_path(dict(directory='test', filename='bundle.tar'), '000000.tar', 'test')


def test_immediate_upload_and_metadata_preserve_training_inventory(tmp_path, sample):
    standard, bundle = bundle_fixture(tmp_path, sample, count=3)
    hf = InventoryHF()
    protected = {'README.md': b'curated card', 'manifests/shards.jsonl': b'train manifest',
                 'transfer_summary.json': b'train complete', 'data/train/single/000000.tar': b'train shard'}
    hf.files.update(protected)
    root = tmp_path/'work'
    extracts = []
    def worker(request, scratch, **kwargs):
        if request['action'] == 'extract':
            # Every preceding extraction was uploaded and removed before this one.
            assert len(hf.uploads) == len(extracts)
            assert not list((root/'pool').glob('ready-*.tar'))
            assert len(list((root/'downloads').glob('*.tar'))) <= 1
            extracts.append(request['offset'])
        return inline_worker(request, scratch, **kwargs)
    runner = SplitRunner(split_config(root), split_catalogue(bundle), api=hf, worker=worker,
                         downloader=local_downloader(bundle), progress=False)
    try:
        assert runner.execute() == 0
        assert runner.state.summary()['complete']
        assert len(hf.uploads) == 3
        assert all(path.startswith('data/test/single-env/') for path in hf.uploads)
        assert {path: hf.files[path] for path in protected} == protected
        assert set(hf.committed_paths) == {MANIFEST, SUMMARY}
        assert len(hf.files[MANIFEST].splitlines()) == 3
        assert json.loads(hf.files[SUMMARY])['split'] == 'test'
        assert not (root/'hf_docs/README.md').exists()
        for name in ('downloads', 'pool', 'quarantine'):
            assert not list((root/name).iterdir())
    finally:
        runner.close()


def test_direct_standard_tar_is_checked_in_isolated_worker(tmp_path, sample):
    standard = tmp_path/'000000.tar'
    write_shard(standard, [sample, replace(sample, key='00000001')])
    root = tmp_path/'work'
    runner = SplitRunner(split_config(root), split_catalogue(standard, 'test/graspxl_indoor'),
                         api=InventoryHF(), downloader=local_downloader(standard), progress=False)
    try:
        assert runner.execute() == 0
        row = runner.state.rows('uploaded')[0]
        assert row['offset'] == 0
        assert row['remote_path'] == 'data/test/interact-indoor/000000.tar'
        assert row['sha256'] == hashlib.sha256(standard.read_bytes()).hexdigest()
        assert not list((root/'downloads').iterdir())
        assert not list((root/'pool').iterdir())
    finally:
        runner.close()


@pytest.mark.parametrize('bad_sha', [False, True])
def test_failed_upload_discards_bytes_and_resumes_without_duplicate_commit(tmp_path, sample, bad_sha):
    standard, bundle = bundle_fixture(tmp_path, sample, count=1)
    root = tmp_path/'work'
    hf = InventoryHF(fail=not bad_sha, bad_sha=bad_sha)
    cfg, cat = split_config(root), split_catalogue(bundle)
    runner = SplitRunner(cfg, cat, api=hf, worker=inline_worker, downloader=local_downloader(bundle), progress=False)
    try:
        with pytest.raises(RuntimeError):
            runner.execute()
        assert runner.state.pool()[0] == 0
        assert runner.state.next_shard()['status'] == 'pending'
        assert not runner.state.rows('uploaded')
        assert not list((root/'downloads').iterdir())
        assert not list((root/'pool').iterdir())
    finally:
        runner.close()
    hf.fail = hf.bad_sha = False
    resumed = SplitRunner(cfg, cat, api=hf, worker=inline_worker, downloader=local_downloader(bundle), progress=False)
    try:
        assert resumed.execute() == 0
        assert len(hf.uploads) == 1
        assert resumed.state.summary()['complete']
    finally:
        resumed.close()


def test_bad_inner_bytes_discarded_but_failure_report_retained(tmp_path, sample):
    _, bundle = bundle_fixture(tmp_path, sample, count=1, bad=True)
    root = tmp_path/'work'
    runner = SplitRunner(split_config(root), split_catalogue(bundle), api=InventoryHF(), worker=inline_worker,
                         downloader=local_downloader(bundle), progress=False)
    try:
        assert runner.execute() == 2
        assert runner.state.summary()['shards'] == {'uploaded': 1, 'quarantined': 1}
        assert not list((root/'quarantine').iterdir())
        assert not list((root/'downloads').iterdir())
        reports = list((root/'reports').glob('failure-*.json'))
        assert len(reports) == 1
        assert not json.loads(reports[0].read_text())['retained_bytes']
    finally:
        runner.close()


def test_keyboard_interrupt_and_stale_sdk_payloads_are_cleaned(tmp_path, sample):
    _, bundle = bundle_fixture(tmp_path, sample, count=1)
    root = tmp_path/'work'
    def interrupted(request, scratch, **kwargs):
        if request['action'] == 'extract':
            Path(request['output']).write_bytes(b'partial')
            raise KeyboardInterrupt
        return inline_worker(request, scratch, **kwargs)
    runner = SplitRunner(split_config(root), split_catalogue(bundle), api=InventoryHF(), worker=interrupted,
                         downloader=local_downloader(bundle), progress=False)
    (root/'hf-xet-cache').mkdir()
    (root/'hf-xet-cache/stale.bin').write_bytes(b'stale')
    try:
        with pytest.raises(KeyboardInterrupt):
            runner.execute()
        for name in ('downloads', 'pool', 'quarantine', 'hf-xet-cache'):
            assert not list((root/name).iterdir())
        assert runner.state.next_shard()['status'] == 'pending'
    finally:
        runner.close()


def test_readme_section_is_separate_and_preserves_existing_content(tmp_path):
    cfg = split_config(tmp_path)
    original = '---\nlicense: cc0-1.0\n---\n\n# Curated card\n\n6,304,768 released RGB-D samples\n\n## Published inventory\n\nTRAIN_DETAILS\n\n## Overview\n\nPAPER_AND_CITATION\n'
    cat = dict(persistent_id='doi:test', version=':draft', base_url='https://dataverse.harvard.edu',
               source_license={'uri':'https://creativecommons.org/publicdomain/zero/1.0/'})
    rows = [dict(path='data/test/single-env/000000.tar', samples=2)]
    updated = make_test_readme(original, rows, {'complete':False}, cat, cfg)
    assert 'TRAIN_DETAILS' in updated and 'PAPER_AND_CITATION' in updated
    assert '## Training inventory' in updated
    assert '6,304,768 training RGB-D samples' in updated
    assert '| `data/test/single-env` | 1 | 2 |' in updated
    assert 'Partial test transfer' in updated
    updated = make_test_readme(updated, rows, {'complete':True}, cat, cfg)
    assert updated.count('## Test set') == 1
    assert 'Complete transfer of the pinned test source' in updated


def test_readme_publication_requires_prepared_plan_and_unchanged_revision(tmp_path, sample, monkeypatch):
    import anyhand_toolkit.test_transfer as module
    from huggingface_hub import DatasetCard
    _, bundle = bundle_fixture(tmp_path, sample, count=1)
    hf = InventoryHF()
    hf.files['README.md'] = b'---\nlicense: cc0-1.0\n---\n\n# Existing card\n'
    monkeypatch.setattr(module, 'read_remote_readme', lambda api, repo, revision: api.files['README.md'].decode())
    monkeypatch.setattr(DatasetCard, 'validate', lambda self: None)
    runner = SplitRunner(split_config(tmp_path/'work'), split_catalogue(bundle), api=hf, worker=inline_worker,
                         downloader=local_downloader(bundle), progress=False)
    try:
        assert runner.execute() == 0
        with pytest.raises(ValueError, match='prepare-readme'):
            runner.publish_readme()
        before = hf.files['README.md']
        runner.prepare_readme()
        assert hf.files['README.md'] == before
        hf.sha += '-external-edit'
        with pytest.raises(ValueError, match='repository changed'):
            runner.publish_readme()
        runner.prepare_readme()
        runner.publish_readme()
        assert b'## Test set' in hf.files['README.md']
    finally:
        runner.close()


def test_test_profile_guard(tmp_path, sample):
    _, bundle = bundle_fixture(tmp_path, sample, count=1)
    with pytest.raises(ValueError, match='pool_size=1'):
        SplitRunner({**split_config(tmp_path), 'pool_size':2}, split_catalogue(bundle))


def test_new_work_directory_does_not_delete_preexisting_files(tmp_path, sample):
    _, bundle = bundle_fixture(tmp_path, sample, count=1)
    root = tmp_path/'unrelated'
    (root/'downloads').mkdir(parents=True)
    payload = root/'downloads/unrelated.tar'
    payload.write_bytes(b'keep')
    with pytest.raises(ValueError, match='dedicated empty'):
        SplitRunner(split_config(root), split_catalogue(bundle))
    assert payload.read_bytes() == b'keep'


def test_incomplete_direct_standard_tar_is_not_uploaded(tmp_path, sample):
    source = tmp_path/'000000.tar'
    write_shard(source, [sample])
    root = tmp_path/'work'
    hf = InventoryHF()
    runner = SplitRunner(split_config(root), split_catalogue(source), api=hf, worker=inline_worker,
                         downloader=local_downloader(source), progress=False)
    try:
        assert runner.execute() == 2
        assert not hf.uploads
        assert runner.state.summary()['shards'] == {'quarantined': 1}
        assert not list((root/'downloads').iterdir())
        assert not list((root/'pool').iterdir())
    finally:
        runner.close()


def test_legacy_cli_refuses_test_profile_before_creating_work_state(tmp_path, capsys):
    from anyhand_toolkit.transfer import cli_main
    root = tmp_path/'untouched'
    path = tmp_path/'profile.json'
    path.write_text(json.dumps(split_config(root)))
    assert cli_main(['discover', '--config', str(path)]) == 1
    assert 'migrate-test.ps1' in capsys.readouterr().out
    assert not root.exists()
