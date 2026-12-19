import numpy as np
import pytest

from scripts.prepare_rb_experiment import import_selected, selected_edge_rows, main


def fixture_npz(tmp_path, name, count=8):
    edges = np.zeros((count, 2, 2), dtype=np.int32)
    for i in range(count):
        edges[i, 0] = [i, i + 1]
    graph, label = tmp_path / f'{name}.npz', tmp_path / f'{name}_labels.npz'
    ids = np.arange(count)[::-1]
    labels = np.zeros((count, count + 2), dtype=np.int8)
    for row, identity in enumerate(ids):
        labels[identity, row] = 1
    np.savez_compressed(graph, edges=edges, num_nodes=np.full(count, count + 2), ids=ids)
    np.savez_compressed(label, labels=labels)
    return graph, label, edges


def test_stream_selection_and_original_label_ids(tmp_path):
    graph, label, edges = fixture_npz(tmp_path, 'train')
    selected = dict(selected_edge_rows(graph, [6, 1]))
    assert list(selected) == [1, 6]
    for row in selected:
        np.testing.assert_array_equal(selected[row], edges[row])
    records = import_selected(graph, label, dict(train=3, validation=2), 1234)
    assert len(records) == 5
    for record in records:
        row = record['generator_params']['original_row']
        assert record['reference'][row] == 1
        assert record['generator_params']['original_id'] == 7 - row
    assert records == import_selected(graph, label, dict(train=3, validation=2), 1234)


def test_reject_insufficient_rows(tmp_path):
    graph, label, _ = fixture_npz(tmp_path, 'train')
    with pytest.raises(ValueError, match='available'):
        import_selected(graph, label, dict(train=9), 42)


def test_cli_writes_real_config(tmp_path, monkeypatch):
    import json
    # Different sizes ensure the official train/test fixtures do not duplicate content.
    fixture_npz(tmp_path, 'rb_200_300_train', count=8)
    fixture_npz(tmp_path, 'rb_200_300_test', count=9)
    manifest, config = tmp_path / 'manifest.json', tmp_path / 'config.json'
    monkeypatch.setattr('sys.argv', ['prepare', '--data-dir', str(tmp_path), '--output', str(manifest),
                                   '--config-output', str(config), '--train-graphs', '3',
                                   '--validation-graphs', '2', '--test-graphs', '2', '--confirmation-graphs', '2'])
    main()
    cfg = json.loads(config.read_text())
    assert cfg['profile'] == 'screening' and cfg['source_family'] == 'rb'
    assert len(cfg['strategies']) == 10 and len(cfg['experiments']) == 11
    assert cfg['checkpoint_retention'] == 'latest'
    assert cfg['reference_solver']['backend'] == 'scipy_highs'
    assert len(json.loads(manifest.read_text())['graphs']) == 9
