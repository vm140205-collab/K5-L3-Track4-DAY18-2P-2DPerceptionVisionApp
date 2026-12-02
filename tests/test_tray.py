import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def cli(*args):
    return subprocess.check_output(
        [sys.executable, '-m', 'src.tray', *map(str, args)], cwd=ROOT, text=True
    )


class TrayTest(unittest.TestCase):
    def test_dataset_has_disjoint_sessions_and_each_count_in_each_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli('generate', root)
            seen = set()
            for split in ('train', 'val', 'test'):
                with (root / f'{split}.csv').open(newline='') as stream:
                    rows = list(csv.DictReader(stream))
                sessions = {row['session'] for row in rows}
                self.assertFalse(sessions & seen)
                seen.update(sessions)
                self.assertEqual({int(row['count']) for row in rows}, set(range(5)))
                self.assertTrue(all((root / row['image']).is_file() for row in rows))

    def test_saved_model_drives_cli_and_target_changes_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'data'
            model = root / 'model.json'
            cli('generate', data)
            # A training run must not require any test labels or images.
            (data / 'test.csv').unlink()
            cli('train', data, model, root / 'train.csv')
            with (data / 'val.csv').open(newline='') as stream:
                sample = next(row for row in csv.DictReader(stream) if row['count'] == '2')
            image = data / sample['image']
            enough = json.loads(cli('check', model, image, '--target', 2))
            short = json.loads(cli('check', model, image, '--target', 3))
            extra = json.loads(cli('check', model, image, '--target', 1))
            self.assertEqual(enough, {'count': 2, 'target': 2, 'status': 'ok', 'difference': 0})
            self.assertEqual(short, {'count': 2, 'target': 3, 'status': 'short', 'difference': 1})
            self.assertEqual(extra, {'count': 2, 'target': 1, 'status': 'extra', 'difference': 1})
