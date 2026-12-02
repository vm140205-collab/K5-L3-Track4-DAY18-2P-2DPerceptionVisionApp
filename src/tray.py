"""Generate grouped tray images, train a counter, and check a kit from a photo."""

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps


SIZE = 128
MAX_COUNT = 4
BENCHMARK_TARGET = 3
GAMMA = 0.1  # Ridge penalty on standardized features (not on the intercept).

# Each source has its own background, lighting gradient, part scale and seed.
# Sources are assigned before making any images; no augmentation is used.
SESSIONS = {
    'train': [(188, 12, 10), (211, -22, 12), (176, 26, 13), (224, 9, 11),
              (200, -13, 14), (218, 16, 13), (192, -26, 11), (207, 23, 12)],
    'val': [(196, 18, 12), (214, -29, 14), (181, -9, 11)],
    'test': [(203, -17, 13), (171, 31, 10), (227, -33, 15)],
}
Y, X = np.mgrid[:SIZE, :SIZE]


def render(count, rng, tone, gradient, part_scale):
    tray = tone + gradient * (X / (SIZE - 1) - 0.5) + rng.normal(0, 3, X.shape)
    for _ in range(6):
        x, y = rng.integers(2, SIZE - 2, 2)
        tray[(X - x) ** 2 + (Y - y) ** 2 <= rng.integers(1, 5)] -= 90
    placed = []
    metal = np.zeros(X.shape, dtype=bool)
    for idx in range(count):
        radius = int(rng.integers(part_scale - 2, part_scale + 3))
        if idx == 1 and rng.random() < 0.25:
            px, py, pr = placed[0]
            x = px + (1 if px < SIZE / 2 else -1) * (pr + radius - 5)
            y = py
        else:
            while True:
                x, y = rng.integers(radius + 2, SIZE - radius - 2, 2)
                if all((x - px) ** 2 + (y - py) ** 2 >= (radius + pr + 2) ** 2
                       for px, py, pr in placed):
                    break
        dist = (X - x) ** 2 + (Y - y) ** 2
        metal |= (dist <= radius**2) & (dist >= (radius * 0.48)**2)
        placed.append((x, y, radius))
    tray[metal] = rng.integers(26, 95) + rng.normal(0, 4, metal.sum())
    return Image.fromarray(tray.clip(0, 255).astype(np.uint8))


def generate(root):
    for split_index, (split, sessions) in enumerate(SESSIONS.items()):
        rows = []
        for index, settings in enumerate(sessions):
            source = f'{split}-{index + 1:02}'
            rng = np.random.default_rng(1800 + 100 * split_index + index)
            (root / source).mkdir(parents=True, exist_ok=True)
            for serial, count in enumerate(rng.permutation(np.tile(np.arange(5), 4))):
                path = f'{source}/{serial + 1:02}.png'
                render(count, rng, *settings).save(root / path)
                rows.append((path, source, count))
        with (root / f'{split}.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(('image', 'session', 'count'))
            writer.writerows(rows)
        print(f'{split}: {len(rows)} images from {len(sessions)} sessions')


def features(path):
    with Image.open(path) as photo:
        photo = ImageOps.exif_transpose(photo).convert('L').resize((SIZE, SIZE))
        gray = np.asarray(photo)
    mask = np.pad(gray < float(np.median(gray)) - 65, 1)
    area = int(mask.sum())
    components = []
    for row, col in np.argwhere(mask):
        if not mask[row, col]:
            continue
        stack = [(row, col)]
        mask[row, col] = False
        size = 0
        while stack:
            r, c = stack.pop()
            size += 1
            for a, b in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if mask[a, b]:
                    mask[a, b] = False
                    stack.append((a, b))
        if size >= 45:
            components.append(size)
    return [area, len(components), max(components, default=0)]


def read_split(root, split):
    with (root / f'{split}.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    x = np.array([features(root / row['image']) for row in rows])
    y = np.array([int(row['count']) for row in rows])
    return rows, x, y


def predict(model, x):
    x = np.asarray(x)[..., :model['columns']]
    z = (x - np.asarray(model['mean'])) / np.asarray(model['scale'])
    return np.rint(z @ model['weights'] + model['intercept']).clip(0, MAX_COUNT).astype(int)


def score(actual, predicted):
    truth = actual < BENCHMARK_TARGET
    alert = predicted < BENCHMARK_TARGET
    tp = int((truth & alert).sum())
    fn = int((truth & ~alert).sum())
    fp = int((~truth & alert).sum())
    return {
        'mae': float(np.abs(actual - predicted).mean()),
        'exact_accuracy': float((actual == predicted).mean()),
        'shortage_recall': tp / (tp + fn),
        'false_alert_rate': fp / int((~truth).sum()),
    }


def train(root, model_path, log_path):
    _, x, y = read_split(root, 'train')
    _, val_x, val_y = read_split(root, 'val')
    trials = []
    for name, columns in [('area', 1), ('area_components', 3)]:
        train_x = x[:, :columns]
        mean = train_x.mean(axis=0)
        scale = train_x.std(axis=0)
        scale[scale == 0] = 1
        z = (train_x - mean) / scale
        weights = np.linalg.solve(z.T @ z + GAMMA * np.eye(columns), z.T @ (y - y.mean()))
        model = dict(name=name, columns=columns, mean=mean.tolist(), scale=scale.tolist(),
                     weights=weights.tolist(), intercept=float(y.mean()))
        metrics = score(val_y, predict(model, val_x))
        trials.append((model, metrics))
    selected, _ = min(trials, key=lambda trial: (
        trial[1]['mae'], -trial[1]['shortage_recall'], trial[1]['false_alert_rate'], trial[0]['columns']
    ))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(selected, indent=2) + '\n', encoding='utf-8')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('candidate', 'train_n', 'val_n', 'val_mae', 'val_exact_accuracy',
                         'val_shortage_recall', 'val_false_alert_rate', 'selected'))
        for model, metrics in trials:
            writer.writerow((model['name'], len(y), len(val_y),
                             *(f'{value:.6f}' for value in metrics.values()), model is selected))
    print(f"Selected on validation: {selected['name']}")


def load_model(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check(model, photo, target):
    found = features(photo)
    if found[1] > MAX_COUNT:
        # The model was only trained on 0-4 parts; its clipped count would hide the surplus.
        return dict(count=None, target=target, status='review', difference=None)
    count = int(predict(model, found))
    status = 'short' if count < target else 'extra' if count > target else 'ok'
    return dict(count=count, target=target, status=status, difference=abs(count - target))


def overflow(root, model_path, log_path):
    """Measure the out-of-range warning on new 5-6 part images and on validation."""
    model = load_model(model_path)
    rng = np.random.default_rng(2500)
    lines = []
    for count in (5, 6):
        flagged = 0
        for index in range(60):
            photo = io.BytesIO()
            render(count, rng, *SESSIONS['val'][index % 3]).save(photo, 'PNG')
            flagged += check(model, photo, MAX_COUNT)['status'] == 'review'
        lines.append(f'true_{count}_review: {flagged}/60')
    rows, x, _ = read_split(root, 'val')
    lines.append(f'val_0_to_4_false_review: {int((x[:, 1] > MAX_COUNT).sum())}/{len(rows)}')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


def sheet(examples, path, title):
    if not examples:
        path.unlink(missing_ok=True)
        return
    columns = min(4, len(examples))
    rows = (len(examples) + columns - 1) // columns
    canvas = Image.new('RGB', (columns * 158 + 12, rows * 180 + 34), '#e9f0ee')
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), title, fill='#173830')
    for index, (path_in, label, result) in enumerate(examples):
        x, y = 12 + index % columns * 158, 34 + index // columns * 180
        with Image.open(path_in) as photo:
            canvas.paste(photo.convert('L').resize((128, 128)), (x, y))
        draw.text((x, y + 130), str(label), fill='#173830')
        draw.text((x, y + 148), str(result), fill='#173830')
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def evaluate(root, model_path, log_path, errors_path, audit_path):
    model = load_model(model_path)
    rows, x, y = read_split(root, 'test')
    predicted = predict(model, x)
    metrics = score(y, predicted)
    examples = [(root / row['image'], row['image'], f'True {actual} | Pred {est}')
                for row, actual, est in zip(rows, y, predicted)]
    errors = [example for example, actual, est in zip(examples, y, predicted) if actual != est]
    lines = [f"model: {model['name']}", f'test_images: {len(y)}',
             f'test_sessions: {len({row["session"] for row in rows})}',
             f'benchmark_target: {BENCHMARK_TARGET}',
             f'true_shortages: {int((y < BENCHMARK_TARGET).sum())}',
             f'true_non_shortages: {int((y >= BENCHMARK_TARGET).sum())}',
             *(f'{key}: {value:.6f}' for key, value in metrics.items()),
             f'count_errors: {len(errors)}',
             *(f'{name}: {result}' for _, name, result in errors)]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    sheet(errors, errors_path, 'All test count errors')
    sheet(examples, audit_path, 'Test label audit: compare True with each input image')
    print('\n'.join(lines))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    generate_cmd = commands.add_parser('generate')
    generate_cmd.add_argument('data', type=Path)
    train_cmd = commands.add_parser('train')
    eval_cmd = commands.add_parser('evaluate')
    over_cmd = commands.add_parser('overflow')
    for cmd in (train_cmd, eval_cmd, over_cmd):
        cmd.add_argument('data', type=Path)
        cmd.add_argument('model', type=Path)
        cmd.add_argument('log', type=Path)
    eval_cmd.add_argument('errors', type=Path)
    eval_cmd.add_argument('audit', type=Path)
    app = commands.add_parser('check')
    app.add_argument('model', type=Path)
    app.add_argument('image', type=Path)
    app.add_argument('--target', type=int, choices=range(1, MAX_COUNT + 1), default=BENCHMARK_TARGET)
    app.add_argument('--demo', type=Path, help='save an image showing this result')
    args = cli.parse_args()
    if args.command == 'generate':
        generate(args.data)
    elif args.command == 'train':
        train(args.data, args.model, args.log)
    elif args.command == 'evaluate':
        evaluate(args.data, args.model, args.log, args.errors, args.audit)
    elif args.command == 'overflow':
        overflow(args.data, args.model, args.log)
    else:
        result = check(load_model(args.model), args.image, args.target)
        if args.demo:
            over = result['status'] == 'review'
            count = f'>{MAX_COUNT}' if over else result['count']
            verdict = 'REVIEW BY HAND' if over else f"{result['status'].upper()}: {result['difference']}"
            sheet([(args.image, f"Count {count} | Target {result['target']}", verdict)],
                  args.demo, 'Tray check')
        print(json.dumps(result))


if __name__ == '__main__':
    main()
