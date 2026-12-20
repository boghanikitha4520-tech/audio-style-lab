"""Audio Style Lab. Original synthetic clips, not commercial music genres."""
import argparse
import array
import csv
import html
import math
from pathlib import Path
import random
import statistics as stats
import sys
import wave

RATE = 8000
SECONDS = 2
GROUPS = 9
VARIANTS = 3
TEST_GROUPS = 3
SEED = 140
STYLES = ("ambient", "percussion", "plucked")
FEATURES = ("quiet_fraction", "rms_variation", "zero_crossing", "peak_to_rms", "energy_change")


def synthesize(style, group, variant):
    """Group = one source template. Variants share its pitch and tempo."""
    s = STYLES.index(style)
    template = random.Random(SEED + 1000 * s + group)
    hz = template.uniform(105, 270)
    spacing = template.uniform(0.21, 0.45)
    decay = template.uniform(7, 19)
    rng = random.Random(SEED + 10000 * s + 10 * group + variant)
    gain = rng.uniform(0.35, 0.81)
    phase = rng.uniform(0, math.tau)
    speed = rng.uniform(0.94, 1.06)
    samples = array.array("h")
    for i in range(RATE * SECONDS):
        t = i / RATE
        beat = (t * speed) % spacing
        if style == "ambient":
            tone = math.sin(math.tau * hz * t + phase)
            chord = 0.46 * math.sin(math.tau * 1.498 * hz * t)
            value = (0.58 + 0.2 * math.sin(math.tau * t)) * (tone + chord) / 1.46
        elif style == "percussion":
            value = (0.76 * rng.uniform(-1, 1) + 0.24 * math.sin(math.tau * hz * beat)) * math.exp(-3 * decay * beat)
        else:
            value = (math.sin(math.tau * hz * beat) + 0.28 * math.sin(math.tau * 2 * hz * beat)) * math.exp(-decay * beat) / 1.28
        value = gain * (value + rng.uniform(-0.013, 0.013))
        samples.append(round(max(-1, min(1, value)) * 32767))
    return samples


def write_wav(path, samples):
    payload = array.array("h", samples)
    if sys.byteorder != "little":
        payload.byteswap()
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(payload.tobytes())


def read_wav(path):
    with wave.open(str(path), "rb") as inp:
        if (inp.getnchannels(), inp.getsampwidth(), inp.getframerate()) != (1, 2, RATE):
            raise ValueError("Use a generated mono 8 kHz, 16-bit PCM WAV.")
        if not RATE // 5 <= inp.getnframes() <= RATE * 30:
            raise ValueError("Clip must be between 0.2 and 30 seconds.")
        signed = array.array("h")
        payload = inp.readframes(inp.getnframes())
        if len(payload) != inp.getnframes() * 2:
            raise ValueError("WAV data is truncated.")
        signed.frombytes(payload)
        if sys.byteorder != "little":
            signed.byteswap()
        return [v / 32768 for v in signed]


def extract(samples):
    """Measure shape and rhythm without needing to know the label or generator."""
    rms = math.sqrt(sum(v * v for v in samples) / len(samples))
    if rms < 0.0005:
        raise ValueError("Clip is silent or almost silent.")
    step = RATE // 40
    windows = [samples[i:i + step] for i in range(0, len(samples) - step + 1, step)]
    energies = [math.sqrt(sum(v * v for v in w) / step) for w in windows]
    crossings = sum((a >= 0) != (b >= 0) for a, b in zip(samples, samples[1:]))
    changes = [abs(a - b) for a, b in zip(energies, energies[1:])]
    return (
        sum(e < 0.2 * rms for e in energies) / len(energies),
        stats.pstdev(energies) / rms,
        crossings / (len(samples) - 1),
        max(map(abs, samples)) / rms,
        stats.mean(changes) / rms,
    )


def make_dataset(root):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx, label in enumerate(STYLES):
        ids = list(range(GROUPS))
        random.Random(SEED + idx).shuffle(ids)
        test = set(ids[:TEST_GROUPS])
        for group in range(GROUPS):
            for variant in range(VARIANTS):
                group_id = f"{label}-{group}"
                path = root / f"{group_id}-{variant}.wav"
                write_wav(path, synthesize(label, group, variant))
                rows.append(dict(label=label, group=group_id,
                                 split="test" if group in test else "train",
                                 file=path.name, features=extract(read_wav(path))))
    return rows


def fit(rows):
    """Standardize using training rows only and keep them for nearest neighbors."""
    columns = list(zip(*(r["features"] for r in rows)))
    center = [stats.mean(c) for c in columns]
    scale = [stats.pstdev(c) or 1.0 for c in columns]
    def transform(features):
        return tuple((v - mean) / sd for v, mean, sd in zip(features, center, scale))
    points = [(r["label"], transform(r["features"])) for r in rows]
    return center, scale, points


def predict(model, features, k=5):
    center, scale, points = model
    query = tuple((v - mean) / sd for v, mean, sd in zip(features, center, scale))
    distances = sorted((sum((a - b) ** 2 for a, b in zip(query, x)), label)
                       for label, x in points)[:k]
    return min(STYLES, key=lambda label: (-sum(l == label for _, l in distances),
                                          sum(d for d, l in distances if l == label), label))


def evaluate(train, test, model):
    if {r["group"] for r in train} & {r["group"] for r in test}:
        raise ValueError("A source group appeared in both splits.")
    baseline = min(STYLES, key=lambda label: (-sum(r["label"] == label for r in train), label))
    cm = {a: dict.fromkeys(STYLES, 0) for a in STYLES}
    predictions = []
    for row in test:
        guess = predict(model, row["features"])
        cm[row["label"]][guess] += 1
        predictions.append({**row, "prediction": guess})
    return (cm, sum(cm[s][s] for s in STYLES) / len(test),
            sum(r["label"] == baseline for r in test) / len(test), baseline, predictions)


def write_report(root, train, test, result):
    cm, acc, base, base_label, predictions = result
    root.mkdir(parents=True, exist_ok=True)
    with (root / "features.csv").open("w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(["file", "source_group", "label", "split", *FEATURES])
        w.writerows([r["file"], r["group"], r["label"], r["split"], *r["features"]] for r in train + test)
    with (root / "test_predictions.csv").open("w", newline="", encoding="utf-8") as out:
        w = csv.writer(out)
        w.writerow(["file", "source_group", "actual", "predicted"])
        w.writerows([r["file"], r["group"], r["label"], r["prediction"]] for r in predictions)
    headers = "".join(f"<th scope='col'>{s}</th>" for s in STYLES)
    cells = "".join(
        f"<tr><th scope='row'>{a}</th>" + "".join(
            f"<td style='background:hsl(167 43% {94 - 42 * cm[a][b] / max(sum(cm[a].values()), 1):.1f}%)'>{cm[a][b]}</td>"
            for b in STYLES) + "</tr>" for a in STYLES)
    bars = "".join(f"<p><b>{html.escape(label)}:</b> {score:.1%}<br><meter min='0' max='1' value='{score:.5f}'>{score:.1%}</meter></p>"
                   for label, score in (("5-nearest neighbors", acc), ("Always predict " + base_label, base)))
    examples = "".join(f"<section><b>{s}</b><br><audio controls preload='none' src='../clips/{next(r['file'] for r in test if r['label'] == s)}'></audio></section>"
                       for s in STYLES)
    report = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Audio Style Lab | Evaluation</title><style>
*{{box-sizing:border-box}}body{{margin:0;background:#f3f7f7;color:#172a36;font:17px/1.55 system-ui}}main{{max-width:850px;margin:auto;padding:28px 20px 65px}}header{{border-top:6px solid #147d72;padding:14px 0}}h1{{font-size:clamp(2rem,7vw,3.5rem);margin:0}}h2{{margin:0}}article{{margin:18px 0;background:white;padding:20px;border-radius:12px}}table{{border-collapse:collapse;width:100%;text-align:center}}th,td{{padding:9px;border:1px solid #afc7ca}}meter{{width:min(100%,360px);height:20px}}audio{{max-width:100%}}section{{margin:12px 0}}small{{color:#395a64}}
</style><main><header><small>PORTFOLIO LAB · SIGNAL FEATURES · k-NN</small><h1>Audio Style Lab</h1>
<p>How well do simple audio features separate three original, synthetic sound styles?</p></header>
<article><h2>Held-out test</h2><p>{len(train)} training clips · {len(test)} test clips · {TEST_GROUPS} unseen source groups per style.</p>{bars}
<p><strong>Scope:</strong> These are fabricated, rule-generated styles, not genres validated on real music. Scores describe this experiment only.</p></article>
<article><h2>Confusion matrix</h2><p>Rows are actual styles. Columns are predictions. The diagonal is correct.</p><table><thead><tr><th>Actual / predicted</th>{headers}</tr></thead><tbody>{cells}</tbody></table></article>
<article><h2>Hear held-out examples</h2>{examples}</article>
<article><h2>Inspect the run</h2><p><a href="features.csv">Features and split</a> · <a href="test_predictions.csv">Individual predictions</a></p>
<p>All variants of a source are held together. Feature scaling uses only training data. k is fixed before this test.</p></article>
</main></html>"""
    (root / "report.html").write_text(report, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", type=Path, metavar="WAV", help="optional synthetic 8 kHz mono WAV to classify")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    rows = make_dataset(root / "clips")
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    model = fit(train)
    cm, acc, base, base_label, predictions = result = evaluate(train, test, model)
    write_report(root / "results", train, test, result)
    print(f"Test accuracy: {acc:.1%}; majority baseline ({base_label}): {base:.1%}.")
    print("Scope: original synthetic audio only, not commercial music genres.")
    print(f"Open in Brave or Edge: {root / 'results/report.html'}")
    if args.predict:
        try:
            guess = predict(model, extract(read_wav(args.predict)))
        except (OSError, ValueError, wave.Error, EOFError) as exc:
            parser.exit(2, f"Cannot read prediction clip: {exc}\n")
        print(f"Forced choice among synthetic styles: {guess}. Not a real-song prediction.")
        if args.predict.resolve().parent == (root / "clips").resolve():
            print("Generated clip: check features.csv to see whether it was in training or test.")


if __name__ == "__main__":
    main()

