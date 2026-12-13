"""Полный пересчёт оценок из трёх исходных CSV. Запускать отдельно от ноутбука."""

import argparse
import json
from pathlib import Path

import numpy as np

from backups import solve_1 as v1
from backups import solve_2 as v2
from backups import solve_3 as v3
from backups import solve_4 as v4

from .readers import fit_readers
from .review import run_review
from .scores import ordered_rows, partitions, read_data, save_scores


def candidate_probabilities(row, candidates, logits, bounds, joint):
    """Вернуть все вероятности v4, в том числе для альтернатив основной цене."""
    mass = {}
    messages = json.loads(row["payload"])
    for cand, raw in zip(candidates, logits, strict=True):
        if cand.lower or cand.excluded:
            continue
        msg = messages[cand.message]["text"]
        form = bounds.choose(msg, cand)
        explicit = v2.BUDGET_LEFT.search(msg[: cand.start]) or v2.BUDGET_RIGHT.search(
            msg[cand.end :]
        )
        if explicit and not v1.NONPRICE.match(msg[cand.end :].lower()):
            raw = max(raw, 2.0)
        value = np.exp(np.clip(raw, -16, 16))
        mass[form] = mass.get(form, 0) + value if joint else max(mass.get(form, 0), value)
    total = sum(mass.values())
    return {form: round(float(v / (1 + (total if joint else v))), 6) for form, v in mass.items()}


def baseline_block(fold, run, tuned, collective, stacked, reader, bounds, count):
    """Зафиксированные по OOF конфигурации v4 по вертикалям."""
    prior = 0.6 * run[2] + 0.4 * run[3]
    stack = 0.65 * stacked + 0.35 * (0.3 * run[2] + 0.3 * run[3] + 0.4 * tuned)
    checked = 0.55 * reader + 0.45 * prior
    configs = {
        "Goods": (0.4 * collective + 0.6 * checked, False, 0.45),
        "Transport": (0.4 * collective + 0.6 * stack, True, 0.4),
        "Realty": (stack, False, 0.5),
        "Services": (checked, True, 0.3),
    }
    offset = 0
    for row, candidates in zip(run[0][:count], run[1][:count], strict=True):
        scores, joint, threshold = configs[row["vertical"]]
        logits = scores[offset : offset + len(candidates)]
        offset += len(candidates)
        choice, confidence = v4.decisions(([row], [candidates]), logits, bounds, joint)[0]
        probabilities = candidate_probabilities(row, candidates, logits, bounds, joint)
        if choice != v1.NONE:
            probabilities[choice] = round(float(confidence), 6)
        answer = choice if confidence >= threshold else v1.NONE
        yield [row["chat_id"], fold, answer, probabilities]


def fit_baseline(train, val, test):
    rows = train + val + test
    data = v1.prepare(rows)
    small = v2.context_vectors(rows, data[-1])
    large = v3.bargaining_vectors(rows, data[-1])
    parts = v4.segment_vectors(rows, data[-1])
    numerical = np.column_stack((data[1], v3.price_history(rows, data[-1])))
    extended = np.column_stack((large, numerical))
    folds = partitions(train, val, test)
    runs = []
    for k, (fit, hold) in enumerate(folds):
        print(f"Базовый ансамбль, блок {k + 1}/5", flush=True)
        runs.append(
            v4.score_inputs(rows, data, small, extended, large, parts, numerical, fit, hold)
        )
    reader = v4.OfferReader()
    vectors = [reader.encode(run) for run, _, _, _ in runs]
    features = [x for _, _, x, _ in runs]
    labels = [v4.labels_for(run) for run, _, _, _ in runs[:3]]
    # В блоке 3 одновременно закодированы val и test. Метки есть только у val.
    val_spans = runs[3][0][1][: len(val)]
    labels.append(v4.labels_for((val, val_spans)))
    result = []
    for k, (run, tuned, x, collective) in enumerate(runs):
        fit = folds[k][0]
        use = [j for j in range(4 if k == 4 else 3) if j != k]
        train_x = np.concatenate([features[j][: len(labels[j])] for j in use])
        train_vec = np.concatenate([vectors[j][: len(labels[j])] for j in use])
        train_y = np.concatenate([labels[j] for j in use])
        stacked = v4.meta_model(train_x, train_y).predict(x, prediction_type="RawFormulaVal")
        reader_scores = v4.reader_logits(
            train_vec, train_x, train_y, vectors[k], x, 0.6 * run[2] + 0.4 * run[3]
        )
        bounds = v4.PriceBoundaries([rows[j] for j in fit], [data[-1][j] for j in fit])
        count = len(val) if k == 3 else len(run[0])
        result.extend(
            baseline_block(k, run, tuned, collective, stacked, reader_scores, bounds, count)
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--port", type=int, default=11434)
    args = parser.parse_args()
    splits = read_data(args.data)
    rows = ordered_rows(*splits)
    baseline = fit_baseline(*splits)
    scores = fit_readers(rows, baseline)
    print("Семантическая проверка Qwen3 через локальный Ollama", flush=True)
    votes, odds = run_review(rows, baseline, args.port)
    save_scores("scores/retrained.json.gz", rows, baseline, scores, votes, odds)


if __name__ == "__main__":
    main()
