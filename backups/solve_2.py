"""Services: контекстные признаки multilingual-e5-small поверх первой модели.

Запуск из корня: python -m backups.solve_2
Требуются зависимости solve_1.py, torch и transformers. Веса берутся из локального
кэша Hugging Face, при первом запуске без кэша загружается фиксированная ревизия.
Проверено: Python 3.12.14, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.6.1,
catboost 1.2.10, torch 2.15.0, transformers 5.24.1, huggingface_hub 2.5.0.
"""

import csv
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import try_to_load_from_cache
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize
from transformers import AutoModel, AutoTokenizer

from . import solve_1 as v1

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
# Пороги первой версии для неизменных исходных данных.
V1_THRESHOLDS = {"Goods": 0.35, "Transport": 0.35, "Realty": 0.40, "Services": 0.25}


def read_data():
    train, val, test = map(v1.rows_for, ("train", "val", "test"))
    held = {r["payload"] for r in val}
    by_payload = defaultdict(list)
    for row in train:
        if row["payload"] not in held:
            by_payload[row["payload"]].append(row)
    train = [rr[0] for rr in by_payload.values() if len({r["target"] for r in rr}) == 1]
    return train, val, test


def context_vectors(rows, spans):
    """Два вектора: состояния на месте числа и среднее по реплике покупателя."""
    torch.set_num_threads(5)
    checkpoint = try_to_load_from_cache(MODEL, "model.safetensors", revision=REVISION)
    source = Path(checkpoint).parent if isinstance(checkpoint, str) else MODEL
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    encoder = AutoModel.from_pretrained(source, revision=REVISION).eval()
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id

    @lru_cache(maxsize=16384)
    def tokens(text):
        cleaned = v1.HIDDEN.sub(" ", text)
        return tokenizer.encode(cleaned, add_special_tokens=False)

    marker = tokens("500")
    items = []
    for row, candidates in zip(rows, spans):
        messages = json.loads(row["payload"])
        for c in candidates:
            i = c.message
            msg = messages[i]["text"]

            def neighbour(index, messages=messages):
                if not 0 <= index < len(messages):
                    return []
                turn = messages[index]
                return tokens(
                    ("Продавец: " if turn["side"] else "Покупатель: ") + turn["text"][:150]
                )

            prev = neighbour(i - 1)[:18]
            left = tokens(msg[max(0, c.start - 180) : c.start])[-24:]
            right = tokens(msg[c.end : c.end + 180])[:24]
            first = len(prev) + 2
            start = first + len(left)
            stop = start + len(marker) + len(right)
            seq = [bos, *prev, eos, *left, *marker, *right, eos, *neighbour(i + 1)[:18], eos]
            items.append((seq, first, start, stop))
    # Батчи похожей длины уменьшают затраты на паддинг.
    order = sorted(range(len(items)), key=lambda j: len(items[j][0]))
    dim = encoder.config.hidden_size
    vectors = np.empty((len(items), 2 * dim), np.float32)
    with torch.inference_mode():
        for offset in range(0, len(order), 48):
            idx = order[offset : offset + 48]
            batch = [items[j] for j in idx]
            length = max(len(item[0]) for item in batch)
            ids = torch.full((len(batch), length), tokenizer.pad_token_id)
            active = torch.zeros_like(ids)
            buyer = torch.zeros_like(ids)
            for k, (seq, first, start, stop) in enumerate(batch):
                ids[k, : len(seq)] = torch.tensor(seq)
                active[k, : len(seq)] = 1
                buyer[k, first:stop] = 1
            hidden = encoder(input_ids=ids, attention_mask=active).last_hidden_state
            marked = hidden[torch.arange(len(batch)), [item[2] for item in batch]]
            pooled = (hidden * buyer.unsqueeze(-1)).sum(1) / buyer.sum(1, keepdim=True)
            vectors[idx] = torch.cat((marked, pooled), dim=1).numpy()
    return vectors


def linear_scores(vectors, data, rows, train_ids):
    _, nums, labels, groups, _ = data
    fit = np.isin(groups, train_ids)
    services = np.array([r["vertical"] == "Services" for r in rows])[groups]
    # Общие диалоги дают больше примеров торга, а больший вес Services
    # помогает различать сметы исполнителей и бюджет заказчика.
    scaler = StandardScaler().fit(vectors[fit])
    z = normalize(scaler.transform(vectors)) * 6
    numerical = StandardScaler().fit(nums[fit]).transform(nums).clip(-4, 4)
    x = np.column_stack((z, numerical * 0.30))
    model = LogisticRegression(C=0.45, solver="liblinear", max_iter=300, random_state=v1.SEED)
    model.fit(x[fit], labels[fit], sample_weight=np.where(services[fit], 3.0, 1.0))
    return model.decision_function(x)


def neural_scores(vectors, nums, labels, fit, services):
    """Усреднение трёх контрольных точек сглаживает оценки редкого класса."""
    torch.manual_seed(v1.SEED)
    torch.set_num_threads(4)

    def scale(array):
        return StandardScaler().fit(array[fit]).transform(array).clip(-5, 5)

    x = torch.from_numpy(np.column_stack((scale(vectors), scale(nums))))
    y = torch.from_numpy(labels.astype("float32"))
    weights = torch.from_numpy(np.where(services, 3.0, 1.0).astype("float32"))
    model = torch.nn.Sequential(
        torch.nn.Dropout(0.18),
        torch.nn.Linear(x.shape[1], 96),
        torch.nn.LayerNorm(96),
        torch.nn.GELU(),
        torch.nn.Dropout(0.25),
        torch.nn.Linear(96, 1),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.04)
    criterion = torch.nn.BCEWithLogitsLoss(reduction="none")
    train_ix = torch.from_numpy(np.flatnonzero(fit))
    snapshots = []
    for epoch in range(10):
        model.train()
        shuffled = train_ix[torch.randperm(len(train_ix))]
        for ix in shuffled.split(256):
            optimizer.zero_grad()
            loss = criterion(model(x[ix]).flatten(), y[ix])
            (loss * weights[ix]).mean().backward()
            optimizer.step()
        if epoch in (3, 6, 9):
            model.eval()
            with torch.no_grad():
                logits = torch.cat([model(batch).flatten() for batch in x.split(1024)])
                snapshots.append(logits.numpy())
    return np.mean(snapshots, axis=0)


def semantic_scores(vectors, data, rows, train_ids):
    _, nums, labels, groups, _ = data
    fit = np.isin(groups, train_ids)
    services = np.array([r["vertical"] == "Services" for r in rows])[groups]
    return 0.35 * linear_scores(vectors, data, rows, train_ids) + 0.65 * neural_scores(
        vectors, nums, labels, fit, services
    )


def subset_data(data, ids):
    words, nums, labels, groups, spans = data
    # Сохраняем порядок диалогов в переданном списке.
    boundaries = np.r_[0, np.cumsum([len(cs) for cs in spans])]
    ix = np.concatenate([np.arange(boundaries[i], boundaries[i + 1]) for i in ids])
    return ([words[j] for j in ix], nums[ix], labels[ix], groups[ix], [spans[i] for i in ids]), ix


BUDGET_LEFT = re.compile(
    r"(?:бюджет(?:\s+(?:на услугу|на работу|всего|заказчика))?(?:\s+(?:до|от))?|"
    r"рассчитыва[а-я]*\s+на|располага[а-я]*|(?:хотел[аи]?|хотелось)\s+бы\s+(?:за|до)|"
    r"(?:могу|готов[аы]?)\s+отдать\s+за|договорились\s+(?:на|за))"
    r"[\s:—-]*(?:(?:до|около|примерно)\s+)?$",
    re.IGNORECASE,
)
BUDGET_RIGHT = re.compile(
    r"^\s*(?:(?:мой\s+)?бюджет|(?:бы\s+)?уложиться|(?:мы\s+)?договоримся|потолок)\b", re.IGNORECASE
)
PREFIX = re.compile(r"(?<!\w)(?:тысяч|тыщ)(?:\s+за)?\s+$", re.IGNORECASE)


def service_answers(rows, data, base, semantic, weight, threshold):
    blended = expit((1 - weight) * logit(np.clip(base, 1e-6, 1 - 1e-6)) + weight * semantic)
    result = []
    offset = 0
    for row, cs in zip(rows, data[-1]):
        p = blended[offset : offset + len(cs)]
        offset += len(cs)
        messages = json.loads(row["payload"])
        for j, c in enumerate(cs):
            msg = messages[c.message]["text"]
            if (
                BUDGET_LEFT.search(msg[: c.start]) or BUDGET_RIGHT.search(msg[c.end :])
            ) and not v1.NONPRICE.match(msg[c.end :].lower()):
                p[j] = max(p[j], 0.95)
        # Сначала исключаем числа со слабой связью с намерением купить.
        cutoff = max(threshold, 0.55 * max(p, default=0))
        answer = v1.select(cs, p, cutoff)
        for c in cs:
            if c.text == answer and answer[:1].isdigit():
                msg = messages[c.message]["text"]
                prefix = PREFIX.search(msg[: c.start])
                if prefix:
                    answer = msg[prefix.start() : c.end]
                    break
        result.append(answer)
    return result


def main():
    train, val, test = read_data()
    rows = train + val + test
    ids = np.arange(len(train))
    data = v1.prepare(rows)
    print("Извлекаю контекстные признаки", flush=True)
    vectors = context_vectors(rows, data[-1])
    categories = [r["vertical"] + str(r["target"] != v1.NONE) for r in train]
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=v1.SEED)
    calibration = []
    for core, cal in folds.split(ids, categories):
        service_cal = [i for i in cal if rows[i]["vertical"] == "Services"]
        cal_rows = [rows[i] for i in service_cal]
        cal_data, ci = subset_data(data, service_cal)
        core_data, _ = subset_data(data, core)
        (base_cal,) = v1.train_and_score(core_data, [cal_data])
        sem_cal = semantic_scores(vectors, data, rows, core)[ci]
        calibration.append((cal_rows, cal_data, base_cal, sem_cal))
    cal_rows = [row for fold in calibration for row in fold[0]]
    base_cal_answers = [
        a for rr, dd, bb, _ in calibration for a in v1.predict(rr, dd, bb, V1_THRESHOLDS)
    ]
    print(
        "Services v1 на отложенных фолдах train:",
        round(v1.metrics(cal_rows, base_cal_answers)["Services"][-1], 4),
    )
    options = []
    for w in (0.45, 0.65, 0.85):
        for t in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
            pred = [a for fold in calibration for a in service_answers(*fold, w, t)]
            options.append((v1.metrics(cal_rows, pred)["Services"][-1], w, t))
    score, weight, threshold = max(options)
    print(f"Services на калибровке train: F1={score:.4f}, вес={weight}, порог={threshold}")
    full_data, _ = subset_data(data, ids)
    eval_ids = np.arange(len(train), len(rows))
    eval_rows = val + test
    eval_data, ix = subset_data(data, eval_ids)
    (base,) = v1.train_and_score(full_data, [eval_data])
    sem = semantic_scores(vectors, data, rows, ids)[ix]
    baseline = v1.predict(eval_rows, eval_data, base, V1_THRESHOLDS)
    specialist = service_answers(eval_rows, eval_data, base, sem, weight, threshold)
    answers = [
        s if r["vertical"] == "Services" else b for r, b, s in zip(eval_rows, baseline, specialist)
    ]
    old = v1.metrics(val, baseline[: len(val)])
    new = v1.metrics(val, answers[: len(val)])
    for k in v1.VERTICALS:
        p, t, c, f1 = new[k]
        print(f"{k:10} {old[k][-1]:.5f} -> {f1:.5f}  P={p} T={t} C={c}")
    print(f"macro-F1 {np.mean([m[-1] for m in new.values()]):.5f}")
    records = [(r["chat_id"], a) for r, a in zip(test, answers[len(val) :])]
    assert len(records) == len({r["chat_id"] for r in test}) == len(test)
    for r, (_, a) in zip(test, records):
        assert a == v1.NONE or (
            a and any(a in m["text"] for m in json.loads(r["payload"]) if not m["side"])
        )
    reference = v1.ROOT / "answer.csv"
    if reference.is_file():
        with reference.open(encoding="utf-8", newline="") as stream:
            previous = {r["chat_id"]: r["target_price"] for r in csv.DictReader(stream)}
        unchanged = [
            key
            for r, (key, a) in zip(test, records)
            if r["vertical"] != "Services" and previous.get(key) == a
        ]
        assert len(unchanged) == sum(r["vertical"] != "Services" for r in test)
        print(f"Совпали с answer.csv вне Services: {len(unchanged)}")
    output = v1.ROOT / "answer_2.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(records)


if __name__ == "__main__":
    main()
