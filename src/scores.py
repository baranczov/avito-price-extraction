"""Связь исходных CSV с числовыми оценками моделей. Тексты остаются на диске пользователя."""

import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold


def read_data(folder):
    """Исключаем повторы и противоречивые метки до разбиения train."""
    splits = []
    for split in ("train", "val", "test"):
        path = Path(folder) / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Поместите исходный файл {path.name} в {folder}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            splits.append(list(csv.DictReader(stream)))
    train, val, test = splits
    held = {r["payload"] for r in val}
    groups = defaultdict(list)
    for row in train:
        if row["payload"] not in held:
            groups[row["payload"]].append(row)
    train = [group[0] for group in groups.values() if len({r["target"] for r in group}) == 1]
    return train, val, test


def partitions(train, val, test):
    """Три стратифицированных разбиения train, затем val и test."""
    ids = np.arange(len(train))
    strata = [r["vertical"] + str(r["target"] != "NONE") for r in train]
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(ids, strata))
    total = sum(map(len, (train, val, test)))
    folds.append((ids, np.arange(len(train), total)))
    folds.append((np.arange(len(train) + len(val)), np.arange(len(train) + len(val), total)))
    return folds


def ordered_rows(train, val, test):
    rows = train + val + test
    folds = partitions(train, val, test)
    return [
        rows[i] for k, (_, hold) in enumerate(folds) for i in (hold[: len(val)] if k == 3 else hold)
    ]


def digest(rows):
    checksum = hashlib.sha256()
    for row in rows:
        fields = [row["chat_id"], row["vertical"], row["payload"], row.get("target")]
        checksum.update(json.dumps(fields, ensure_ascii=False).encode("utf-8"))
    return checksum.hexdigest()


def save_scores(path, rows, baseline, readers, votes, odds):
    """Храним координаты фрагментов, оценки и индексы. 0 обозначает NONE."""
    records = []
    for row, item, (large, small), vote, confidence in zip(
        rows, baseline, readers, votes, odds, strict=True
    ):
        cid, fold, old, prior = item
        if cid != row["chat_id"]:
            raise ValueError("Нарушен порядок диалогов")
        turns = json.loads(row["payload"])
        forms = sorted(set(prior) | set(large) | set(small))
        indices = {s: j for j, s in enumerate(forms, 1)}
        indices["NONE"] = 0
        indices[None] = None
        coords = []
        for form in forms:
            location = next(
                (i, t["text"].index(form), len(form))
                for i, t in enumerate(turns)
                if not t["side"] and form in t["text"]
            )
            coords.append(location)

        def pack(table, indices=indices):
            return [(indices[s], float(p)) for s, p in table.items()]

        records.append(
            [
                fold,
                coords,
                indices[old],
                pack(prior),
                pack(large),
                pack(small),
                indices[vote],
                confidence,
            ]
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump([digest(rows), records], f, separators=(",", ":"), allow_nan=False)
    tmp.replace(path)


def load_scores(path, rows):
    """Все строки сумм восстанавливаем из реплик покупателя в локальных CSV."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        checksum, records = json.load(f)
    if checksum != digest(rows):
        raise ValueError(
            "Проверьте версию и порядок строк в исходных CSV. Нужны три файла из задания."
        )
    baseline, readers, votes, odds = [], [], [], []
    for row, record in zip(rows, records, strict=True):
        fold, coords, old, prior, large, small, vote, confidence = record
        turns = json.loads(row["payload"])
        forms = ["NONE"]
        for message, start, length in coords:
            turn = turns[message]
            if turn["side"] or start < 0 or length <= 0 or start + length > len(turn["text"]):
                raise ValueError("Некорректная граница фрагмента")
            forms.append(turn["text"][start : start + length])

        def unpack(table, forms=forms):
            return {forms[idx]: value for idx, value in table}

        baseline.append([row["chat_id"], fold, forms[old], unpack(prior)])
        readers.append((unpack(large), unpack(small)))
        votes.append(forms[vote] if vote is not None else None)
        odds.append(confidence)
    return baseline, readers, votes, odds
