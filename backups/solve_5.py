"""Проверка роли спорной суммы в Services. Запуск: python -m backups.solve_5.
intent_features.json.gz содержит числовые признаки и индексы ручных меток train.
"""

import csv
import gzip
import json
import re
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import try_to_load_from_cache
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import solve_1 as v1

ROOT = Path(__file__).resolve().parents[1] / "data"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
ROLES = ("offer", "accept", "sell", "external", "quote", "reject", "other", "unclear")
QUESTION = (
    "Определи смысл выделенной суммы в реплике автора обращения. Выбери одну букву. "
    "A: своя ставка или бюджет. B: принимает цену исполнителя. "
    "C: хочет продать за эту сумму. D: чужая цена, прежняя покупка или сравнение. "
    "E: уточняет тариф исполнителя. F: отказывается по этой цене. "
    "G: количество, дата, долг, скидка или другая сумма. H: неясно."
)


def read_inputs():
    source = [r for split in ("train", "val", "test") for r in v1.rows_for(split)]
    rows = {r["chat_id"]: r for r in source if r["vertical"] == "Services"}
    with gzip.open(Path(__file__).with_name("intent_features.json.gz"), "rt") as f:
        features, labels = json.load(f)
    snapshots = []
    for index, fold, base, confidence, scores, spans in features:
        row = source[index]
        messages = json.loads(row["payload"])

        def extract(span, messages=messages):
            if span is None:
                return v1.NONE
            message, start, length = span
            return messages[message]["text"][start : start + length]

        snapshots.append(
            {
                "id": row["chat_id"],
                "fold": fold,
                "base": extract(base),
                "confidence": confidence,
                "scores": scores,
                "forms": list(map(extract, spans)),
            }
        )
    annotation = {
        (source[i]["chat_id"], mi, start, end): role for i, mi, start, end, role in labels
    }
    return rows, snapshots, annotation


def candidate_prompts(rows, snapshots):
    entries = []
    for r in snapshots:
        row = rows[r["id"]]
        ms = json.loads(row["payload"])
        cs = v1.candidates(ms)
        assert len(cs) == len(r["scores"]) == len(r["forms"])
        for j, (c, logit, form) in enumerate(zip(cs, r["scores"], r["forms"])):
            if c.lower or c.excluded or (logit < -4.2 and form != r["base"] and not c.explicit):
                continue
            idx = c.message
            text = ms[idx]["text"]
            mark = (
                text[max(0, c.start - 140) : c.start]
                + "«"
                + c.text
                + "»"
                + text[c.end : c.end + 140]
            )
            before = [t for t in ms[:idx] if not v1.HIDDEN.fullmatch(t["text"].strip())]
            prev = "\n".join(
                ("Исполнитель: " if t["side"] else "Заказчик: ") + t["text"][-125:]
                for t in before[-2:]
            )
            after = next((t["text"] for t in ms[idx + 1 :] if t["side"]), "")
            prompt = (
                f" system\n{QUESTION} \n user\n{prev}\n"
                f"Заказчик: {mark}\nИсполнитель: {after[:105]} \n assistant\n"
            )
            entries.append((r["id"], idx, c.start, c.end, j, form, v1.HIDDEN.sub(" ", prompt)))
    return entries


def encode(entries):
    cached = try_to_load_from_cache(MODEL, "model.safetensors", revision=REVISION)
    source = Path(cached).parent if isinstance(cached, str) else MODEL
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    lm = AutoModelForCausalLM.from_pretrained(source, revision=REVISION, dtype=torch.float32).eval()
    torch.set_num_threads(6)
    letters = [tokenizer.encode(c, add_special_tokens=False) for c in "ABCDEFGH"]
    assert all(len(piece) == 1 for piece in letters)
    readout = lm.get_output_embeddings().weight.detach()[[piece[0] for piece in letters]]
    unique = list(dict.fromkeys(e[-1] for e in entries))
    sequences = [tokenizer.encode(p, add_special_tokens=False) for p in unique]
    order = sorted(range(len(unique)), key=lambda j: len(sequences[j]))
    vectors = np.empty((len(unique), lm.config.hidden_size + 8), np.float32)
    with torch.inference_mode():
        for i in range(0, len(order), 12):
            idx = order[i : i + 12]
            width = max(len(sequences[j]) for j in idx)
            ids = torch.full((len(idx), width), tokenizer.pad_token_id)
            mask = torch.zeros_like(ids)
            for k, j in enumerate(idx):
                seq = sequences[j]
                ids[k, : len(seq)] = torch.tensor(seq)
                mask[k, : len(seq)] = 1
            states = lm.model(ids, attention_mask=mask, use_cache=False).last_hidden_state
            end = states[torch.arange(len(idx)), mask.sum(1) - 1]
            vectors[idx] = torch.cat((end, end @ readout.T), dim=1).numpy()
    index = {p: j for j, p in enumerate(unique)}
    return vectors[[index[e[-1]] for e in entries]]


def role_features(vectors, annotations, entries, train):
    """Восемь смыслов: прогноз по инструкции и прогноз по ручным примерам."""
    labels = np.array([annotations.get(e[:4], -1) for e in entries])
    annotated = train & (labels >= 0)
    codes = vectors[:, -8:]
    zero_shot = softmax(codes, axis=1)
    scaler = StandardScaler().fit(vectors[annotated, :-8])
    states = normalize(scaler.transform(vectors[:, :-8])) * 4
    x = np.column_stack((states, zero_shot * 2))
    role = LogisticRegression(C=1.5, max_iter=400, random_state=42)
    role.fit(x[annotated], labels[annotated])
    supervised = np.zeros_like(zero_shot)
    supervised[:, role.classes_] = role.predict_proba(x)
    return np.column_stack((zero_shot, supervised))


def candidate_table(rows, snapshots, entries):
    by_id = {r["id"]: r for r in snapshots}
    groups = {}
    for i, e in enumerate(entries):
        groups.setdefault(e[0], []).append(i)
    prior = np.empty(len(entries))
    extra = np.empty((len(entries), 6))
    for key, ix in groups.items():
        snap = by_id[key]
        mass = {}
        for i in ix:
            *_, j, form, _ = entries[i]
            strength = np.exp(np.clip(snap["scores"][j], -16, 16))
            mass[form] = mass.get(form, 0) + strength
        total = 1 + sum(mass.values())
        for i in ix:
            *_, j, form, _ = entries[i]
            chosen = form == snap["base"]
            p = snap["confidence"] if chosen else min(mass[form] / total, snap["confidence"])
            prior[i] = np.clip(p, 0.0001, 0.9999)
            extra[i] = (
                chosen,
                snap["base"] == v1.NONE,
                np.log1p(len(ix)),
                np.clip(snap["scores"][j], -6, 6),
                p,
                snap["confidence"],
            )
    fold = np.array([by_id[e[0]]["fold"] for e in entries])
    target = np.array([rows[e[0]].get("target") == e[5] for e in entries])
    return fold, prior, extra, target


def independent_reader(table, entries, vectors, annotations, fit_folds, hold_folds):
    """Второе мнение о смысле фрагмента без решения v4 в признаках."""
    fold, _, extra, target = table
    fit, hold = np.isin(fold, fit_folds), np.isin(fold, hold_folds)
    roles = role_features(vectors, annotations, entries, fit)
    state = StandardScaler().fit(vectors[fit, :-8]).transform(vectors[:, :-8])
    x = np.column_stack((normalize(state) * 7, roles * 2, extra[:, 2]))
    head = LogisticRegression(C=0.5, max_iter=300, solver="liblinear", random_state=42)
    head.fit(x[fit], target[fit])
    probabilities = head.predict_proba(x[hold])[:, 1]
    return dict(zip(np.flatnonzero(hold), probabilities))


# Уточняющие маркеры. «У других за X, сможете за столько же?» содержит
# встречное предложение, поэтому одному глаголу «предложили» доверять нельзя.
FOREIGN = re.compile(
    r"(?:мне|нам|другие|других|сосед|знаком|конкурент|местн|здесь|там|тут|уже).{0,55}(?:предлаг|предлож|считал|наш[её]л|нашла|платит|купил|берут|договорил)|(?:брал[аи]?|покупал[аи]?|купил[аи]?|наш[её]л|нашла)\s+(?:его |е[её] |почти |тут |там )?за|(?:уже )?забирают.{0,15}за"
)
QUOTE = re.compile(
    r"цен[ауы].{0,25}(?:актуаль|объявлен)|что (?:именно )?входит|(?:у вас|в объявлении).{0,20}(?:указан|написан)"
)
OFFER = re.compile(
    r"бюджет|рассчитыва|располага|готов[аы]? (?:заплатить|предложить)|могу (?:заплатить|потратить)|хотел[аи]? бы (?:до|за)|соглас(?:ен|на) на"
)
RIGHT = re.compile(
    r"^\s*(?:уложи|готов[аы]? (?:заплатить|купить)|(?:мой |наш )?бюджет|договоримся|максимум)"
)


def intent_signals(rows, entries):
    directions = np.zeros(len(entries), dtype=np.int8)
    for i, (cid, msg, start, end, *_) in enumerate(entries):
        text = json.loads(rows[cid]["payload"])[msg]["text"].lower()
        left, right = text[max(0, start - 95) : start], text[end : end + 85]
        if OFFER.search(left[-55:]) or RIGHT.search(right):
            directions[i] = 1
        elif (
            FOREIGN.search(left)
            or QUOTE.search(left)
            or re.match(r"^\s*(?:мне |нам )?(?:предлагали|предложили|брали|платили)", right)
        ):
            directions[i] = -1
    return directions


def check_intent(records, entries, prior, scores, directions, veto, rescue):
    baselines = {r["id"]: r["base"] for r in records}
    by_id = {}
    for i, p in scores.items():
        key, _, _, _, _, form, _ = entries[i]
        old = baselines[key]
        veto_candidate = old == form and directions[i] == -1
        rescue_candidate = old == v1.NONE and directions[i] == 1
        if not (veto_candidate or rescue_candidate):
            continue
        options = by_id.setdefault(key, {})
        if form not in options or p > options[form][0]:
            options[form] = p, prior[i]
    answers = {}
    for key, old in baselines.items():
        options = by_id.get(key, {})
        answer = old
        if old in options and options[old][0] < veto:
            answer = v1.NONE
        alternatives = [
            (p, form) for form, (p, support) in options.items() if p >= rescue and support >= 0.04
        ]
        if answer == v1.NONE and alternatives:
            answer = max(alternatives)[1]
        answers[key] = answer
    return answers


def compare(rows, records, answers):
    p = t = c = fixed = broken = changed = 0
    for r in records:
        a, b, gold = answers[r["id"]], r["base"], rows[r["id"]]["target"]
        p += a != v1.NONE
        t += gold != v1.NONE
        c += a == gold != v1.NONE
        fixed += b != gold == a
        broken += a != gold == b
        changed += a != b
    return (2 * c / (p + t), p, t, c, fixed, broken, changed)


def main():
    rows, records, annotation = read_inputs()
    entries = candidate_prompts(rows, records)
    vectors = encode(entries)
    table = candidate_table(rows, records, entries)
    base = {r["id"]: r["base"] for r in records}
    directions = intent_signals(rows, entries)
    dev = [r for r in records if r["fold"] in (0, 1)]
    scores = {}
    for fit, hold in (([0], [1]), ([1], [0])):
        scores.update(independent_reader(table, entries, vectors, annotation, fit, hold))
    options = []
    for veto in (0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.65):
        for rescue in (0.45, 0.55, 0.65, 0.75, 0.85, 1.0):
            pred = check_intent(dev, entries, table[1], scores, directions, veto, rescue)
            gains = []
            for fold in (0, 1):
                subset = [r for r in dev if r["fold"] == fold]
                gains.append(compare(rows, subset, pred)[0] - compare(rows, subset, base)[0])
            metric = compare(rows, dev, pred)
            options.append((min(gains), metric[0], -metric[-1], veto, rescue))
    _, _, _, veto, rescue = max(options)
    print("Пороги исключения и возврата цены:", veto, rescue)
    for name, fit, hold in (
        ("dev", None, [0, 1]),
        ("резерв train", [0, 1], [2]),
        ("val", [0, 1, 2], [3]),
        ("test", [0, 1, 2, 3], [4]),
    ):
        subset = [r for r in records if r["fold"] in hold]
        if fit is not None:
            scores = independent_reader(table, entries, vectors, annotation, fit, hold)
        pred = check_intent(subset, entries, table[1], scores, directions, veto, rescue)
        if name != "test":
            f1, p, t, c, fixed, broken, changed = compare(rows, subset, pred)
            print(
                f"{name}: Services F1 {compare(rows, subset, base)[0]:.5f} -> {f1:.5f}; "
                f"P={p}, T={t}, C={c}, исправлено={fixed}, испорчено={broken}, изменений={changed}"
            )
    with (ROOT / "answer_4.csv").open(encoding="utf-8", newline="") as f:
        submission = list(csv.DictReader(f))
    test = {r["chat_id"]: r for r in v1.rows_for("test")}
    assert len(submission) == len(test) == len({r["chat_id"] for r in submission})
    assert set(pred) == {cid for cid, row in test.items() if row["vertical"] == "Services"}
    changes = 0
    for row in submission:
        cid = row["chat_id"]
        if cid in pred:
            assert row["target_price"] == base[cid]
            changes += row["target_price"] != pred[cid]
            row["target_price"] = pred[cid]
        a = row["target_price"]
        assert a == v1.NONE or (
            a and any(a in t["text"] for t in json.loads(test[cid]["payload"]) if not t["side"])
        )
    with (ROOT / "answer_5.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["chat_id", "target_price"])
        writer.writeheader()
        writer.writerows(submission)
    print("Изменено в test, только Services:", changes)


if __name__ == "__main__":
    main()
