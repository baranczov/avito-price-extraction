"""Третья версия. Запуск из корня: python -m backups.solve_3

Зависимости и малая модель те же, что в solve_2.py. Для нового энкодера
intfloat/multilingual-e5-base фиксирована ревизия. Веса берутся из кэша HF.
Идея общей нормализации и альтернативы без ответа адаптирована из
https://aclanthology.org/P18-1078/ . Контекст переговоров и роли сторон:
https://aclanthology.org/D18-1256/ .
"""

import csv
import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import try_to_load_from_cache
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from transformers import AutoModel, AutoTokenizer

from . import solve_1 as v1
from . import solve_2 as v2

MODEL = "intfloat/multilingual-e5-base"
REVISION = "d128750597153bb5987e10b1c3493a34e5a4502a"


def bargaining_vectors(rows, spans):
    checkpoint = try_to_load_from_cache(MODEL, "model.safetensors", revision=REVISION)
    source = Path(checkpoint).parent if isinstance(checkpoint, str) else MODEL
    tokenizer = AutoTokenizer.from_pretrained(source, revision=REVISION)
    encoder = AutoModel.from_pretrained(source, revision=REVISION).eval()

    @lru_cache(maxsize=16384)
    def tokens(text):
        return tokenizer.encode(v1.HIDDEN.sub(" ", text), add_special_tokens=False)

    start, sep = tokenizer.bos_token_id, tokenizer.eos_token_id
    items = []
    for row, candidates in zip(rows, spans):
        turns = json.loads(row["payload"])
        for c in candidates:
            msg = turns[c.message]["text"]
            # Для короткого ответа «120» важен предыдущий вопрос продавца.
            prev = next((t["text"] for t in reversed(turns[: c.message]) if t["side"]), "")
            nxt = next((t["text"] for t in turns[c.message + 1 :] if t["side"]), "")
            before = tokens(prev[-200:])[-16:]
            after = tokens(nxt[:150])[:16]
            left = tokens(msg[max(0, c.start - 150) : c.start])[-24:]
            price = tokens(c.text)[:12]
            right = tokens(msg[c.end : c.end + 150])[:24]
            first = 2 + len(before)
            mark = first + len(left)
            stop = mark + len(price)
            seq = [start, *before, sep, *left, *price, *right, sep, *after, sep]
            items.append((seq, first, mark, stop, stop + len(right)))
    order = sorted(range(len(items)), key=lambda j: len(items[j][0]))
    vectors = np.empty((len(order), encoder.config.hidden_size * 2), dtype=np.float32)
    torch.set_num_threads(6)
    with torch.inference_mode():
        for i in range(0, len(order), 36):
            ix = order[i : i + 36]
            width = max(len(items[j][0]) for j in ix)
            ids = torch.full((len(ix), width), tokenizer.pad_token_id)
            active = torch.zeros_like(ids)
            price_mask = torch.zeros_like(ids)
            buyer_mask = torch.zeros_like(ids)
            for k, j in enumerate(ix):
                seq, first, mark, stop, end = items[j]
                ids[k, : len(seq)] = torch.tensor(seq)
                active[k, : len(seq)] = 1
                price_mask[k, mark:stop] = 1
                buyer_mask[k, first:end] = 1
            layers = encoder(ids, attention_mask=active, output_hidden_states=True).hidden_states
            hidden = (layers[-1] + layers[-4]) * 0.5
            pooled = [
                (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
                for mask in (price_mask, buyer_mask)
            ]
            vectors[ix] = torch.cat(pooled, dim=1).numpy()
    return vectors


def price_history(rows, spans):
    """Совпадение или близость суммы к предыдущим и следующим репликам сторон."""
    features = []
    for row, candidates in zip(rows, spans):
        turns = json.loads(row["payload"])
        amounts = []
        for i, t in enumerate(turns):
            if t["side"]:
                for hit in v1.PRICE.finditer(v1.mask(t["text"])):
                    value = v1.number_amount(hit[0])
                    if value > 0:
                        amounts.append((i, value))
        for c in candidates:
            now = np.log1p(c.amount)
            contexts = (
                [v for i, v in amounts if i < c.message],
                [v for i, v in amounts if i > c.message],
                [a.amount for a in candidates if a.message < c.message],
                [a.amount for a in candidates if a.message > c.message],
            )
            record = []
            for values in contexts:
                ratios = (now - np.log1p(values)).clip(-7, 7)
                record.extend(
                    (
                        len(values),
                        c.amount in values,
                        min(abs(ratios), default=8),
                        min(ratios, default=8),
                        max(ratios, default=-8),
                    )
                )
            features.append(record)
    return np.asarray(features, np.float32)


def dialogue_ranker(features, data, rows, train_ids):
    """Логиты относительно NONE. Повторные вхождения эталона делят вероятность."""
    _, _, labels, groups, spans = data
    fit = np.isin(groups, train_ids)
    scaler = StandardScaler().fit(features[fit])
    x = torch.from_numpy(scaler.transform(features).clip(-5, 5))
    y = torch.from_numpy(labels.astype(np.float32))
    offsets = np.r_[0, np.cumsum([len(cs) for cs in spans])]
    sizes = np.diff(offsets)
    indices = [np.arange(a, b) for a, b in itertools.pairwise(offsets)]
    # Если эталона нет среди кандидатов, из его отсутствия нельзя вывести NONE.
    ids = np.asarray(
        [
            i
            for i in train_ids
            if len(indices[i]) and (rows[i]["target"] == v1.NONE or labels[indices[i]].any())
        ]
    )
    target_none = torch.tensor([r.get("target") == v1.NONE for r in rows], dtype=torch.float32)
    weights = torch.tensor([3.0 if r["vertical"] == "Services" else 1.0 for r in rows])
    torch.manual_seed(v1.SEED)
    torch.set_num_threads(4)
    head = nn.Sequential(
        nn.Dropout(0.18),
        nn.Linear(x.shape[1], 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(128, 1),
    )
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.00065, weight_decay=0.04)
    snapshots = []
    for epoch in range(10):
        head.train()
        shuffled = ids[torch.randperm(len(ids)).numpy()]
        for pos in range(0, len(ids), 128):
            batch = shuffled[pos : pos + 128]
            ix = np.concatenate([indices[i] for i in batch])
            group = torch.from_numpy(np.repeat(np.arange(len(batch)), sizes[batch]))
            mass = head(x[ix]).flatten().clamp(-16, 16).exp()
            all_mass = torch.ones(len(batch)).index_add(0, group, mass)
            correct_mass = target_none[batch].index_add(0, group, mass * y[ix])
            loss = (all_mass.log() - correct_mass.log()) * weights[batch]
            optimizer.zero_grad()
            loss.mean().backward()
            optimizer.step()
        if epoch in (3, 6, 9):
            head.eval()
            with torch.inference_mode():
                snapshots.append(torch.cat([head(b).flatten() for b in x.split(1024)]).numpy())
    return np.mean(snapshots, axis=0)


def rank_answers(rows, spans, old_logits, ranked, weight, threshold):
    """Оценка текста ответа, суммированная по его вхождениям в диалоге."""
    logits = (1 - weight) * old_logits + weight * ranked
    offset = 0
    answers = []
    for row, cs in zip(rows, spans):
        turns = json.loads(row["payload"])
        mass = {}
        direct_offers = []
        formatted = {}
        for c, score in zip(cs, logits[offset : offset + len(cs)]):
            if c.lower or c.excluded:
                continue
            text = turns[c.message]["text"]
            answer = c.text
            prefix = v2.PREFIX.search(text[: c.start])
            if prefix and answer[:1].isdigit():
                answer = text[prefix.start() : c.end]
            explicit = v2.BUDGET_LEFT.search(text[: c.start]) or v2.BUDGET_RIGHT.search(
                text[c.end :]
            )
            if explicit and not v1.NONPRICE.match(text[c.end :].lower()):
                score = max(score, 2.0)
                direct_offers.append(c)
            elif c.explicit:
                direct_offers.append(c)
            formatted[c.text] = answer
            mass[answer] = mass.get(answer, 0) + np.exp(np.clip(score, -16, 16))
        offset += len(cs)
        best = max(mass, key=mass.get) if mass else v1.NONE
        confidence = mass.get(best, 0) / (1.0 + sum(mass.values()))
        if len(direct_offers) > 1 and any(formatted[c.text] == best for c in direct_offers):
            # Несколько явно приемлемых цен: учитываем масштаб («45 тысяч … 48»).
            highest = v1.select(direct_offers, np.ones(len(direct_offers)), 0.5)
            best = formatted[highest]
        answers.append(best if confidence >= threshold else v1.NONE)
    return answers


def score_split(rows, data, small, extended, fit, score_ids):
    fit_data, _ = v2.subset_data(data, fit)
    score_data, ix = v2.subset_data(data, score_ids)
    score_rows = [rows[i] for i in score_ids]
    (base,) = v1.train_and_score(fit_data, [score_data])
    semantic = v2.semantic_scores(small, data, rows, fit)[ix]
    rank = dialogue_ranker(extended, data, rows, fit)[ix]
    # Параметры замороженной второй версии.
    old_logits = 0.35 * logit(base.clip(1e-6, 1 - 1e-6)) + 0.65 * semantic
    other = v1.predict(score_rows, score_data, base, v2.V1_THRESHOLDS)
    specialist = v2.service_answers(score_rows, score_data, base, semantic, 0.65, 0.30)
    baseline = [
        s if r["vertical"] == "Services" else a for r, s, a in zip(score_rows, specialist, other)
    ]
    return score_rows, score_data[-1], old_logits, rank, baseline


def main():
    train, val, test = v2.read_data()
    rows = train + val + test
    ids = np.arange(len(train))
    data = v1.prepare(rows)
    print("Кодирование контекста и цен", flush=True)
    small = v2.context_vectors(rows, data[-1])
    large = bargaining_vectors(rows, data[-1])
    features = np.column_stack((large, data[1], price_history(rows, data[-1])))
    del large
    categories = [r["vertical"] + str(r["target"] != v1.NONE) for r in train]
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=v1.SEED)
    runs = []
    for fit, hold in folds.split(ids, categories):
        service_ids = [i for i in hold if rows[i]["vertical"] == "Services"]
        runs.append(score_split(rows, data, small, features, fit, service_ids))
    cal = [r for run in runs for r in run[0]]
    old = [a for run in runs for a in run[-1]]
    baseline_f1 = v1.metrics(cal, old)["Services"][-1]
    options = []
    for weight in (0.0, 0.40, 0.65, 0.85):
        for threshold in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
            answers = [a for run in runs for a in rank_answers(*run[:4], weight, threshold)]
            options.append((v1.metrics(cal, answers)["Services"][-1], weight, threshold))
    decoder_only = max(f1 for f1, w, t in options if w == 0)
    print(f"Только новый выбор, без нового ранжирования: OOF F1={decoder_only:.5f}")
    best_f1, weight, threshold = max(options)
    print(
        f"Services OOF train: {baseline_f1:.5f} -> {best_f1:.5f}, вес {weight}, порог {threshold}",
        flush=True,
    )
    run = score_split(rows, data, small, features, ids, np.arange(len(train), len(rows)))
    proposals = rank_answers(*run[:4], weight, threshold)
    answers = [
        a if r["vertical"] == "Services" else b for r, a, b in zip(run[0], proposals, run[-1])
    ]
    before = v1.metrics(val, run[-1][: len(val)])
    after = v1.metrics(val, answers[: len(val)])
    for k in v1.VERTICALS:
        p, t, c, f1 = after[k]
        print(f"{k}: {before[k][-1]:.5f} -> {f1:.5f}  P={p} T={t} C={c}")
    print(f"macro-F1 {np.mean([m[-1] for m in after.values()]):.5f}")
    records = [(r["chat_id"], a) for r, a in zip(test, answers[len(val) :])]
    assert len(records) == len(test) == len({k for k, _ in records})
    for r, (_, a) in zip(test, records):
        assert a == v1.NONE or (
            a and any(a in t["text"] for t in json.loads(r["payload"]) if not t["side"])
        )
    reference = v1.ROOT / "answer_2.csv"
    if reference.is_file():
        with reference.open(encoding="utf-8", newline="") as stream:
            previous = {r["chat_id"]: r["target_price"] for r in csv.DictReader(stream)}
        assert set(previous) == {key for key, _ in records}
        assert all(previous[r["chat_id"]] == a for r, a in zip(test, run[-1][len(val) :]))
        changed = [r["vertical"] for r, (key, a) in zip(test, records) if previous[key] != a]
        assert all(k == "Services" for k in changed)
        print(f"Изменено в test: {len(changed)} ответов Services")
    output = v1.ROOT / "answer_3.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(records)


if __name__ == "__main__":
    main()
