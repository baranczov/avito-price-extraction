"""Ансамбль для четырёх вертикалей. Запуск из корня: python -m backups.solve_4

Python 3.12; версии библиотек и ревизии двух E5 см. в solve_2.py и solve_3.py.
Дополнительно нужен Qwen2.5-1.5B-Instruct фиксированной ревизии (ниже).
Обучение и инференс на CPU. Для замера на val используются только метки train.
Для answer_4.csv модели повторно обучаются на train + val.
"""

import copy
import csv
import itertools
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import try_to_load_from_cache
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize
from torch import nn
from transformers import AutoModel, AutoTokenizer

from . import solve_1 as v1
from . import solve_2 as v2
from . import solve_3 as v3


def small_source():
    cached = try_to_load_from_cache(v2.MODEL, "model.safetensors", revision=v2.REVISION)
    return Path(cached).parent if isinstance(cached, str) else v2.MODEL


def segment_vectors(rows, spans):
    """Фиксированные представления частей реплики после 10 слоёв BERT."""
    tokenizer = AutoTokenizer.from_pretrained(small_source(), revision=v2.REVISION)
    encoder = AutoModel.from_pretrained(small_source(), revision=v2.REVISION).eval()
    encoder.encoder.layer = encoder.encoder.layer[:-2]
    torch.set_num_threads(5)
    sep = [tokenizer.eos_token_id]

    @lru_cache(maxsize=16384)
    def tokens(text):
        return tokenizer.encode(v1.HIDDEN.sub(" ", text), add_special_tokens=False)

    items = []
    for row, candidates in zip(rows, spans):
        turns = json.loads(row["payload"])
        for c in candidates:
            msg = turns[c.message]["text"]
            previous = turns[: c.message]
            seller = next((t["text"] for t in reversed(previous) if t["side"]), "")
            buyer = next((t["text"] for t in reversed(previous) if not t["side"]), "")
            reply = next((t["text"] for t in turns[c.message + 1 :] if t["side"]), "")
            left = tokens(msg[max(0, c.start - 140) : c.start])[-24:]
            right = tokens(msg[c.end : c.end + 140])[:24]
            # Первый токен получает категорию; ещё восемь позиций описывают
            # соседние роли, левый/правый контекст и исходное написание цены.
            pieces = [
                [tokenizer.bos_token_id] + tokens(row["vertical"]) + sep,
                tokens(buyer[-110:])[-12:] + sep,
                tokens(seller[-170:])[-18:] + sep,
                left[:-4],
                left[-4:],
                tokens(c.text)[:12],
                right[:4],
                right[4:],
                sep + tokens(reply[:170])[:18] + sep,
            ]
            items.append(pieces)
    order = sorted(range(len(items)), key=lambda j: sum(map(len, items[j])))
    result = np.zeros((len(items), 9, encoder.config.hidden_size), np.float16)
    with torch.inference_mode():
        for offset in range(0, len(order), 48):
            ix = order[offset : offset + 48]
            sequences = [[token for part in items[j] for token in part] for j in ix]
            width = max(map(len, sequences))
            ids = torch.full((len(ix), width), tokenizer.pad_token_id)
            active = torch.zeros_like(ids)
            segment = torch.zeros_like(ids)
            for k, (j, seq) in enumerate(zip(ix, sequences)):
                ids[k, : len(seq)] = torch.tensor(seq)
                active[k, : len(seq)] = 1
                segment[k, : len(seq)] = torch.from_numpy(
                    np.repeat(np.arange(9), list(map(len, items[j])))
                )
            hidden = encoder(ids, attention_mask=active).last_hidden_state
            pooled = []
            for part in range(9):
                mask = ((segment == part) & active.bool()).unsqueeze(-1)
                pooled.append((hidden * mask).sum(1) / mask.sum(1).clamp_min(1))
            result[ix] = torch.stack(pooled, dim=1).half().numpy()
    return result


class PriceEncoder(nn.Module):
    def __init__(self, blocks, n_features):
        super().__init__()
        self.blocks = copy.deepcopy(blocks)
        self.head = nn.Sequential(
            nn.LayerNorm(768), nn.Dropout(0.15), nn.Linear(768, 96), nn.GELU()
        )
        self.output = nn.Linear(96 + n_features, 1)

    def forward(self, parts, numerical):
        # Сжатие в девять сегментов позволяет дообучить верхние блоки на CPU.
        valid = parts.abs().sum(-1) > 0
        mask = torch.zeros_like(valid, dtype=parts.dtype).masked_fill(~valid, -1e4)
        hidden = parts
        for block in self.blocks:
            hidden = block(hidden, attention_mask=mask[:, None, None, :])
        representation = self.head(torch.cat((hidden[:, 0], hidden[:, 5]), 1))
        return self.output(torch.cat((representation, numerical), 1)).flatten()


def tuned_logits(parts, numerical, data, rows, train_ids, predict_ids):
    torch.manual_seed(v1.SEED)
    torch.set_num_threads(5)
    groups = data[3]
    fit = np.flatnonzero(np.isin(groups, train_ids))
    _, pred = v2.subset_data(data, predict_ids)
    x = torch.from_numpy(parts)
    z = torch.from_numpy(StandardScaler().fit(numerical[fit]).transform(numerical).clip(-5, 5))
    y = torch.from_numpy(data[2].astype(np.float32))
    weights = torch.tensor([1.7 if rows[i]["vertical"] == "Services" else 1.0 for i in groups])
    original = AutoModel.from_pretrained(small_source(), revision=v2.REVISION)
    model = PriceEncoder(original.encoder.layer[-2:], z.shape[1])
    del original
    optimizer = torch.optim.AdamW(
        [
            {"params": model.blocks.parameters(), "lr": 0.00006},
            {
                "params": list(model.head.parameters()) + list(model.output.parameters()),
                "lr": 0.0006,
            },
        ],
        weight_decay=0.025,
    )
    loss_function = nn.BCEWithLogitsLoss(reduction="none")
    snapshots = []
    for epoch in range(5):
        model.train()
        order = fit[torch.randperm(len(fit)).numpy()]
        for pos in range(0, len(order), 128):
            ix = order[pos : pos + 128]
            loss = loss_function(model(x[ix].float(), z[ix]), y[ix])
            optimizer.zero_grad()
            (loss * weights[ix]).mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if epoch in (2, 4):
            model.eval()
            with torch.inference_mode():
                out = [
                    model(x[b].float(), z[b])
                    for b in np.array_split(pred, max(1, len(pred) // 180))
                ]
                snapshots.append(torch.cat(out).numpy())
    return np.mean(snapshots, axis=0)


def nearest_examples(large, rows, data, fit, score_ids):
    """Доля точных цен у семантически близких примеров той же вертикали из train."""
    groups = data[3]
    _, ix = v2.subset_data(data, score_ids)
    train = np.flatnonzero(np.isin(groups, fit))
    rng = np.random.default_rng(v1.SEED)
    proj = rng.normal(size=(large.shape[1], 192)).astype(np.float32)
    vectors = large @ proj
    vectors -= vectors[train].mean(axis=0)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(1e-6)
    vertical = np.asarray([r["vertical"] for r in rows])[groups]
    results = np.zeros((len(ix), 5), np.float32)
    for k in v1.VERTICALS:
        ref = train[vertical[train] == k]
        ref_vectors = np.ascontiguousarray(vectors[ref].T)
        positions = np.flatnonzero(vertical[ix] == k)
        for start in range(0, len(positions), 128):
            pos = positions[start : start + 128]
            sim = vectors[ix[pos]] @ ref_vectors
            best = np.argpartition(sim, -16, axis=1)[:, -16:]
            dist = np.take_along_axis(sim, best, axis=1)
            sort = np.argsort(-dist, axis=1)
            targets = np.take_along_axis(data[2][ref[best]], sort, axis=1)
            results[pos] = np.column_stack(
                (dist.max(1), dist.mean(1), targets[:, 0], targets[:, :4].mean(1), targets.mean(1))
            )
    return results


def branch_features(run, tuned, retrieved):
    rows, spans, old, large, first_answer = run
    features = []
    offset = 0
    for row, cs, first in zip(rows, spans, first_answer):
        n = len(cs)
        if not n:
            continue
        sl = slice(offset, offset + n)
        scores = np.column_stack((old[sl], large[sl], tuned[sl]))
        mean = scores.mean(1)
        leader = cs[np.argmax(mean)]
        prices = np.log1p([c.amount for c in cs])
        # Контекст сравнения рассчитывается внутри текущего чата.
        structural = [
            [
                c.explicit,
                c.excluded,
                c.lower,
                c.upper,
                c.text == first,
                c.text == leader.text,
                c.amount >= leader.amount,
                c.message - leader.message,
                sum(other.text == c.text for other in cs),
            ]
            for c in cs
        ]
        features.append(
            np.column_stack(
                (
                    scores,
                    scores - scores.max(0),
                    scores - scores.mean(0),
                    retrieved[sl],
                    np.full(n, n),
                    prices,
                    prices - np.log1p(leader.amount),
                    structural,
                    np.tile([row["vertical"] == k for k in v1.VERTICALS], (n, 1)),
                )
            )
        )
        offset += n
    assert offset == len(old)
    return np.concatenate(features).astype(np.float32)


# Окончания цены, встречающиеся в русскоязычных объявлениях. Модель ниже
# сравнивает разметку на train перед тем, как менять границу.
RATE = re.compile(
    r"\s*(?:(?:/\s*|\s+(?:за|в)\s+)(?:мес(?:яц)?|час|сутки|день|квадрат|куб|человека|м[²2])|"
    r"(?:\+\s*|\s+с\s+)(?:ку|к/у|коммуналк[аи]|сч[её]тчики))\b",
    re.IGNORECASE,
)
CASH = re.compile(r"(?:\.?\s*(?:лур|дирхам|рэ|тыр|тисяч|тыщ|тыш|тис|тисич|тиш)\b)", re.IGNORECASE)
JOIN = re.compile(r"['’]\d+(?:[.,]\d+)?(?:\s*(?:₽|тыс|млн|руб))?", re.IGNORECASE)


def variations(msg, c):
    variants = {c.text}
    right = msg[c.end :]
    for pattern in (RATE, CASH, JOIN):
        m = pattern.match(right)
        if m:
            variants.add(msg[c.start : c.end + m.end()])
    if c.text[:1].isdigit():
        first = re.search(r"(?<!\d)\d+[’']$", msg[: c.start])
        if first:
            variants.add(msg[first.start() : c.end])
    if right.startswith(".") and re.search(r"[а-яё]", c.text, re.IGNORECASE):
        variants.add(c.text + ".")
    if c.text.endswith("."):
        variants.add(c.text[:-1])
    prefix = v2.PREFIX.search(msg[: c.start])
    if prefix and c.text[:1].isdigit():
        variants.add(msg[prefix.start() : c.end])
    return sorted(variants)


def shape(text):
    return re.sub(r"\d+", "#", text.lower())


class PriceBoundaries:
    """Сглаженные частоты вариантов по классу окончания и соседней пунктуации."""

    def __init__(self, rows, spans):
        self.counts = Counter()
        for row, cs in zip(rows, spans):
            if row["target"] == v1.NONE:
                continue
            messages = json.loads(row["payload"])
            for c in cs:
                msg = messages[c.message]["text"]
                variants = variations(msg, c)
                if len(variants) < 2 or row["target"] not in variants:
                    continue
                for other in variants:
                    if other != c.text and row["target"] in (other, c.text):
                        family, key, context = self.keys(c, other, msg)
                        chosen = int(row["target"] == other)
                        self.counts[family, chosen] += 1
                        self.counts[key, chosen] += 1
                        self.counts[context, chosen] += 1

    @staticmethod
    def keys(c, other, msg):
        ending = shape(other[len(c.text) :]) if other.startswith(c.text) else shape(other) + "|"
        base = re.sub(r"^[#.,\s]+", "", shape(c.text))
        key = (base, ending)
        after = msg[c.start + max(len(other), len(c.text)) :].lstrip()
        context = (base, ending, "end" if not after else "word" if after[0].isalpha() else "punct")
        suffix = ending.strip()
        if "'" in suffix or "’" in suffix:
            family = "apostrophe"
        elif "/" in suffix and not suffix.startswith("с"):
            family = "rate"
        elif suffix.startswith("+"):
            family = "utilities"
        elif suffix.startswith(("тысяч", "тыщ")):
            family = "prefix"
        elif CASH.fullmatch(ending):
            family = "currency"
        else:
            family = ending
        return family, key, context

    def choose(self, msg, c):
        best, max_prob = c.text, 0.50
        for other in variations(msg, c):
            if other == c.text:
                continue
            family, key, context = self.keys(c, other, msg)
            yes, no = self.counts[key, 1], self.counts[key, 0]
            positive, negative = self.counts[family, 1], self.counts[family, 0]
            default = 0.95 if family in ("apostrophe", "currency") else 0.35
            pooled = (positive + 2 * default) / (positive + negative + 2)
            prior = (yes + 3 * pooled) / (yes + no + 3)
            prob = (self.counts[context, 1] + 2 * prior) / (
                self.counts[context, 1] + self.counts[context, 0] + 2
            )
            if prob > max_prob:
                best, max_prob = other, prob
        return best


QWEN = "Qwen/Qwen2.5-1.5B-Instruct"
QWEN_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


class OfferReader:
    """Однократное чтение спорного контекста. Ответ в CSV всегда берётся из сообщения."""

    def __init__(self):
        cached = try_to_load_from_cache(QWEN, "model.safetensors", revision=QWEN_REVISION)
        source = Path(cached).parent if isinstance(cached, str) else QWEN
        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=QWEN_REVISION)
        self.model = AutoModel.from_pretrained(
            source, revision=QWEN_REVISION, dtype=torch.float32
        ).eval()
        self.cache = {}

    def inputs(self, run):
        rows, spans, old, large, _ = run
        probability = expit(0.6 * old + 0.4 * large)
        offset = 0
        prompts = []
        for row, cs in zip(rows, spans):
            messages = json.loads(row["payload"])
            low, high = (0.03, 0.96) if row["vertical"] == "Services" else (0.15, 0.72)
            for c, p in zip(cs, probability[offset : offset + len(cs)]):
                if not low < p < high or c.lower or c.excluded:
                    prompts.append(None)
                    continue
                prev = next((t["text"] for t in reversed(messages[: c.message]) if t["side"]), "")
                nxt = next((t["text"] for t in messages[c.message + 1 :] if t["side"]), "")
                msg = messages[c.message]["text"]
                marked = (
                    msg[max(0, c.start - 125) : c.start]
                    + "«"
                    + c.text
                    + "»"
                    + msg[c.end : c.end + 125]
                )
                prompts.append(
                    f"Продавец: {prev[-95:]}\nПокупатель: {marked}\nПродавец: {nxt[:95]}\n"
                    "Выделенная сумма — предложение покупателя или его бюджет? Ответьте да или нет."
                )
            offset += len(cs)
        return prompts

    def encode(self, run):
        torch.set_num_threads(6)
        prompts = self.inputs(run)
        missing = dict.fromkeys(p for p in prompts if p is not None and p not in self.cache)
        template = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
        pairs = [
            (
                p,
                self.tokenizer.encode(
                    template.format(v1.HIDDEN.sub(" ", p)), add_special_tokens=False
                ),
            )
            for p in missing
        ]
        pairs.sort(key=lambda pair: len(pair[1]))
        with torch.inference_mode():
            for i in range(0, len(pairs), 12):
                batch = pairs[i : i + 12]
                width = max(len(seq) for _, seq in batch)
                ids = torch.full((len(batch), width), self.tokenizer.pad_token_id)
                mask = torch.zeros_like(ids)
                for k, (_, seq) in enumerate(batch):
                    ids[k, : len(seq)] = torch.tensor(seq)
                    mask[k, : len(seq)] = 1
                states = self.model(ids, attention_mask=mask, use_cache=False).last_hidden_state
                out = states[torch.arange(len(batch)), mask.sum(1) - 1].numpy()
                for (p, _), v in zip(batch, out):
                    self.cache[p] = v.astype(np.float16)
        result = np.zeros((len(prompts), self.model.config.hidden_size), np.float16)
        for i, p in enumerate(prompts):
            if p is not None:
                result[i] = self.cache[p]
        return result


def reader_logits(train_vec, train_x, train_y, vectors, x, fallback):
    """Значение контекста Qwen калибруется на ценах из других фолдов."""
    active = np.any(train_vec != 0, axis=1)
    needed = np.any(vectors != 0, axis=1)
    result = fallback.copy()
    if not needed.any():
        return result
    scale = StandardScaler().fit(train_vec[active].astype(np.float32))
    numeric = StandardScaler().fit(train_x[active])

    def design(vec, extra):
        text = normalize(scale.transform(vec.astype(np.float32))) * 6
        return np.column_stack((text, numeric.transform(extra).clip(-5, 5) * 0.45))

    model = LogisticRegression(C=0.5, max_iter=300, solver="liblinear", random_state=v1.SEED)
    model.fit(design(train_vec[active], train_x[active]), train_y[active])
    result[needed] = model.decision_function(design(vectors[needed], x[needed]))
    return result


def meta_model(x, y):
    model = v1.CatBoostClassifier(
        iterations=350,
        depth=4,
        learning_rate=0.045,
        thread_count=5,
        random_seed=v1.SEED,
        verbose=False,
        allow_writing_files=False,
    )
    return model.fit(x, y)


def decisions(run, scores, boundaries, joint):
    rows, spans = run[:2]
    choices = []
    offset = 0
    for row, cs in zip(rows, spans):
        turns = json.loads(row["payload"])
        mass, offers, rendered = {}, [], {}
        for c, score in zip(cs, scores[offset : offset + len(cs)]):
            if c.lower or c.excluded:
                continue
            msg = turns[c.message]["text"]
            answer = boundaries.choose(msg, c)
            explicit = v2.BUDGET_LEFT.search(msg[: c.start]) or v2.BUDGET_RIGHT.search(msg[c.end :])
            if explicit and not v1.NONPRICE.match(msg[c.end :].lower()):
                offers.append(c)
                score = max(2.0, score)
            elif c.explicit:
                offers.append(c)
            rendered[id(c)] = answer
            strength = np.exp(np.clip(score, -16, 16))
            if joint:
                mass[answer] = mass.get(answer, 0) + strength
            else:
                mass[answer] = max(mass.get(answer, 0), strength)
        offset += len(cs)
        best = max(mass, key=mass.get) if mass else v1.NONE
        top = mass.get(best, 0)
        confidence = top / (1 + (sum(mass.values()) if joint else top))
        if len(offers) > 1 and any(rendered[id(c)] == best for c in offers):
            highest = v1.select(offers, np.ones(len(offers)), 0.5)
            best = next(rendered[id(c)] for c in offers if c.text == highest)
        choices.append((best, confidence))
    return choices


def third_answers(run):
    ranked = v3.rank_answers(*run[:4], 0.40, 0.25)
    return [p if r["vertical"] == "Services" else b for r, p, b in zip(run[0], ranked, run[-1])]


def configurations(run, fine, stacked, boundaries, reader, collective):
    baseline = third_answers(run)
    yield "v3", [(a, 1.0) for a in baseline]
    old = run[2]
    ranked = run[3]
    mixed = 0.30 * old + 0.30 * ranked + 0.40 * fine
    stack = 0.65 * stacked + 0.35 * mixed
    variants = [
        ("rank", 0.6 * old + 0.4 * ranked),
        ("fine", fine),
        ("mix", mixed),
        ("stack", stack),
    ]
    prior = 0.6 * old + 0.4 * ranked
    checked = 0.55 * reader + 0.45 * prior
    variants.extend(
        (
            ("reader", 0.55 * reader + 0.45 * stack),
            ("reader+rank", checked),
            ("set+stack", 0.4 * collective + 0.6 * stack),
            ("set+reader", 0.4 * collective + 0.6 * checked),
        )
    )
    for name, scores in variants:
        for joint in (False, True):
            yield (
                name + ("+dialogue" if joint else "+mention"),
                decisions(run, scores, boundaries, joint),
            )


def labels_for(run):
    return np.array([c.text == r["target"] for r, cs in zip(run[0], run[1]) for c in cs])


def optimize(rows, candidates):
    config = {}
    for k in v1.VERTICALS:
        group = [i for i, r in enumerate(rows) if r["vertical"] == k]
        truth = np.array([rows[i]["target"] for i in group])
        positives = sum(truth != v1.NONE)
        best = (-1, 0)
        for name, choices in candidates.items():
            spans = np.array([choices[i][0] for i in group])
            conf = np.array([choices[i][1] for i in group])
            for t in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
                active = (conf >= t) & (spans != v1.NONE)
                f1 = 2 * np.sum(active & (spans == truth)) / (sum(active) + positives)
                key = (f1, -abs(t - 0.4))
                if key > best:
                    best, config[k] = key, (name, t)
        print(f"{k} OOF {best[0]:.5f}  {config[k]}")
    return config


class DialogueHead(nn.Module):
    """Каждый кандидат получает контекст всех остальных сумм в этом диалоге."""

    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Dropout(0.20), nn.Linear(width, 96), nn.LayerNorm(96), nn.GELU()
        )
        self.score = nn.Sequential(
            nn.Linear(288, 80), nn.GELU(), nn.Dropout(0.23), nn.Linear(80, 1)
        )

    def forward(self, x, group, counts):
        hidden = self.encode(x)
        total = hidden.new_zeros((len(counts), hidden.shape[1]))
        mean = total.index_add(0, group, hidden) / counts[:, None]
        ix = group[:, None].expand_as(hidden)
        maximum = torch.full_like(total, -1e4).scatter_reduce(0, ix, hidden, "amax")
        return self.score(torch.cat((hidden, mean[group], maximum[group]), 1)).flatten()


def dialogue_ensemble(features, rows, data, fit, hold):
    groups, spans = data[3:]
    active = np.isin(groups, fit)
    x = torch.from_numpy(StandardScaler().fit(features[active]).transform(features).clip(-5, 5))
    y = torch.from_numpy(data[2].astype(np.float32))
    sizes = np.array([len(cs) for cs in spans])
    offsets = np.r_[0, sizes.cumsum()]
    indices = [np.arange(a, b) for a, b in itertools.pairwise(offsets)]
    none = torch.tensor([r.get("target") == v1.NONE for r in rows], dtype=torch.float32)
    weights = torch.tensor([2.0 if r["vertical"] == "Services" else 1.0 for r in rows])
    fit = np.array([i for i in fit if sizes[i] and (none[i] or y[indices[i]].any())])
    hold = [i for i in hold if sizes[i]]

    def batch(ids):
        ix = np.concatenate([indices[i] for i in ids])
        group = torch.from_numpy(np.repeat(np.arange(len(ids)), sizes[ids]))
        return ix, group, torch.from_numpy(sizes[ids])

    predictions = []
    torch.set_num_threads(4)
    for seed in (73, 2026):
        torch.manual_seed(seed)
        head = DialogueHead(x.shape[1])
        opt = torch.optim.AdamW(head.parameters(), lr=0.0007, weight_decay=0.035)
        for epoch in range(8):
            head.train()
            shuffled = fit[torch.randperm(len(fit)).numpy()]
            for pos in range(0, len(fit), 128):
                ids = shuffled[pos : pos + 128]
                ix, group, counts = batch(ids)
                score = head(x[ix], group, counts)
                mass = score.clamp(-16, 16).exp()
                total = torch.ones(len(ids)).index_add(0, group, mass)
                correct = none[ids].index_add(0, group, mass * y[ix])
                point = nn.functional.binary_cross_entropy_with_logits(
                    score, y[ix], reduction="none"
                )
                point = torch.zeros(len(ids)).index_add(0, group, point) / counts
                loss = ((total.log() - correct.log() + 0.35 * point) * weights[ids]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch in (3, 7):
                head.eval()
                with torch.inference_mode():
                    scores = []
                    for pos in range(0, len(hold), 256):
                        ix, group, counts = batch(hold[pos : pos + 256])
                        scores.append(head(x[ix], group, counts))
                    predictions.append(torch.cat(scores).numpy())
    return np.mean(predictions, axis=0)


def score_inputs(rows, data, small, extended, large, parts, numerical, fit, hold):
    run = v3.score_split(rows, data, small, extended, fit, hold)
    tuned = tuned_logits(parts, numerical, data, rows, fit, hold)
    retrieved = nearest_examples(large, rows, data, fit, hold)
    collective = dialogue_ensemble(np.column_stack((small, extended)), rows, data, fit, hold)
    return run, tuned, branch_features(run, tuned, retrieved), collective


def apply_config(run, tuned, stacked, bounds, reader, collective, config):
    variants = dict(configurations(run, tuned, stacked, bounds, reader, collective))
    answers = []
    for i, row in enumerate(run[0]):
        name, threshold = config[row["vertical"]]
        text, confidence = variants[name][i]
        answers.append(text if confidence >= threshold else v1.NONE)
    return answers


def main():
    train, val, test = v2.read_data()
    rows = train + val + test
    ids = np.arange(len(train))
    data = v1.prepare(rows)
    print("Кодирование чатов", flush=True)
    small = v2.context_vectors(rows, data[-1])
    large = v3.bargaining_vectors(rows, data[-1])
    parts = segment_vectors(rows, data[-1])
    numerical = np.column_stack((data[1], v3.price_history(rows, data[-1])))
    extended = np.column_stack((large, numerical))
    categories = [r["vertical"] + str(r["target"] != v1.NONE) for r in train]
    folds = list(
        StratifiedKFold(n_splits=3, shuffle=True, random_state=v1.SEED).split(ids, categories)
    )
    training_runs = []
    for i, (fit, hold) in enumerate(folds):
        print(f"Обучение, блок {i + 1}/3", flush=True)
        training_runs.append(
            score_inputs(rows, data, small, extended, large, parts, numerical, fit, hold)
        )
    xs = [x for _, _, x, _ in training_runs]
    ys = [labels_for(run) for run, _, _, _ in training_runs]
    print("Qwen: чтение спорных сумм", flush=True)
    reader = OfferReader()
    vectors = [reader.encode(run) for run, _, _, _ in training_runs]
    cal_rows, options = [], {}
    for i, (run, tuned, x, collective) in enumerate(training_runs):
        other = [j for j in range(len(folds)) if j != i]
        train_x = np.concatenate([xs[j] for j in other])
        train_y = np.concatenate([ys[j] for j in other])
        model = meta_model(train_x, train_y)
        fit = folds[i][0]
        bounds = PriceBoundaries([rows[j] for j in fit], [data[-1][j] for j in fit])
        stacked = model.predict(x, prediction_type="RawFormulaVal")
        q = reader_logits(
            np.concatenate([vectors[j] for j in other]),
            train_x,
            train_y,
            vectors[i],
            x,
            0.6 * run[2] + 0.4 * run[3],
        )
        cal_rows.extend(run[0])
        for name, choices in configurations(run, tuned, stacked, bounds, q, collective):
            options.setdefault(name, []).extend(choices)
    config = optimize(cal_rows, options)
    train_x, train_y, train_vec = map(np.concatenate, (xs, ys, vectors))
    # Оценка до добавления val в обучение. Кандидаты, пороги и схема сборки
    # уже подобраны по out-of-fold предсказаниям на train.
    run, tuned, x, collective = score_inputs(
        rows, data, small, extended, large, parts, numerical, ids, np.arange(len(train), len(rows))
    )
    val_vec = reader.encode(run)
    meta = meta_model(train_x, train_y)
    bounds = PriceBoundaries(train, data[-1][: len(train)])
    q = reader_logits(train_vec, train_x, train_y, val_vec, x, 0.6 * run[2] + 0.4 * run[3])
    stacked = meta.predict(x, prediction_type="RawFormulaVal")
    answers = apply_config(run, tuned, stacked, bounds, q, collective, config)
    old = third_answers(run)
    before = v1.metrics(val, old[: len(val)])
    after = v1.metrics(val, answers[: len(val)])
    for k in v1.VERTICALS:
        p, t, c, f1 = after[k]
        print(f"{k}: {before[k][-1]:.5f} -> {f1:.5f} (P={p}, T={t}, C={c})")
    print(f"macro-F1 {np.mean([m[-1] for m in after.values()]):.5f}", flush=True)

    # Перерасчёт для test использует всю доступную разметку. Для второго
    # уровня берём оценки val, полученные до добавления этих строк в обучение.
    count = sum(map(len, run[1][: len(val)]))
    train_x = np.concatenate((train_x, x[:count]))
    train_y = np.concatenate((train_y, labels_for((val, run[1][: len(val)]))))
    train_vec = np.concatenate((train_vec, val_vec[:count]))
    fit = np.arange(len(train) + len(val))
    print("Финальное обучение на train + val", flush=True)
    test_run, tuned, x, collective = score_inputs(
        rows, data, small, extended, large, parts, numerical, fit, np.arange(len(fit), len(rows))
    )
    test_vec = reader.encode(test_run)
    q = reader_logits(
        train_vec, train_x, train_y, test_vec, x, 0.6 * test_run[2] + 0.4 * test_run[3]
    )
    bounds = PriceBoundaries(train + val, data[-1][: len(fit)])
    stacked = meta_model(train_x, train_y).predict(x, prediction_type="RawFormulaVal")
    final = apply_config(test_run, tuned, stacked, bounds, q, collective, config)
    records = [(r["chat_id"], a) for r, a in zip(test, final)]
    assert len(records) == len(test) == len({k for k, _ in records})
    for row, (_, a) in zip(test, records):
        assert a == v1.NONE or (
            a and any(a in t["text"] for t in json.loads(row["payload"]) if not t["side"])
        )
    output = v1.ROOT / "answer_4.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(records)


if __name__ == "__main__":
    main()
