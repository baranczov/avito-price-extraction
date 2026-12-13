"""Обучение двух моделей E5 на границах фрагментов из реплик покупателя."""

import itertools
import json
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import try_to_load_from_cache
from torch import nn
from transformers import AutoModel, AutoTokenizer

from backups import solve_1 as v1

MODEL = "intfloat/multilingual-e5-base"
REV = "d128750597153bb5987e10b1c3493a34e5a4502a"
TOKEN = re.compile(r"\d+|[^\W\d_]+|[^\s]", re.UNICODE)
DIGIT_WORD = re.compile(
    rf"(?:{v1.WORD}|{v1.BIG}|тр[её]хсот|сотк[ау]|полтинник|лимон|мильон|милион|полляма|тыщу|двестиписят)",
    re.IGNORECASE,
)
UNIT = re.compile(
    r"(?:[ктмрkpt]|ты[сщш]\w{0,6}|т[иы][сшщ][а-я]{0,4}|тсч|тр|руб\w{0,5}|рэ|рупий|ты[рч]|лям\w*|м[ил]+[ло]?[нл]?\w{0,3}|"
    r"сотен|руб|кк|евро|дол\w*|дирхам|лур|нал|штук[аи]?|кус\w*|косар\w*|[₽€$]|ку|квартплат\w*|коммунал\w*|сч[её]тчик\w*|"
    r"сутки|час|мес(?:яц)?|квадрат|куб|человека|о{1,3}|[.,:'+’/])",
    re.IGNORECASE,
)


def proposals(msg):
    """Формы из исходного сообщения, включая конкурирующие варианты границ."""
    masked = v1.HIDDEN.sub(lambda m: " " * len(m[0]), msg)
    words = list(TOKEN.finditer(masked))
    forms = set()
    for i, word in enumerate(words):
        w = word[0]
        if not (w.isdecimal() or DIGIT_WORD.fullmatch(w)):
            continue
        forms.add(word.span())
        for j in range(i + 1, min(i + 11, len(words))):
            a, b = words[j].span()
            if (
                b - word.start() > 38
                or masked[words[j - 1].end() : a] != msg[words[j - 1].end() : a]
            ):
                break
            nxt = words[j][0]
            if not (nxt.isdecimal() or UNIT.fullmatch(nxt) or DIGIT_WORD.fullmatch(nxt)):
                break
            if nxt not in (",", "'", "’", ":", "+", "/"):
                forms.add((word.start(), b))
    return forms


def build(rows, snapshot, small=False):
    model_id = "intfloat/multilingual-e5-small" if small else MODEL
    rev = "614241f622f53c4eeff9890bdc4f31cfecc418b3" if small else REV
    ck = try_to_load_from_cache(model_id, "model.safetensors", revision=rev)
    source = Path(ck).parent if isinstance(ck, str) else model_id
    tok = AutoTokenizer.from_pretrained(source, revision=rev)
    model = AutoModel.from_pretrained(source, revision=rev).eval()
    if small:
        final_blocks = model.encoder.layer[-2:]
        model.encoder.layer = model.encoder.layer[:-2]
    torch.set_num_threads(6)

    @lru_cache(maxsize=16384)
    def tokens(text):
        return tok.encode(v1.HIDDEN.sub(" ", text), add_special_tokens=False)

    items, spans, attr, owners = [], [], [], []
    for ri, (row, snap) in enumerate(zip(rows, snapshot)):
        turns = json.loads(row["payload"])
        original = defaultdict(set)
        for c in v1.candidates(turns):
            original[c.message].add((c.start, c.end))
        for mi, turn in enumerate(turns):
            if turn["side"]:
                continue
            text = turn["text"]
            boundaries = proposals(text) | original[mi]
            if not boundaries:
                continue
            clean = v1.HIDDEN.sub(lambda m: " " * len(m[0]), text)
            encoding = tok(
                clean, add_special_tokens=False, return_offsets_mapping=True, verbose=False
            )
            ids = encoding.input_ids
            offsets = np.array(encoding.offset_mapping)
            if not ids:
                continue
            prev = next((t["text"] for t in reversed(turns[:mi]) if t["side"]), "")
            nxt = next((t["text"] for t in turns[mi + 1 :] if t["side"]), "")
            recent = next((t["text"] for t in reversed(turns[:mi]) if not t["side"]), "")
            before = [
                tok.bos_token_id,
                *tokens(row["vertical"]),
                tok.eos_token_id,
                *tokens(recent[-120:])[-12:],
                tok.eos_token_id,
                *tokens(prev[-200:])[-22:],
                tok.eos_token_id,
            ]
            after = [tok.eos_token_id, *tokens(nxt[:200])[:22], tok.eos_token_id]
            chunks = defaultdict(list)
            for a, b in sorted(boundaries):
                lo = int(np.searchsorted(offsets[:, 1], a, side="right"))
                hi = int(np.searchsorted(offsets[:, 0], b, side="left")) - 1
                if lo > hi or hi >= len(ids):
                    continue
                chunks[lo // 48].append((lo, hi, a, b))
            for chunk, candidates in chunks.items():
                lo = max(0, chunk * 48 - 18)
                hi = min(len(ids), max((chunk + 1) * 48 + 18, max(c[1] for c in candidates) + 1))
                seq = before + ids[lo:hi] + after
                loc = []
                for start, stop, a, b in candidates:
                    form = text[a:b]
                    loc.append((len(spans), len(before) + start - lo, len(before) + stop - lo))
                    spans.append(form)
                    owners.append(ri)
                    tail = re.sub(r"^[\d\s.,]+", "", form.lower())
                    attr.append(
                        [
                            *[row["vertical"] == v for v in v1.VERTICALS],
                            len(form),
                            stop - start,
                            len(tail),
                            form[-1] == ".",
                            form[:1].isdigit(),
                            bool(re.search(r"[₽€$р]", tail)),
                            mi / max(len(turns), 1),
                            np.log1p(a),
                            np.log1p(len(text) - b),
                            np.log1p(len(turns)),
                            (a, b) in original[mi],
                            tail.startswith("т"),
                            tail.startswith("м"),
                            form in snap[3],
                            np.log1p(len(text)),
                        ]
                    )
                items.append((seq, len(before), len(before) + hi - lo, loc))
    # Храним один вектор контекста на окно и по два вектора на фрагмент.
    d = model.config.hidden_size
    if small:
        windows = [None] * len(items)
        mapping = [None] * len(items)
    else:
        context = np.empty((len(items), d), np.float16)
        ends = np.empty((len(spans), 2 * d), np.float16)
    item_ids = np.empty(len(spans), int)
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    with torch.inference_mode():
        for pos in range(0, len(order), 32):
            ix = order[pos : pos + 32]
            width = max(len(items[i][0]) for i in ix)
            inp = torch.full((len(ix), width), tok.pad_token_id)
            active = torch.zeros_like(inp)
            for k, i in enumerate(ix):
                seq = items[i][0]
                inp[k, : len(seq)] = torch.tensor(seq)
                active[k, : len(seq)] = 1
            output = model(inp, attention_mask=active, output_hidden_states=not small)
            h = (
                output.last_hidden_state
                if small
                else (output.hidden_states[-1] + output.hidden_states[-5]) * 0.5
            )
            for k, i in enumerate(ix):
                _, a, b, loc = items[i]
                indices, left, right = zip(*loc)
                if small:
                    positions = sorted(set(left) | set(right))
                    point = {pos: j + 6 for j, pos in enumerate(positions)}
                    parts = [h[k, 0], h[k, 1:a].mean(0), h[k, b : len(items[i][0])].mean(0)]
                    for chunk in torch.tensor_split(h[k, a:b], 3):
                        parts.append(chunk.mean(0) if len(chunk) else h[k, a:b].mean(0))
                    windows[i] = torch.cat((torch.stack(parts), h[k, positions])).half().numpy()
                    mapping[i] = (
                        np.array(indices),
                        np.array([point[j] for j in left]),
                        np.array([point[j] for j in right]),
                    )
                    continue
                context[i] = h[k, a:b].mean(0).numpy()
                ends[list(indices)] = torch.cat((h[k, list(left)], h[k, list(right)]), 1).numpy()
                item_ids[list(indices)] = i
    if small:
        return spans, np.array(owners), np.array(attr, np.float32), windows, mapping, final_blocks
    return spans, np.array(owners), np.array(attr, np.float32), ends, context, item_ids


def standardize(values, fit):
    mean = values[fit].mean(0, dtype=np.float64).astype(np.float32)
    sd = values[fit].std(0, dtype=np.float64).astype(np.float32).clip(1e-4)
    return torch.from_numpy(((values - mean) / sd).clip(-5, 5).astype(np.float32))


class SpanRanker(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Dropout(0.18), nn.Linear(width, 128), nn.LayerNorm(128), nn.GELU()
        )
        self.read = nn.Sequential(nn.Linear(384, 80), nn.GELU(), nn.Dropout(0.2), nn.Linear(80, 1))

    def forward(self, x, group, counts):
        h = self.encode(x)
        zero = h.new_zeros((len(counts), h.shape[1]))
        avg = zero.index_add(0, group, h) / counts[:, None]
        high = torch.full_like(zero, -1e4).scatter_reduce(0, group[:, None].expand_as(h), h, "amax")
        return self.read(torch.cat((h, avg[group], high[group]), 1)).flatten()


def extra_features(forms):
    return np.array(
        [
            [
                s.isdecimal(),
                bool(re.search(r"руб|₽", s, re.IGNORECASE)),
                bool(re.search(r"млн|мил", s, re.IGNORECASE)),
                "." in s,
                "," in s,
                "/" in s,
                "+" in s,
                len(s.split()),
                s.endswith("."),
                s[-1].isdigit(),
                len(re.findall(r"\d+", s)),
                s.strip() == s,
            ]
            for s in forms
        ],
        np.float32,
    )


def large_scores(rows, dataset, fit, hold):
    forms, owner, attrs, ends, ctx, item = dataset
    counts = np.bincount(owner, minlength=len(rows))
    ptr = np.r_[0, counts.cumsum()]
    ranges = [np.arange(a, b) for a, b in itertools.pairwise(ptr)]
    fit_span = np.flatnonzero(np.isin(owner, fit))
    inputs = torch.cat(
        (
            standardize(ends.astype(np.float32), fit_span),
            standardize(ctx.astype(np.float32), np.unique(item[fit_span]))[item],
            standardize(np.column_stack((attrs, extra_features(forms))), fit_span),
        ),
        1,
    )
    y = torch.tensor(
        [rows[i].get("target") == s for i, s in zip(owner, forms)], dtype=torch.float32
    )
    none = torch.tensor([r.get("target") == v1.NONE for r in rows], dtype=torch.float32)
    weights = torch.tensor(
        [
            2.5 if r["vertical"] == "Services" else 1.3 if r["vertical"] == "Realty" else 1.0
            for r in rows
        ]
    )
    train = np.array([i for i in fit if counts[i] and (none[i] or y[ranges[i]].any())])
    predict = [i for i in hold if counts[i]]

    def batch(ids):
        ix = np.concatenate([ranges[i] for i in ids])
        group = torch.from_numpy(np.repeat(np.arange(len(ids)), counts[ids]))
        return ix, group, torch.from_numpy(counts[ids])

    scores = []
    torch.set_num_threads(5)
    for seed in (31, 917):
        torch.manual_seed(seed)
        head = SpanRanker(inputs.shape[1])
        opt = torch.optim.AdamW(head.parameters(), lr=0.0007, weight_decay=0.03)
        for epoch in range(9):
            head.train()
            shuffled = train[torch.randperm(len(train)).numpy()]
            for pos in range(0, len(shuffled), 96):
                ids = shuffled[pos : pos + 96]
                ix, group, n = batch(ids)
                logits = head(inputs[ix], group, n)
                mass = logits.clamp(-15, 15).exp()
                total = torch.ones(len(ids)).index_add(0, group, mass)
                gold = none[ids].index_add(0, group, mass * y[ix])
                point = nn.functional.binary_cross_entropy_with_logits(
                    logits, y[ix], reduction="none"
                )
                point = torch.zeros(len(ids)).index_add(0, group, point) / n
                loss = ((total.log() - gold.log() + 0.2 * point) * weights[ids]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch in (3, 6, 8):
                head.eval()
                with torch.inference_mode():
                    batches = []
                    for pos in range(0, len(predict), 128):
                        ix, group, n = batch(predict[pos : pos + 128])
                        batches.append(head(inputs[ix], group, n))
                    scores.append(torch.cat(batches).numpy())
    return np.mean(scores, axis=0)


class TunedReader(nn.Module):
    def __init__(self, blocks, n_attr):
        super().__init__()
        import copy

        self.blocks = copy.deepcopy(blocks)
        self.head = nn.Sequential(
            nn.LayerNorm(1152), nn.Dropout(0.15), nn.Linear(1152, 96), nn.GELU()
        )
        self.score = nn.Linear(96 + n_attr, 1)

    def forward(self, hidden, valid, win, start, end, attr):
        mask = torch.zeros_like(valid, dtype=hidden.dtype).masked_fill(~valid, -1e4)
        for block in self.blocks:
            hidden = block(hidden, attention_mask=mask[:, None, None, :])
        span = torch.cat((hidden[win, start], hidden[win, end], hidden[win, 0]), 1)
        return self.score(torch.cat((self.head(span), attr), 1)).flatten()


def small_scores(rows, dataset, fit, hold):
    forms, owner, attrs, windows, mapping, blocks = dataset
    belongs = np.array([owner[m[0][0]] for m in mapping])
    train = np.flatnonzero(np.isin(belongs, fit))
    test = np.flatnonzero(np.isin(belongs, hold))
    fit_span = np.flatnonzero(np.isin(owner, fit))
    attrs = standardize(np.column_stack((attrs, extra_features(forms))), fit_span)
    y = torch.tensor(
        [rows[i].get("target") == s for i, s in zip(owner, forms)], dtype=torch.float32
    )
    weights = torch.tensor([1.8 if rows[i]["vertical"] == "Services" else 1.0 for i in belongs])
    lengths = [len(w) for w in windows]

    def batch(batch_ids):
        wids, ix, starts, ends = [], [], [], []
        width = max(lengths[w] for w in batch_ids)
        hid = torch.zeros((len(batch_ids), width, windows[0].shape[1]))
        valid = torch.zeros((len(batch_ids), width), dtype=torch.bool)
        for k, w in enumerate(batch_ids):
            ind, st, en = mapping[w]
            ix.extend(ind)
            wids.extend([k] * len(ind))
            starts.extend(st)
            ends.extend(en)
            hid[k, : lengths[w]] = torch.from_numpy(windows[w])
            valid[k, : lengths[w]] = True
        return np.array(ix), (
            hid,
            valid,
            torch.tensor(wids),
            torch.tensor(starts),
            torch.tensor(ends),
            attrs[ix],
        )

    torch.manual_seed(2026)
    torch.set_num_threads(6)
    net = TunedReader(blocks, attrs.shape[1])
    opt = torch.optim.AdamW(
        [
            {"params": net.blocks.parameters(), "lr": 0.000055},
            {"params": list(net.head.parameters()) + list(net.score.parameters()), "lr": 0.00055},
        ],
        weight_decay=0.03,
    )
    saved = []
    target_indices = np.flatnonzero(np.isin(owner, hold))
    for epoch in range(5):
        shuffled = train[torch.randperm(len(train)).numpy()]
        net.train()
        for pos in range(0, len(train), 64):
            ids = shuffled[pos : pos + 64]
            ix, args = batch(ids)
            log = net(*args)
            group = args[2]
            mass = log.clamp(-15, 15).exp()
            total = torch.ones(len(ids)).index_add(0, group, mass)
            gold = torch.zeros(len(ids)).index_add(0, group, mass * y[ix])
            gold = gold + (gold == 0).float()
            loss = ((total.log() - gold.log()) * weights[ids]).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if epoch in (2, 4):
            net.eval()
            pred = np.zeros(len(forms), np.float32)
            with torch.inference_mode():
                for pos in range(0, len(test), 64):
                    ix, args = batch(test[pos : pos + 64])
                    pred[ix] = net(*args).numpy()
            saved.append(pred[target_indices])
    return np.mean(saved, axis=0)


def collect(forms, owner, scores, hold):
    indices = np.flatnonzero(np.isin(owner, hold))
    assert np.all(np.diff(hold) > 0) and len(indices) == len(scores)
    lookup = {int(i): {} for i in hold}
    for i, score in zip(indices, scores):
        table = lookup[int(owner[i])]
        s = forms[i]
        # Повторные предложения важны, но не должны побеждать за счёт копипаста.
        if s in table:
            table[s] = max(table[s], float(score))
        else:
            table[s] = float(score)
    return list(lookup.values())


def fit_readers(rows, snapshot):
    """Каждый фрагмент получает два логита на соответствующем отложенном блоке."""
    folds = np.array([s[1] for s in snapshot])
    large = build(rows, snapshot)
    small = build(rows, snapshot, small=True)
    scores = [None] * len(rows)
    for fold in range(5):
        hold = np.flatnonzero(folds == fold)
        fit = np.flatnonzero((folds < max(3, fold)) & (folds != fold))
        print(f"E5, блок {fold + 1}/5", flush=True)
        a = collect(large[0], large[1], large_scores(rows, large, fit, hold), hold)
        b = collect(small[0], small[1], small_scores(rows, small, fit, hold), hold)
        for i, first, second in zip(hold, a, b):
            scores[i] = (first, second)
    return scores
