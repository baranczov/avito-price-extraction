"""Обучение второго уровня и отбор поправок по категории и типу ошибки."""

import json
import re
from collections import defaultdict

import numpy as np
from scipy.special import expit, logit

from backups import solve_1 as v1

from . import review


def surface(s):
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", s.lower().replace("ё", "е")))


def patterns(rows, forms):
    keys = []
    for r, choices in zip(rows, forms):
        buyers = [t["text"] for t in json.loads(r["payload"]) if not t["side"]]
        group = {}
        for price in choices:
            found = set()
            for text in buyers:
                if price not in text:
                    continue
                for m in re.finditer(re.escape(price), text):
                    a, b = m.span()
                    if (a and text[a - 1].isdigit() and price[0].isdigit()) or (
                        b < len(text) and text[b].isdigit() and price[-1].isdigit()
                    ):
                        continue
                    left = re.findall(r"[а-яa-z]+|#|[?!]", surface(text[max(0, a - 120) : a]))
                    right = re.findall(r"[а-яa-z]+|#|[?!]", surface(text[b : b + 120]))
                    shape = re.sub(r"#+", "#", surface(price)).strip()
                    found.update(
                        (
                            ("long", tuple(left[-7:]), tuple(right[:7]), shape),
                            ("short", tuple(left[-2:]), tuple(right[:2]), shape),
                            ("local", tuple(left[-4:]), tuple(right[:4])),
                        )
                    )
            group[price] = found
        keys.append(group)
    return keys


def pattern_evidence(rows, keys, fit, hold):
    counts = defaultdict(lambda: np.zeros(2, dtype=int))
    for j in fit:
        for form, table in keys[j].items():
            for key in table:
                counts[(rows[j]["vertical"], key)][int(rows[j]["target"] == form)] += 1
    answer = []
    for j in hold:
        evidence = {}
        for form, table in keys[j].items():
            out = []
            for view in ("short", "local", "long"):
                choices = [
                    counts.get((rows[j]["vertical"], key), (0, 0))
                    for key in table
                    if key[0] == view
                ]
                neg, pos = max(choices, key=lambda x: (sum(x), x[1]), default=(0, 0))
                out.extend(((pos + 1) / (neg + pos + 2), np.log1p(neg + pos)))
            evidence[form] = out
        answer.append(evidence)
    return answer


def cliplog(p):
    return float(logit(np.clip(p, 0.0001, 0.9999)))


def design(rows, snapshot, hold, proposals1, proposals2, memory):
    blocks, texts, labels = [], [], []
    for i, large, small, ev in zip(hold, proposals1, proposals2, memory):
        row = rows[i]
        _, _, old, prior = snapshot[i]
        forms = sorted(set(prior) | set(large) | set(small))
        texts.append(forms)
        if not forms:
            continue

        def nearest(form, prior=prior):
            digits = re.findall(r"\d+", form)
            near = [
                p
                for s, p in prior.items()
                if s != form
                and digits
                and (s in form or form in s)
                and digits == re.findall(r"\d+", s)
            ]
            return max(near, default=0.0)

        raw = np.array(
            [[cliplog(prior.get(s, 0)), large.get(s, -12), small.get(s, -12)] for s in forms]
        )
        high = raw.max(0)
        leaders = [forms[k] for k in raw.argmax(0)]
        rank = np.argsort(np.argsort(-raw, axis=0), axis=0)
        for j, s in enumerate(forms):
            near = nearest(s)
            digits = re.findall(r"\d+", s)
            text_features = [
                s == old,
                old == v1.NONE,
                s in prior,
                s in large,
                near,
                np.log1p(len(forms)),
                np.log1p(len(s)),
                len(digits),
                s.isdigit(),
                s.endswith("."),
                s[:1].isdigit(),
                s[-1].isdigit(),
                bool(re.search(r"руб|₽", s, re.IGNORECASE)),
                "/" in s or "+" in s,
                s.startswith(old) or old.startswith(s),
            ]
            blocks.append(
                [
                    *raw[j],
                    *(raw[j] - high),
                    *high,
                    *rank[j],
                    *[s == a for a in leaders],
                    *text_features,
                    *ev.get(s, [0.5, 0, 0.5, 0, 0.5, 0]),
                    *[row["vertical"] == v for v in v1.VERTICALS],
                ]
            )
            labels.append(s == row.get("target"))
    return texts, np.array(blocks, np.float32), np.array(labels)


def fit_meta(x, y):
    from catboost import CatBoostClassifier

    model = CatBoostClassifier(
        iterations=350,
        depth=4,
        learning_rate=0.045,
        thread_count=5,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
    )
    return model.fit(x, y)


def edit_proposals(ids, texts, x, meta, snap):
    offset = 0
    suggestions = []
    for i, forms in zip(ids, texts):
        old = snap[i][2]
        n = len(forms)
        if not n:
            suggestions.append((v1.NONE, "keep", -100.0))
            continue
        block = x[offset : offset + n]
        prior, large, small = block[:, :3].T
        near = block[:, 19]
        prior = np.maximum(prior, logit(np.clip(near * 0.35, 0.0001, 0.9999)))
        prior = np.maximum(prior, -3.0)
        score = 0.65 * meta[offset : offset + n] + 0.35 * (0.5 * prior + 0.25 * (large + small))
        offset += n
        top = int(np.argmax(score))
        candidate = forms[top]
        old_id = forms.index(old) if old in forms else None
        if old == v1.NONE:
            family, confidence = "add", score[top]
        elif score[top] < -0.25:
            candidate = v1.NONE
            family, confidence = "drop", -score[top]
        elif candidate != old:
            boundary = old in candidate or candidate in old
            family = "boundary" if boundary else "switch"
            confidence = score[top] - (score[old_id] if old_id is not None else -3.0)
        else:
            family, confidence = "keep", -100.0
        suggestions.append((candidate, family, float(confidence)))
    return suggestions


def choose_edits(rows, snap, suggestions):
    families = ("add", "drop", "switch", "boundary")
    policies = {}
    for family in families:
        thresholds = (-0.6, 0.0, 0.4, 0.8, 1.3, 2.0, 3.0)
        for vertical in v1.VERTICALS:
            dev = []
            for ids, edits in suggestions[:2]:
                d = [
                    (rows[i]["target"], snap[i][2], new, score)
                    for i, (new, kind, score) in zip(ids, edits)
                    if rows[i]["vertical"] == vertical and kind == family
                ]
                dev.append(d)
            best, chosen = 0.0, float("inf")
            for threshold in reversed(thresholds):
                gains = []
                for sample in dev:
                    active = [(y, o, n) for y, o, n, s in sample if s >= threshold]
                    # Оцениваем 2 ΔC − F1 ΔP с округлённым исходным F1 вертикали.
                    rate = 0.7 if vertical == "Services" else 0.9
                    net = sum(
                        2 * (int(y == n != v1.NONE) - int(y == o != v1.NONE))
                        - rate * (int(n != v1.NONE) - int(o != v1.NONE))
                        for y, o, n in active
                    )
                    gains.append(net)
                merit = sum(gains) - 0.45 * abs(gains[0] - gains[1])
                if min(gains) >= 0 and merit > max(1.5, best + 1e-8):
                    best, chosen = merit, threshold
            policies[(vertical, family)] = chosen
    return policies


def guarded(rows, snap, ids, edits, settings):
    return [
        new if strength >= settings.get((rows[i]["vertical"], kind), float("inf")) else snap[i][2]
        for i, (new, kind, strength) in zip(ids, edits)
    ]


def metrics(truth, answers):
    p = sum(a != v1.NONE for a in answers)
    t = sum(a != v1.NONE for a in truth)
    c = sum(a == b != v1.NONE for a, b in zip(answers, truth))
    return 2 * c / max(1, p + t)


def audit_edits(rows, snap, suggestions, settings, audit_val=True):
    for (vertical, family), threshold in list(settings.items()):
        if not np.isfinite(threshold):
            continue
        for ids, edits in suggestions[2 : (4 if audit_val else 3)]:
            chosen = [
                (
                    rows[i]["target"],
                    snap[i][2],
                    new if kind == family and margin >= threshold else snap[i][2],
                )
                for i, (new, kind, margin) in zip(ids, edits)
                if rows[i]["vertical"] == vertical
            ]
            gold, old, new = zip(*chosen)
            if metrics(gold, new) + 1e-12 < metrics(gold, old):
                settings[(vertical, family)] = float("inf")
                break
    return settings


def numeric_context(text, price):
    """Контекст каждого упоминания точной суммы в покупательской реплике."""
    locations = []
    for m in re.finditer(re.escape(price), text, re.IGNORECASE):
        a, b = m.span()
        if (a and text[a - 1].isdigit() and price[0].isdigit()) or (
            b < len(text) and text[b].isdigit() and price[-1].isdigit()
        ):
            continue
        left, right = text[max(0, a - 70) : a], text[b : b + 70]
        locations.append(
            [
                bool(v1.BUDGET.search(left) or v1.DIRECT.search(right)),
                bool(v1.YES.search(left[-35:] + " " + right[:35])),
                bool(
                    v1.EXTRA_LEFT.search(left)
                    or v1.EXTRA_RIGHT.search(right)
                    or v1.NONPRICE.match(right)
                ),
                bool(re.search(r"соглас|предлаг|готов|забер|возьм|бюджет", left + " " + right)),
                bool(re.search(r"всего|максимум|потолок|на руках|только", left + " " + right)),
                bool(
                    re.search(
                        r"продаю|купил|продал|обмен|сда[юл]|брал|покупал|скидк|раньше",
                        left + " " + right,
                    )
                ),
                bool(re.search(r"за\s*$", left)),
                text.strip(" ?!.") == price.lower(),
                len(text),
            ]
        )
    return locations


def pairwise_data(rows, snap, ids):
    features, targets, groups = [], [], []
    for i in ids:
        prior = snap[i][3]
        if len(prior) < 2:
            continue
        forms = sorted(prior, key=lambda f: -prior[f])[:8]
        turns = json.loads(rows[i]["payload"])
        amounts = np.array([v1.number_amount(s) for s in forms]).clip(1, 1e15)
        cues = []
        for j, s in enumerate(forms):
            matches = []
            places = []
            for k, t in enumerate(turns):
                if not t["side"] and s.lower() in t["text"].lower():
                    found = numeric_context(t["text"].lower(), s)
                    if found:
                        matches.extend(found)
                        places.append(k)
            cues.append(
                list(np.max(matches, axis=0) if matches else [0] * 9)
                + [
                    len(matches),
                    min(places, default=0) / len(turns),
                    max(places, default=0) / len(turns),
                    len(s),
                    bool(re.search(r"[а-я₽]", s, re.IGNORECASE)),
                    len(re.findall(r"\d", s)),
                    np.log1p(amounts[j]),
                    cliplog(prior[s]),
                ]
            )
        available = []
        for j, a in enumerate(forms):
            for l, b in enumerate(forms):
                if j == l or prior[a] < 0.015 or prior[b] < 0.015:
                    continue
                ca, cb = np.array(cues[j]), np.array(cues[l])
                ratio = amounts[j] / amounts[l]
                # При устном торге «350» и «350000» могут обозначать одну сумму.
                same_scale = np.log10(ratio)
                normalized = same_scale - 3 * round(same_scale / 3)
                feats = [
                    j,
                    l,
                    a == snap[i][2],
                    b == snap[i][2],
                    len(turns),
                    len(forms),
                    a in b or b in a,
                    *[rows[i]["vertical"] == v for v in v1.VERTICALS],
                    normalized,
                    abs(normalized) < 0.008,
                    *ca,
                    *cb,
                    *(ca - cb),
                ]
                available.append((a, b))
                features.append(feats)
                y = rows[i].get("target")
                targets.append(1 if y == a else 0 if y == b else -1)
        if available:
            groups.append((i, available))
    return np.array(features, np.float32), np.array(targets), groups


def train_pairs(train, test):
    """Учимся выбирать между двумя суммами на парах, где размечена одна из них."""
    from catboost import CatBoostClassifier

    x = np.concatenate([t[0] for t in train])
    y = np.concatenate([t[1] for t in train])
    use = y >= 0
    m = CatBoostClassifier(
        iterations=350,
        depth=4,
        learning_rate=0.04,
        random_seed=42,
        thread_count=5,
        allow_writing_files=False,
        verbose=False,
    )
    m.fit(x[use], y[use])
    return m.predict_proba(test[0])[:, 1]


def pair_choices(rows, snap, foldids):
    fold_data = [pairwise_data(rows, snap, ids) for ids in foldids]
    out = []
    for k, data in enumerate(fold_data):
        fit = [j for j in range(max(3, k)) if j != k]
        pred = train_pairs([fold_data[j] for j in fit], data)
        ofs = 0
        choices = {}
        for i, pairs in data[2]:
            probs = dict(zip(pairs, pred[ofs : ofs + len(pairs)]))
            ofs += len(pairs)
            old = snap[i][2]
            if old == v1.NONE:
                continue
            options = [((p + 1 - probs[(b, a)]) / 2, a) for (a, b), p in probs.items() if b == old]
            if options:
                choices[i] = max(options)
        out.append(choices)
    return out


def compare_edits(rows, ids, before, after, vertical):
    selected = [
        (rows[i]["target"], a, b)
        for i, a, b in zip(ids, before, after)
        if rows[i]["vertical"] == vertical
    ]
    y, a, b = zip(*selected)
    return metrics(y, b) - metrics(y, a)


def apply_pairs(rows, snap, suggestions, decoded, choices, audit_val=True):
    trial = []
    for (ids, _), base, options in zip(suggestions, decoded, choices):
        result = []
        for i, old in zip(ids, base):
            p, new = options.get(i, (0.0, old))
            result.append(new if old == snap[i][2] and p >= 0.65 else old)
        trial.append(result)
    approved = set()
    for v in v1.VERTICALS:
        gains = [compare_edits(rows, suggestions[k][0], decoded[k], trial[k], v) for k in range(4)]
        if sum(gains[:2]) > 0 and gains[2] > 0 and (not audit_val or gains[3] >= 0):
            approved.add(v)
    return [
        [b if rows[i]["vertical"] in approved else a for i, a, b in zip(ids, old, new)]
        for (ids, _), old, new in zip(suggestions, decoded, trial)
    ]


def semantic_review(rows, snap, suggestions, decoded, votes, audit_val=True):
    proposed = []
    for (ids, _), base in zip(suggestions, decoded):
        block = []
        for i, old in zip(ids, base):
            item = snap[i]
            options = review.shortlist(rows[i], item)
            if not options or old != item[2]:
                block.append((old, "keep", 0.0))
                continue
            new = votes[i]
            if new is None:
                raise ValueError("Отсутствует решение Qwen3 для спорного диалога.")
            prob = item[3]
            if new == old:
                family, score = "keep", 0.0
            elif old == v1.NONE:
                family, score = "add", prob[new]
            elif new == v1.NONE:
                family, score = "drop", 1 - prob.get(old, 0.0)
            else:
                family, score = "switch", prob[new] / max(1e-8, prob.get(old, 0.0) + prob[new])
            block.append((new, family, score))
        proposed.append(block)
    enabled = {}
    for vertical in v1.VERTICALS:
        for family in ("add", "drop", "switch"):
            best, setting = 0.0, float("inf")
            for cutoff in (0.65, 0.5, 0.40, 0.32, 0.25, 0.18, 0.12, 0.08, 0.04):
                gains = []
                for k in range(2):
                    ids = suggestions[k][0]
                    before = decoded[k]
                    after = [
                        new if kind == family and p >= cutoff else old
                        for old, (new, kind, p) in zip(before, proposed[k])
                    ]
                    gains.append(compare_edits(rows, ids, before, after, vertical))
                merit = sum(gains) - 0.35 * abs(gains[0] - gains[1])
                if min(gains) >= 0 and merit > best + 0.0003:
                    best, setting = merit, cutoff
            if np.isfinite(setting):
                for k in (2, 3) if audit_val else (2,):
                    ids = suggestions[k][0]
                    after = [
                        new if kind == family and p >= setting else old
                        for old, (new, kind, p) in zip(decoded[k], proposed[k])
                    ]
                    if compare_edits(rows, ids, decoded[k], after, vertical) < -1e-12:
                        setting = float("inf")
                        break
            enabled[(vertical, family)] = setting
    return [
        [
            new if strength >= enabled.get((rows[i]["vertical"], kind), float("inf")) else old
            for i, old, (new, kind, strength) in zip(ids, before, changes)
        ]
        for (ids, _), before, changes in zip(suggestions, decoded, proposed)
    ]


def service_evidence(rows, snap, ids, texts, x, meta):
    evidence = {}
    offset = 0
    for i, forms in zip(ids, texts):
        n = len(forms)
        if rows[i]["vertical"] == "Services" and snap[i][3]:
            choice = max(snap[i][3], key=snap[i][3].get)
            j = forms.index(choice) + offset
            evidence[i] = [float(meta[j]), float(x[j, 1]), float(x[j, 2])]
        offset += n
    return evidence


def service_verifier(rows, snap, suggestions, decoded, evidence, odds, audit_val=True):
    """Калибруем отношение правдоподобия Y/N на диалогах с известной точной ценой или NONE."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    blocks = []
    for k, ((ids, _), estimates) in enumerate(zip(suggestions, evidence)):
        inputs, labels, positions, choices = [], [], [], []
        for j, i in enumerate(ids):
            row = rows[i]
            if odds[i] is None:
                continue
            choice = max(snap[i][3], key=snap[i][3].get)
            if snap[i][2] not in (v1.NONE, choice):
                continue
            prior = snap[i][3]
            inputs.append([cliplog(prior[choice]), odds[i], *estimates[i], np.log1p(len(prior))])
            labels.append(row.get("target") == choice)
            choices.append(choice)
            positions.append(j)
        blocks.append((np.array(inputs), np.array(labels), positions, choices))
    confidences = []
    for k, (features, _, _, _) in enumerate(blocks):
        fit = [j for j in range(max(3, k)) if j != k]
        x = np.concatenate([blocks[j][0] for j in fit])
        y = np.concatenate([blocks[j][1] for j in fit])
        model = make_pipeline(
            StandardScaler(), LogisticRegression(solver="liblinear", C=0.4, random_state=42)
        )
        model.fit(x, y)
        confidences.append(expit(0.75 * model.decision_function(features) + 0.25 * features[:, 0]))

    def apply(k, threshold):
        out = list(decoded[k])
        for pos, price, p in zip(blocks[k][2], blocks[k][3], confidences[k]):
            i = suggestions[k][0][pos]
            if out[pos] == snap[i][2]:
                out[pos] = price if p >= threshold else v1.NONE
        return out

    # Порог один для появления и снятия цены: обе операции входят в знаменатель F1.
    best, winning = 0.0, None
    for t in (0.27, 0.32, 0.37, 0.42, 0.48):
        gains = [
            compare_edits(rows, suggestions[k][0], decoded[k], apply(k, t), "Services")
            for k in (0, 1)
        ]
        merit = sum(gains) - 0.35 * abs(gains[0] - gains[1])
        if min(gains) > 0 and merit > best:
            best, winning = merit, t
    if winning is None:
        return decoded
    out = [apply(k, winning) for k in range(5)]
    reserve = compare_edits(rows, suggestions[2][0], decoded[2], out[2], "Services")
    validation = compare_edits(rows, suggestions[3][0], decoded[3], out[3], "Services")
    if reserve <= 0 or (audit_val and validation < 0):
        return decoded
    print(f"Порог верификатора Services: {winning:.2f}", flush=True)
    return out


def fit_stack(rows, snap, scores):
    """Готовим оценки для каждого блока. Для val доступны только метки train."""
    folds = np.array([s[1] for s in snap])
    keys = patterns(rows, [set(row[3]) | set(a) | set(b) for row, (a, b) in zip(snap, scores)])
    batches = []
    for k in range(5):
        hold = np.flatnonzero(folds == k)
        fit = np.flatnonzero((folds < max(3, k)) & (folds != k))
        a, b = zip(*(scores[i] for i in hold))
        batches.append(
            (hold, *design(rows, snap, hold, a, b, pattern_evidence(rows, keys, fit, hold)))
        )
    suggestions = []
    evidence = []
    for k, (ids, texts, x, _) in enumerate(batches):
        fit_folds = [1 - k] if k < 2 else list(range(k))
        model = fit_meta(
            np.concatenate([batches[j][2] for j in fit_folds]),
            np.concatenate([batches[j][3] for j in fit_folds]),
        )
        meta = model.predict(x, prediction_type="RawFormulaVal")
        evidence.append(service_evidence(rows, snap, ids, texts, x, meta))
        suggestions.append((ids, edit_proposals(ids, texts, x, meta, snap)))
    thresholds = choose_edits(rows, snap, suggestions)
    pairs = pair_choices(rows, snap, [ids for ids, _ in suggestions])
    return suggestions, evidence, thresholds, pairs


def decode(rows, snap, stack, votes, odds, *, audit_val):
    """Применяем замены по очереди, сохраняя приоритет уже принятых решений."""
    suggestions, evidence, thresholds, pairs = stack
    settings = audit_edits(rows, snap, suggestions, thresholds.copy(), audit_val)
    decoded = [guarded(rows, snap, ids, edits, settings) for ids, edits in suggestions]
    decoded = apply_pairs(rows, snap, suggestions, decoded, pairs, audit_val)
    decoded = service_verifier(rows, snap, suggestions, decoded, evidence, odds, audit_val)
    return semantic_review(rows, snap, suggestions, decoded, votes, audit_val)
