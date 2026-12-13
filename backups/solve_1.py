"""Извлечение предложения покупателя. Запуск: python -m backups.solve_1."""

import csv
import itertools
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1] / "data"
VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"
SEED = 42
SPACE = r"[^\S\n\r]*"
SCALE = (
    r"миллион(?:а|ов)?|милион(?:а|ов)?|миллиард(?:а|ов)?|млрд|млн|мил|мл|лям(?:а|ов)?|"
    r"тысяч(?:ами|и|а|у)?|тыщ(?:и|а|у)?|тыс|косар(?:ей|я|ь)|штук[аи]?|[кk]{1,2}|[тtм]"
)
CURRENCY = r"руб(?:лей|ля|ль)?|[рp]|рубл[яьи]|доллар(?:а|ов)?|евро|[₽$€]"
NUM = r"\d+(?:(?:[ \u00a0\u202f]+\d{3}(?!\d))|(?:[.,]\d+))*"
UNIT = rf"(?:(?:{SCALE})(?:\.?{SPACE}(?:{CURRENCY}))?|(?:{CURRENCY}))"
WORD_VALUES = {
    "один": 1,
    "одну": 1,
    "два": 2,
    "две": 2,
    "три": 3,
    "четыре": 4,
    "пять": 5,
    "шесть": 6,
    "семь": 7,
    "восемь": 8,
    "девять": 9,
    "десять": 10,
    "одиннадцать": 11,
    "двенадцать": 12,
    "тринадцать": 13,
    "четырнадцать": 14,
    "пятнадцать": 15,
    "шестнадцать": 16,
    "семнадцать": 17,
    "восемнадцать": 18,
    "девятнадцать": 19,
    "двадцать": 20,
    "тридцать": 30,
    "сорок": 40,
    "пятьдесят": 50,
    "шестьдесят": 60,
    "семьдесят": 70,
    "восемьдесят": 80,
    "девяносто": 90,
    "сто": 100,
    "двести": 200,
    "триста": 300,
    "четыреста": 400,
    "пятьсот": 500,
    "шестьсот": 600,
    "семьсот": 700,
    "восемьсот": 800,
    "девятьсот": 900,
    "полтора": 1.5,
    "полмиллиона": 500000,
    "сотку": 100,
    "полтинник": 50,
    "десятку": 10,
    "пятёрку": 5,
}
WORD = "|".join(sorted(WORD_VALUES, key=len, reverse=True))
BIG = r"миллион(?:а|ов)?|лям(?:а|ов)?|тысяч[аиу]?|тыщ[ауи]?"
WRITTEN = rf"(?<!\w)(?:{WORD}|{BIG})(?: +(?:{WORD}|{BIG}|сотен|млн|рублей|долларов))*(?!\w)"
MILLIONS = r"миллион(?:а|ов)?|лям(?:а|ов)?|млн|м"
COMPOUND = rf"(?<!\w)(?:(\d+){SPACE}(?:{MILLIONS})|миллион|лям)\s+(\d{{1,3}})(?!\d)(?:{SPACE}(?:тысяч[аи]?|тыс|т)(?!\w))?"
PRICE = re.compile(
    rf"{COMPOUND}|{NUM}(?:{SPACE}(?:[₽$€]|{UNIT}(?![а-яёa-z])))?|{WRITTEN}", re.IGNORECASE
)
MILLION_PARTS = re.compile(COMPOUND, re.IGNORECASE)
HIDDEN = re.compile(r"<[^>\n]+>|\\u[0-9a-fA-F]{4}")
TOKENS = re.compile(r"[а-яёa-z]+|\d+|[^\w\s]", re.IGNORECASE)
RANGE = re.compile(r"\s*(?:[-–—]|до)\s*", re.IGNORECASE)
YES = re.compile(
    r"заб[еи]р|возьм|бюджет|готов|купл|выкуп|максимум|уступ|отдад|отда[шс]|рассмотр|предлож|предлага|на руках"
)
NO = re.compile(r"доплат|скидк|доставк|скин|сброс|обмен|дорог")
REJECT = re.compile(r"\bнет\b|неинтерес|не интерес|мало|дешев|не готов|не отдам|торг")
NONPRICE = re.compile(
    r"^\s*(?:год|лет|дн|час|км|кг|гб|gb|метр|мес|шт|чел|процент|%|мм|см|соток|кв\b)"
)
ABBREV_DOT = re.compile(r"[тt]\s*\.\s*[рp]$", re.IGNORECASE)
EXTRA_LEFT = re.compile(
    r"(?:\b(?:скидк[ауи]|доплат(?:[ауые]|ой)|доплатить|скинете|скинуть|сбросить|скидочку)"
    r"(?:\s+(?:в размере|на|в|около|ещё|еще))?|"
    r"(?<!с )\bдоставк[ауи](?:\s+(?:стоит|обойдется|за|в|стоит около)){0,2})\s*[:=—-]?\s*$"
)
EXTRA_RIGHT = re.compile(
    r"^\s*(?:(?:скидк[аиу]|доплат[ауы]|доплачу|доплатить|скинете|сбросите)\b|"
    r"(?:за|на)\s+доставку\b|(?:для меня\s+)?(?:слишком\s+)?дорого\b|"
    r"(?:я\s+)?не (?:потяну|готов[аы]?\b|куплю|возьму)|неинтересно\b)"
)
REJECT_LEFT = re.compile(
    r"\bне (?:готов[аы]? (?:купить|забрать)|куплю|возьму|согласен|согласна)\s+за\s*$"
)
BUDGET = re.compile(
    r"(?:\b(?:бюджет\w*|максимум|потолок|на руках|располагаю|рассчитываю|могу предложить|"
    r"готов[аы]? (?:купить|забрать)|(?:куплю|заберу|возьму)|(?:скинете|снизите) до|"
    r"хочу уложиться|надеял[аи]?сь уложиться)"
    r"(?:\s+(?:на|до|за|в|есть|всего|только|около|примерно|заказчицы)){0,3})\s*[:—-]?\s*$"
)
DIRECT = re.compile(
    r"^\s*(?:(?:я|сегодня|завтра|сразу|бы|готов[аы]?|могу|и)\s+){0,3}"
    r"(?:заберу|забрать|куплю|купить|возьму|беру|уступите|отдадите|договоримся|уложиться)\b"
)


def number_amount(span):
    compound = MILLION_PARTS.fullmatch(span)
    if compound:
        return int(compound[1] or 1) * 1_000_000 + int(compound[2]) * 1000
    match = re.match(NUM, span)
    if match:
        raw = re.sub(r"\s", "", match[0])
        parts = re.split("[.,]", raw)
        if all(len(p) == 3 for p in parts[1:]):
            value = float("".join(parts))
        else:
            value = float(parts[0] + "." + "".join(parts[1:]))
        suffix = span[match.end() :].lower().strip()
        if suffix.startswith(("млрд", "миллиард")):
            return value * 1e9
        if suffix.startswith(("м", "лям", "кк", "kk")):
            return value * 1e6
        if suffix.startswith(("т", "t", "к", "k", "штук")):
            return value * 1e3
        return value
    total = chunk = 0
    for word in span.lower().split():
        if word.startswith(("тыс", "тыщ", "миллион", "лям")) or word == "млн":
            multiplier = 1000 if word.startswith("ты") else 1000000
            total += (chunk or 1) * multiplier
            chunk = 0
        elif word == "сотен":
            chunk *= 100
        else:
            chunk += WORD_VALUES.get(word, 0)
    if total >= 1_000_000 and 100 <= chunk < 1000:
        chunk *= 1000
    return total + chunk


def mask(text):
    return HIDDEN.sub(lambda m: "#" * len(m[0]), text)


@dataclass
class Candidate:
    message: int
    start: int
    end: int
    text: str
    amount: float
    upper: bool = False
    lower: bool = False
    excluded: bool = False
    explicit: bool = False


def candidates(messages):
    result = []
    for i, msg in enumerate(messages):
        if msg["side"]:
            continue
        text = msg["text"]
        prev = None
        masked = mask(text)
        for match in PRICE.finditer(masked):
            a, b = match.span()
            if ABBREV_DOT.search(text[a:b]) and text[b : b + 1] == ".":
                b += 1
            span = text[a:b]
            cand = Candidate(i, a, b, span, number_amount(span))
            left, right = masked[max(0, a - 80) : a].lower(), masked[b : b + 80].lower()
            cand.excluded = bool(
                EXTRA_LEFT.search(left) or EXTRA_RIGHT.search(right) or REJECT_LEFT.search(left)
            )
            own_money = re.search(r"у меня\s*$", left) and re.search(
                r"тыс|руб|[₽тк]$", span, re.IGNORECASE
            )
            cand.explicit = bool(
                (BUDGET.search(left) or DIRECT.search(right) or own_money)
                and not NONPRICE.search(right)
            )
            if prev and RANGE.fullmatch(text[prev.end : a]):
                prev.lower = cand.upper = True
                cand.explicit |= prev.explicit
            result.append(cand)
            prev = cand
    return result


def tokenize(text):
    return [
        "число" if token.isdigit() else token.lower().replace("ё", "е")
        for token in TOKENS.findall(re.sub(r"#{2,}", " знак ", text))
    ]


def lexical(prefix, tokens):
    for word in tokens:
        yield prefix + word
        if len(word) >= 5:
            yield prefix + "~" + word[:4]
    for a, b in itertools.pairwise(tokens):
        yield prefix + a + "_" + b


def design(row):
    msgs = json.loads(row["payload"])
    spans = candidates(msgs)
    clean = [mask(m["text"]).lower() for m in msgs]
    tokens = [tokenize(t) for t in clean]
    amounts = [c.amount for c in spans]
    counts = Counter(c.message for c in spans)
    data = []
    for j, c in enumerate(spans):
        i = c.message
        left, right = clean[i][: c.start], clean[i][c.end :]
        lt, rt = tokenize(left[-180:]), tokenize(right[:180])
        prior = tokens[i - 1][-24:] if i else []
        after = tokens[i + 1][:24] if i + 1 < len(msgs) else []
        feat = []
        for prefix, words in (("l", lt[-12:]), ("r", rt[:12]), ("p", prior), ("n", after)):
            feat.extend(lexical(prefix, words))
        category = row["vertical"]
        feat.extend(category + f for f in lexical("l", lt[-5:]))
        feat.extend(category + f for f in lexical("r", rt[:5]))
        for pos, word in enumerate(lt[-3:][::-1]):
            feat.append(f"L{pos}{word[:6]}")
        for pos, word in enumerate(rt[:3]):
            feat.append(f"R{pos}{word[:6]}")
        raw = c.text.lower()
        tail = re.sub(r"^[\d\s.,]+", "", raw)
        feat += [
            "unit" + tail,
            "shape" + re.sub(r"\d+", "0", raw),
            "vert" + row["vertical"],
            "edge" + (lt[-1] if lt else "^") + "_" + (rt[0] if rt else "$"),
        ]
        val = c.amount
        nearby = clean[i + 1] if i + 1 < len(msgs) else ""
        floor = max(val, 1)
        num = [
            *[row["vertical"] == k for k in VERTICALS],
            np.log1p(val),
            len(raw),
            len(tail),
            val > 0 and val % 10 == 0,
            val > 0 and val % 100 == 0,
            val > 0 and val % 1000 == 0,
            1950 <= val <= 2035,
            raw.isdigit(),
            "." in raw,
            "," in raw,
            bool(re.search(r"\s", raw)),
            bool(re.search(r"[₽$€р]", raw)),
            c.upper,
            c.lower,
            c.excluded,
            c.explicit,
            len(msgs),
            i,
            i / len(msgs),
            len(left),
            len(right),
            len(lt),
            len(rt),
            j,
            len(spans) - j - 1,
            counts[i],
            len(spans),
            val == max(amounts),
            np.log1p(max(amounts) / floor),
            sum(v > val for v in amounts),
            bool(YES.search(left[-75:])),
            bool(YES.search(right[:75])),
            bool(NO.search(left[-40:])),
            bool(NO.search(right[:40])),
            bool(NONPRICE.match(right)),
            bool(REJECT.search(nearby)),
            left.rstrip().endswith((" за", " до")),
            right.lstrip().startswith("?"),
            bool(left[-1:].isalnum()),
            bool(right[:1].isalnum()),
            bool(i and msgs[i - 1]["side"]),
            bool(i + 1 < len(msgs) and msgs[i + 1]["side"]),
            bool(
                re.search(r"бюджет|рассчитыва|уложит|надеял|хотел|потолок", left[-75:] + right[:55])
            ),
            bool(re.search(r"сколько|какая цена|какую сумму|бюджет", clean[i - 1] if i else "")),
            bool(
                re.search(
                    r"сколько стоит|какая стоимость|подскажите стоим|указано|написано", clean[i]
                )
            ),
            bool(re.search(r"неинтерес|дорого|не устраива|не могу", right[:30])),
        ]
        data.append((feat, num))
    return spans, data


def rows_for(split):
    with (ROOT / f"{split}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def prepare(rows):
    words, nums, labels, groups, spans = [], [], [], [], []
    for i, row in enumerate(rows):
        cs, features = design(row)
        spans.append(cs)
        for c, (lex, num) in zip(cs, features):
            words.append(lex)
            nums.append(num)
            labels.append(c.text == row.get("target"))
            groups.append(i)
    return words, np.asarray(nums, dtype="float32"), np.array(labels), np.array(groups), spans


def identity(tokens):
    return tokens


def train_and_score(train, eval_data):
    words, nums, y, groups, _ = train
    vocab = CountVectorizer(analyzer=identity, min_df=2, binary=True, dtype=np.float32)
    x = vocab.fit_transform(words)
    test_x = [vocab.transform(d[0]) for d in eval_data]
    # Вход второго уровня для каждого обучающего диалога получен вне его фолда.
    oof = np.zeros(len(y))
    eval_logits = [np.zeros(m.shape[0]) for m in test_x]
    folds = GroupKFold(n_splits=4)
    for fit, hold in folds.split(x, y, groups):
        model = LogisticRegression(solver="liblinear", C=0.6, max_iter=160, random_state=SEED)
        model.fit(x[fit], y[fit])
        oof[hold] = model.decision_function(x[hold])
        for scores, matrix in zip(eval_logits, test_x):
            scores += model.decision_function(matrix) / folds.n_splits
    boost = CatBoostClassifier(
        iterations=560,
        depth=5,
        learning_rate=0.06,
        verbose=False,
        thread_count=6,
        random_seed=SEED,
        allow_writing_files=False,
    )
    boost.fit(np.column_stack((nums, oof)), y)
    return [
        boost.predict_proba(np.column_stack((data[1], logits)))[:, 1]
        for data, logits in zip(eval_data, eval_logits)
    ]


def select(spans, scores, threshold):
    eligible = [
        (c, p)
        for c, p in zip(spans, scores)
        if (p >= threshold or c.explicit) and not (c.lower or c.excluded)
    ]
    if not eligible:
        return NONE
    # В торге «45 тысяч ... за 48 заберу» второе предложение наследует масштаб.
    # Полностью записанные суммы и величины с валютой сохраняют свой масштаб.
    anchors = [
        c for c, _ in eligible if re.search(r"тыс|млн|миллион|лям|[ткk]$", c.text, re.IGNORECASE)
    ]

    def comparable(item):
        cand, prob = item
        amount = cand.amount
        if 0 < amount < 1000 and re.fullmatch(r"\d+(?:[.,]\d+)?", cand.text):
            nearest = sorted(
                anchors, key=lambda a: (abs(a.message - cand.message), abs(a.start - cand.start))
            )
            for anchor in nearest:
                for scale in (1000, 1000000):
                    if 0.5 * anchor.amount <= amount * scale <= 2 * anchor.amount:
                        return amount * scale, prob
        return amount, prob

    return max(eligible, key=comparable)[0].text


def predict(rows, data, scores, thresholds):
    answers = []
    offset = 0
    for row, spans in zip(rows, data[-1]):
        answers.append(
            select(spans, scores[offset : offset + len(spans)], thresholds[row["vertical"]])
        )
        offset += len(spans)
    assert offset == len(scores)
    return answers


def metrics(rows, answers):
    result = {}
    for k in VERTICALS:
        pairs = [(r["target"], a) for r, a in zip(rows, answers) if r["vertical"] == k]
        p = sum(a != NONE for t, a in pairs)
        t = sum(v != NONE for v, a in pairs)
        c = sum(v == a != NONE for v, a in pairs)
        result[k] = (p, t, c, 2 * c / max(p + t, 1))
    return result


def main():
    train, val, test = map(rows_for, ("train", "val", "test"))
    # Совпадающие payload не должны попадать по разные стороны проверки.
    held = {r["payload"] for r in val}
    by_payload = defaultdict(list)
    for r in train:
        if r["payload"] not in held:
            by_payload[r["payload"]].append(r)
    train = [rr[0] for rr in by_payload.values() if len({r["target"] for r in rr}) == 1]
    core, calibration = train_test_split(
        train,
        test_size=0.20,
        random_state=SEED,
        stratify=[(r["vertical"], r["target"] != NONE) for r in train],
    )
    core_data, cal_data = map(prepare, (core, calibration))
    (cal_scores,) = train_and_score(core_data, [cal_data])
    # Выбор порога на отложенной части train. При равенстве ближе к 0.45.
    grid = np.arange(0.25, 0.66, 0.05)
    sweep = {
        t: metrics(
            calibration, predict(calibration, cal_data, cal_scores, dict.fromkeys(VERTICALS, t))
        )
        for t in grid
    }
    thresholds = {k: max(grid, key=lambda t: (sweep[t][k][-1], -abs(t - 0.45))) for k in VERTICALS}
    print("Пороги", {k: round(float(t), 2) for k, t in thresholds.items()}, flush=True)
    del core_data, cal_data
    train_data, val_data, test_data = map(prepare, (train, val, test))
    val_scores, test_scores = train_and_score(train_data, [val_data, test_data])
    val_answers = predict(val, val_data, val_scores, thresholds)
    report = metrics(val, val_answers)
    print("vertical  P  T  C  F1")
    for k, (p, t, c, f1) in report.items():
        print(f"{k:10} {p:4} {t:4} {c:4} {f1:.5f}")
    print(f"macro-F1 {np.mean([s[-1] for s in report.values()]):.5f}")
    answers = predict(test, test_data, test_scores, thresholds)
    ids = [r["chat_id"] for r in test]
    assert len(set(ids)) == len(ids) == len(answers)
    for row, a in zip(test, answers):
        assert a == NONE or (
            a and any(a in m["text"] for m in json.loads(row["payload"]) if not m["side"])
        )
    output = ROOT / "answer.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(zip(ids, answers))
    with output.open(encoding="utf-8", newline="") as stream:
        parsed = csv.DictReader(stream)
        assert parsed.fieldnames == ["chat_id", "target_price"]
        assert [(r["chat_id"], r["target_price"]) for r in parsed] == list(zip(ids, answers))
    print(f"{output.name}: {len(answers)} строк")


if __name__ == "__main__":
    main()
