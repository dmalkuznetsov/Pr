"""Воспроизведение разбиения, обучения и выбора модели из чекпойнта 3."""

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path
from time import perf_counter
from urllib.request import urlretrieve
from zlib import crc32

import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from navec import Navec
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize

from app.domain import ARTIFACTS, TOKEN, Label, ModelID
from app.services.classifier import Classifier, ranking, tokens

SEED = 42
ARCHIVE = "navec_hudlit_v1_12B_500K_300d_100q.tar"
NAVEC_SHA256 = "0a89ec8198d0ae9ee3bbb31bbf2c0115bf033e56a337b74d6ca1fe5623165446"
PHRASES = {
    "в каком году": "назовите год, когда",
    "где": "в каком месте",
    "когда": "в какое время",
    "как называется": "какое название носит",
    "как назывался": "какое название носил",
    "как называлась": "какое название носила",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(source: Path, destination: Path) -> None:
    raw = pd.read_csv(source / "sberquad_sample.csv", keep_default_na=False)
    labels = pd.read_csv(source / "question_types.csv", keep_default_na=False)
    frame = raw.merge(labels, on=["id", "question"], how="left", validate="one_to_one")
    if len(frame) != len(labels) or not frame.label.isin(list(Label)).all():
        raise ValueError("Проверьте соответствие id, формулировок и меток двух CSV")
    frame["context_id"] = pd.factorize(frame.context, sort=True)[0]
    frame["split"] = "train"
    splitter = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    for fold, (_, indices) in enumerate(splitter.split(frame, frame.label, groups=frame.context)):
        if fold < 2:
            frame.loc[indices, "split"] = ["test", "validation"][fold]
    frame[["id", "context_id", "question", "label", "split"]].to_csv(
        destination, index=False, lineterminator="\n"
    )


def rephrase(text: str) -> str:
    for old, new in PHRASES.items():
        if text.lower().startswith(old + " "):
            return new + text[len(old) :]
    return text


def typo(text: str) -> str:
    for match in re.finditer(r"[а-яёА-ЯЁ]{5,}", text):
        i = match.start() + 2
        if text[i] != text[i + 1]:
            return text[:i] + text[i + 1] + text[i] + text[i + 2 :]
    return text


def word_hash(word: str) -> int:
    return crc32(word.encode("utf-8"))


def embeddings(questions, vectors, dimension):
    matrix = np.zeros((len(questions), dimension), dtype=np.float32)
    for i, text in enumerate(questions):
        known = [vectors[w] for w in tokens(text) if w in vectors]
        if known:
            matrix[i] = np.mean(known, axis=0)
    return normalize(matrix)


def get_navec(path: Path) -> Navec:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        urlretrieve("https://storage.yandexcloud.net/natasha-navec/packs/" + ARCHIVE, part)
        if digest(part) != NAVEC_SHA256:
            raise ValueError("Получен другой архив Navec")
        part.replace(path)
    if digest(path) != NAVEC_SHA256:
        raise ValueError("Проверьте версию архива Navec")
    return Navec.load(path)


def aggregate(model: Classifier, frame: pd.DataFrame, prefix: str) -> dict[str, np.ndarray]:
    """Достаточные статистики. Ни один массив не хранит исходный порядок примеров."""
    questions = frame.question.tolist()
    probabilities = model.predict_proba(questions)
    order, _ = ranking(probabilities, 0.9)
    ranked = np.asarray(model.classes)[order]
    target_index = (ranked == frame.label.to_numpy()[:, None]).argmax(axis=1)
    cumulative = np.take_along_axis(probabilities, order, axis=1).cumsum(axis=1)
    # В списке длины k эталон найден, если его нулевой индекс меньше k.
    hits = np.bincount(target_index, minlength=5).cumsum()
    previous = np.column_stack((np.zeros(len(frame)), cumulative[:, :-1]))
    before = previous[np.arange(len(frame)), target_index]
    times = []
    for _ in range(3):
        start = perf_counter()
        for question in questions:
            ranking(model.predict_proba([question]), 0.90)
        times.append((perf_counter() - start) * 1000 / len(questions))
    return {
        f"{prefix}_hits": hits,
        f"{prefix}_before": np.sort(before),
        f"{prefix}_cuts": np.sort(cumulative[:, :-1], axis=None),
        f"{prefix}_ms": np.asarray(np.median(times)),
    }


def train_models(navec_path: Path, data_path: Path, output: Path):
    data = pd.read_csv(data_path, keep_default_na=False)
    if data.groupby("context_id").split.nunique().max() != 1:
        raise ValueError("Вопросы одного контекста попали в разные части выборки")
    train = data[data.split == "train"].reset_index(drop=True)
    valid = data[data.split == "validation"].reset_index(drop=True)
    if set(train.label) != set(Label) or not len(valid):
        raise ValueError("Проверьте классы и разбиение")
    scores = {}
    checksums = {}

    def export(name, x_train, x_valid, words, **extra):
        model = LogisticRegression(C=1.0, max_iter=500, random_state=SEED).fit(x_train, train.label)
        path = output / f"{name}.npz"
        np.savez_compressed(
            path,
            classes=model.classes_.astype(str),
            weights=model.coef_,
            intercept=model.intercept_,
            words=np.asarray(words, dtype=str),
            **extra,
        )
        portable = Classifier(path)
        probabilities = portable.predict_proba(valid.question.tolist())
        np.testing.assert_allclose(probabilities, model.predict_proba(x_valid), atol=1e-6)
        order, _ = ranking(probabilities, 0.90)
        ranked = model.classes_[order]
        matches = ranked == valid.label.to_numpy()[:, None]
        scores[name] = (int(matches[:, :2].any(axis=1).sum()), int(matches[:, 0].sum()))
        checksums[name] = digest(path)
        print(f"{name:15} Top-2 {scores[name][0]}/{len(valid)}, Top-1 {scores[name][1]}/{len(valid)}")

    params = dict(token_pattern=TOKEN, max_features=4000, dtype=np.float32)
    bow = CountVectorizer(**params).fit(train.question)
    export(
        ModelID.BOW,
        bow.transform(train.question),
        bow.transform(valid.question),
        bow.get_feature_names_out(),
    )
    tfidf = TfidfVectorizer(token_pattern=TOKEN, vocabulary=bow.vocabulary_, dtype=np.float32).fit(
        train.question
    )
    export(
        ModelID.TFIDF,
        tfidf.transform(train.question),
        tfidf.transform(valid.question),
        tfidf.get_feature_names_out(),
        idf=tfidf.idf_,
    )
    w2v = Word2Vec(
        sentences=[tokens(q) for q in train.question],
        vector_size=64,
        window=4,
        min_count=2,
        sg=1,
        epochs=20,
        workers=1,
        seed=SEED,
        hashfxn=word_hash,
    )
    export(
        ModelID.W2V,
        embeddings(train.question, w2v.wv, 64),
        embeddings(valid.question, w2v.wv, 64),
        w2v.wv.index_to_key,
        vectors=w2v.wv.vectors,
    )

    navec = get_navec(navec_path)
    # Берём готовые векторы без дообучения. Для переноса достаточно слов из корпуса.
    known = sorted({w for q in data.question for w in tokens(q) if w in navec})
    export(
        ModelID.NAVEC,
        embeddings(train.question, navec, 300),
        embeddings(valid.question, navec, 300),
        known,
        vectors=np.stack([navec[w] for w in known]),
    )

    changed = train.sample(frac=0.5, random_state=SEED).index
    for name, methods in [
        (ModelID.TYPO, [typo]),
        (ModelID.REPHRASE, [rephrase]),
        (ModelID.BOTH, [rephrase, typo]),
    ]:
        questions = train.question.copy()
        for method in methods:
            questions.loc[changed] = questions.loc[changed].map(method)
        vectorizer = CountVectorizer(**params).fit(questions)
        export(
            name,
            vectorizer.transform(questions),
            vectorizer.transform(valid.question),
            vectorizer.get_feature_names_out(),
        )

    selected = max(scores, key=scores.get)
    results = {}
    for name in ModelID:
        model = Classifier(output / f"{name}.npz")
        results.update(aggregate(model, valid, f"{name}_validation"))
        if name in (ModelID.BOW, selected):
            results.update(aggregate(model, data[data.split == "test"], f"{name}_test"))
    np.savez_compressed(output / "evaluation.npz", **results)
    model_hash = hashlib.sha256("".join(checksums.values()).encode()).hexdigest()
    info = {
        "model_version": f"lr-{model_hash[:12]}",
        "evaluation_sha256": digest(output / "evaluation.npz"),
        "dataset_version": f"sberquad-{digest(data_path)[:12]}",
        "selected": selected,
        "seed": SEED,
        "split_sizes": data.split.value_counts().to_dict(),
        "sha256": checksums,
    }
    (output / "manifest.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print("Выбранная модель", selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Папка двух исходных CSV")
    parser.add_argument("--navec", type=Path, default=Path(".cache") / ARCHIVE)
    args = parser.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)
    # Не меняем рабочие артефакты, пока все семь вариантов не прошли проверку.
    with tempfile.TemporaryDirectory(dir=ARTIFACTS.parent) as temp:
        staging = Path(temp)
        dataset = staging / "questions.csv"
        prepare(args.source_dir, dataset)
        train_models(args.navec, dataset, staging)
        for artifact in staging.glob("*.npz"):
            artifact.replace(ARTIFACTS / artifact.name)
        (staging / "manifest.json").replace(ARTIFACTS / "manifest.json")
