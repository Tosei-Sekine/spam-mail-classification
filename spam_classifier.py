"""スパムメール分類モデル

SIGNATE Competition のスパムメール分類データを対象に、
TF-IDF（N-gram 1〜3）＋ LinearSVC でスパム / 正常メールを分類する。

実行環境: Google Colaboratory 想定（パスは適宜変更してください）
"""

import re
import glob
import warnings

import numpy as np
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, accuracy_score, f1_score

warnings.simplefilter("ignore")
nltk.download("stopwords")

# データのパス（環境に合わせて変更）
BASE_DIR = "/content/drive/MyDrive/Colab Notebooks/signate"


def load_data():
    """学習データ・テストデータを読み込む。"""
    train = pd.read_csv(f"{BASE_DIR}/train_master.csv", sep=None, engine="python")

    # 学習用テキスト
    text_train = []
    for file_name in np.sort(glob.glob(f"{BASE_DIR}/train2/train_*.txt")):
        with open(file_name) as f:
            text_train.append(f.read())
    train["text"] = text_train

    # テスト用テキスト
    text_test = []
    for file_name in sorted(glob.glob(f"{BASE_DIR}/test/test2/test_*.txt")):
        with open(file_name) as f:
            text_test.append(f.read())
    test = pd.DataFrame(
        index=[f"test_{str(x).zfill(4)}.txt" for x in range(len(text_test))],
        data={"text": text_test},
    )
    return train, test


# 前処理: 小文字化・英字以外の除去・ストップワード除去・ステミング
_stop_words = set(stopwords.words("english"))
_stemmer = PorterStemmer()


def remove_stopwords(text):
    words = []
    for word in text.split():
        word = re.sub("[^a-zA-Z]+", "", word).lower()  # 英字以外を除去
        if word and word not in _stop_words:
            words.append(_stemmer.stem(word))
    return " ".join(words)


def preprocess(train, test):
    for df in (train, test):
        df["text"] = df["text"].str.lower()
        df["text_remove"] = df["text"].apply(remove_stopwords)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def build_model():
    """TF-IDF（N-gram 1〜3）＋ LinearSVC のパイプライン。"""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 3),   # 単語の組み合わせを考慮
                    min_df=3,             # 低頻度ノイズを除去
                    max_df=0.9,           # 高頻度の汎用語を抑制
                    sublinear_tf=True,
                ),
            ),
            ("svc", LinearSVC()),
        ]
    )


def main():
    train, test = load_data()
    train, test = preprocess(train, test)

    X_train, X_valid, y_train, y_valid = train_test_split(
        train["text_remove"],
        train["label"],
        test_size=0.20,
        random_state=82,
        stratify=train["label"],
    )

    model = build_model()
    model.fit(X_train, y_train)

    # 検証
    valid_pred = model.predict(X_valid)
    print("Accuracy:", accuracy_score(y_valid, valid_pred))
    print("F1:", f1_score(y_valid, valid_pred))
    print(classification_report(y_valid, valid_pred))

    # 予測・提出ファイル作成
    test_pred = model.predict(test["text_remove"])
    submit = pd.read_csv(f"{BASE_DIR}/sample_submit.csv", header=None)
    submit[1] = test_pred
    submit.to_csv("submission.csv", header=None, index=False)
    print("submission.csv を出力しました。")


if __name__ == "__main__":
    main()
