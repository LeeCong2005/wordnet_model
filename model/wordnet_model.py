import nltk
nltk.download('wordnet', quiet=True)

from nltk.corpus import wordnet as wn
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# =========================
# FEATURE EXTRACTION
# =========================

def get_word_vector(word):
    synsets = wn.synsets(word)
    if not synsets:
        return None

    synonym_count = 0
    antonym_count = 0
    definition_len = 0
    hyponym_count = 0
    hypernym_count = 0

    for syn in synsets:
        definition_len += len(syn.definition())
        hyponym_count += len(syn.hyponyms())
        hypernym_count += len(syn.hypernyms())

        for lemma in syn.lemmas():
            synonym_count += 1
            if lemma.antonyms():
                antonym_count += 1

    return np.array([
        synonym_count,
        antonym_count,
        definition_len,
        hyponym_count,
        hypernym_count
    ], dtype=float)


def wu_palmer_similarity(word1, word2):
    """
    Tính Wu-Palmer similarity giữa 2 từ dựa trên WordNet taxonomy.
    Trả về giá trị từ 0.0 đến 1.0.
    Từ đồng nghĩa → gần 1.0, trái nghĩa → gần 0.0
    """
    synsets1 = wn.synsets(word1)
    synsets2 = wn.synsets(word2)

    if not synsets1 or not synsets2:
        return 0.0

    max_sim = 0.0
    for s1 in synsets1[:3]:  # chỉ lấy top 3 synset phổ biến nhất
        for s2 in synsets2[:3]:
            try:
                sim = s1.wup_similarity(s2)
                if sim is not None and sim > max_sim:
                    max_sim = sim
            except Exception:
                pass

    return max_sim


def has_direct_antonym(word1, word2):
    """Kiểm tra word2 có phải antonym trực tiếp của word1 trong WordNet không."""
    for syn in wn.synsets(word1):
        for lemma in syn.lemmas():
            for ant in lemma.antonyms():
                if ant.name().lower() == word2.lower():
                    return 1
    return 0


def path_similarity(word1, word2):
    """Path similarity trong WordNet graph."""
    synsets1 = wn.synsets(word1)
    synsets2 = wn.synsets(word2)

    if not synsets1 or not synsets2:
        return 0.0

    max_sim = 0.0
    for s1 in synsets1[:3]:
        for s2 in synsets2[:3]:
            try:
                sim = s1.path_similarity(s2)
                if sim is not None and sim > max_sim:
                    max_sim = sim
            except Exception:
                pass

    return max_sim


def build_feature(word1, word2):
    """
    Tạo feature vector cho cặp từ.
    Kết hợp: semantic similarity + antonym check + vector distance
    """
    v1 = get_word_vector(word1)
    v2 = get_word_vector(word2)

    if v1 is None or v2 is None:
        return None

    wup_sim   = wu_palmer_similarity(word1, word2)
    path_sim  = path_similarity(word1, word2)
    is_antonym = has_direct_antonym(word1, word2) or has_direct_antonym(word2, word1)
    vec_dist  = np.abs(v1 - v2)  # [5 features]

    feature = np.concatenate([
        [wup_sim],      # Wu-Palmer similarity (key feature!)
        [path_sim],     # Path similarity
        [is_antonym],   # Antonym trực tiếp
        vec_dist        # Khoảng cách vector đặc trưng
    ])

    return feature


# =========================
# DATASET TRAIN
# =========================

TRAIN_DATA = [
    # Đồng nghĩa (label=1)
    ("happy",   "joyful",    1),
    ("good",    "excellent", 1),
    ("big",     "large",     1),
    ("small",   "tiny",      1),
    ("fast",    "quick",     1),
    ("sad",     "unhappy",   1),
    ("smart",   "clever",    1),
    ("begin",   "start",     1),
    ("end",     "finish",    1),
    ("angry",   "furious",   1),

    # Trái nghĩa (label=0)
    ("happy",   "sad",       0),
    ("good",    "bad",       0),
    ("big",     "small",     0),
    ("hot",     "cold",      0),
    ("love",    "hate",      0),
    ("up",      "down",      0),
    ("fast",    "slow",      0),
    ("light",   "dark",      0),
    ("strong",  "weak",      0),
    ("old",     "young",     0),
]

# =========================
# BUILD & TRAIN
# =========================

X = []
y = []

for w1, w2, label in TRAIN_DATA:
    feat = build_feature(w1, w2)
    if feat is not None:
        X.append(feat)
        y.append(label)

X = np.array(X)
y = np.array(y)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = KNeighborsClassifier(n_neighbors=3, weights='distance', metric='euclidean')
model.fit(X_scaled, y)

# =========================
# PREDICT API
# =========================

def predict_words(word1, word2):
    feat = build_feature(word1, word2)

    if feat is None:
        w1_syns = wn.synsets(word1)
        w2_syns = wn.synsets(word2)
        if not w1_syns:
            return {"error": f"Không tìm thấy từ '{word1}' trong WordNet"}
        if not w2_syns:
            return {"error": f"Không tìm thấy từ '{word2}' trong WordNet"}
        return {"error": "Không thể tạo feature cho cặp từ này"}

    feat_scaled = scaler.transform(feat.reshape(1, -1))

    prediction  = model.predict(feat_scaled)[0]
    probability = model.predict_proba(feat_scaled)[0]

    wup_sim    = wu_palmer_similarity(word1, word2)
    is_antonym = has_direct_antonym(word1, word2) or has_direct_antonym(word2, word1)

    return {
        "prediction":  int(prediction),
        "probability": probability.tolist(),
        "wup_similarity": round(wup_sim, 3),
        "is_direct_antonym": bool(is_antonym),
    }