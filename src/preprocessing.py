"""Arabic processing. Original article text is never overwritten."""
from __future__ import annotations
import html, re, unicodedata
from dataclasses import dataclass, asdict

# A deliberately small, inspectable list authored for this project; negation retained.
STOPWORDS = frozenset('في من على الى الي عن مع هذا هذه ذلك تلك هو هي هم هن كان كانت يكون تكون ان إن أن أو او ثم حيث الذي التي الذين ما ماذا هل قد لقد كل بعض بين عند بعد قبل خلال كما ايضا أيضا هناك هنا حتى حتي اذا إذا إذ اذ'.split())
DIACRITICS = re.compile(r'[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed]')
ARABIC_WORD = re.compile(r'[\u0621-\u063a\u0641-\u064a\u066e-\u066f\u0671-\u06d3]+')
TRANSLATION = str.maketrans({'أ':'ا','إ':'ا','آ':'ا','ٱ':'ا','ى':'ي','ة':'ه'})

@dataclass(frozen=True)
class PreprocessConfig:
    normalize: bool = True
    stopwords: bool = True
    stem: bool = True
    def to_dict(self): return asdict(self)

def clean(text: str, normalize: bool = True) -> str:
    text = unicodedata.normalize('NFKC', html.unescape(str(text)))
    text = re.sub(r'<[^>]*>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+', ' ', text)
    text = DIACRITICS.sub('', text).replace('ـ', '')
    if normalize: text = text.translate(TRANSLATION)
    # Numbers, Latin text and punctuation are excluded from lexical features.
    return ' '.join(ARABIC_WORD.findall(text))

def light_stem(token: str) -> str:
    """Conservative affix stripping, not root extraction; minimum remaining length 3."""
    if token.startswith('و') and len(token) >= 6: token = token[1:]
    for prefix in ('بال','كال','فال','لل','ال'):
        if token.startswith(prefix) and len(token)-len(prefix) >= 3:
            token = token[len(prefix):]; break
    for suffix in ('يات','يون','يين','ات','ون','ين','ها','هم','كم','نا'):
        if token.endswith(suffix) and len(token)-len(suffix) >= 3:
            token = token[:-len(suffix)]; break
    return token

def tokenize(text: str, config: PreprocessConfig = PreprocessConfig()) -> list[str]:
    words = clean(text, config.normalize).split()
    stops = {clean(w, config.normalize) for w in STOPWORDS} if config.stopwords else set()
    words = [w for w in words if len(w) > 1 and w not in stops]
    return [light_stem(w) for w in words] if config.stem else words

def preprocess(text: str, config: PreprocessConfig = PreprocessConfig()) -> str:
    return ' '.join(tokenize(text, config))

def split_sentences(text: str) -> list[str]:
    """Arabic question marks, punctuation and line breaks; preserves surface wording."""
    text = re.sub(r'<[^>]*>', ' ', html.unescape(str(text)))
    return [s.strip() for s in re.split(r'(?<=[.!?؟؛])\s+|[\r\n]+', text) if s.strip()]
