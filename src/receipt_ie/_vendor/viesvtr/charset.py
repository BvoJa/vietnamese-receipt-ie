"""Vietnamese charset and the base/modifier/tone factorisation.

The primary charset is VietOCR's 229 characters verbatim, so the new model and
the deployed vgg_transformer share an output space and their errors can be
compared character for character. `vocab_check.txt` in the dataset confirms 0
out-of-vocabulary occurrences against it.

The factorisation exists because a 229-way softmax treats e / ê / é / ế / ệ as
five unrelated classes when they share a stem and almost all of their pixels.
Splitting every character into (base letter, vowel modifier, tone) lets one
trunk learn the shared part once. The auxiliary heads are dropped at inference,
so they cost nothing at serving time.
"""
import unicodedata

VIETOCR_VOCAB = (
    "aAàÀảẢãÃáÁạẠăĂằẰẳẲẵẴắẮặẶâÂầẦẩẨẫẪấẤậẬbBcCdDđĐeEèÈẻẺẽẼéÉẹẸêÊềỀểỂễỄếẾệỆ"
    "fFgGhHiIìÌỉỈĩĨíÍịỊjJkKlLmMnNoOòÒỏỎõÕóÓọỌôÔồỒổỔỗỖốỐộỘơƠờỜởỞỡỠớỚợỢpPqQrR"
    "sStTuUùÙủỦũŨúÚụỤưƯừỪửỬữỮứỨựỰvVwWxXyYỳỲỷỶỹỸýÝỵỴzZ0123456789"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
)

# Combining marks, by role. Vietnamese stacks at most one of each on a vowel.
TONE_MARKS = {
    "̀": "grave",   # à
    "̉": "hook",    # ả
    "̃": "tilde",   # ã
    "́": "acute",   # á
    "̣": "dot",     # ạ
}
MOD_MARKS = {
    "̆": "breve",       # ă
    "̂": "circumflex",  # â ê ô
    "̛": "horn",        # ơ ư
}

TONES = ["none", "grave", "hook", "tilde", "acute", "dot"]
MODS = ["none", "breve", "circumflex", "horn", "stroke"]  # stroke = đ


def decompose(ch):
    """char -> (base_char, modifier_name, tone_name)."""
    if ch in ("đ", "Đ"):
        return ("d" if ch == "đ" else "D", "stroke", "none")
    nfd = unicodedata.normalize("NFD", ch)
    base, mod, tone = "", "none", "none"
    for c in nfd:
        if c in TONE_MARKS:
            tone = TONE_MARKS[c]
        elif c in MOD_MARKS:
            mod = MOD_MARKS[c]
        else:
            base += c
    return (base if base else ch, mod, tone)


class Charset:
    """CTC label space: index 0 is the blank, real classes start at 1."""

    BLANK = 0

    def __init__(self, chars=VIETOCR_VOCAB):
        self.chars = list(chars)
        assert len(set(self.chars)) == len(self.chars), "duplicate character in vocab"
        self.c2i = {c: i + 1 for i, c in enumerate(self.chars)}
        self.i2c = {i + 1: c for i, c in enumerate(self.chars)}

        # auxiliary label spaces, also CTC (blank at 0)
        bases = sorted({decompose(c)[0] for c in self.chars})
        self.bases = bases
        self.b2i = {b: i + 1 for i, b in enumerate(bases)}
        self.m2i = {m: i + 1 for i, m in enumerate(MODS)}
        self.t2i = {t: i + 1 for i, t in enumerate(TONES)}
        self._dec = {c: decompose(c) for c in self.chars}

    def __len__(self):
        return len(self.chars) + 1

    @property
    def n_base(self):
        return len(self.bases) + 1

    @property
    def n_diac(self):
        # modifier x tone as one joint head: 5 x 6 = 30 combinations + blank
        return len(MODS) * len(TONES) + 1

    def encode(self, text):
        return [self.c2i[c] for c in text if c in self.c2i]

    def encode_base(self, text):
        return [self.b2i[self._dec[c][0]] for c in text if c in self.c2i]

    def encode_diac(self, text):
        """Joint (modifier, tone) index, 1-based, blank at 0."""
        out = []
        for c in text:
            if c not in self.c2i:
                continue
            _, m, t = self._dec[c]
            out.append(MODS.index(m) * len(TONES) + TONES.index(t) + 1)
        return out

    def decode(self, ids):
        return "".join(self.i2c[i] for i in ids if i in self.i2c)

    def ctc_greedy(self, ids):
        """Collapse repeats, then drop blanks."""
        out, prev = [], -1
        for i in ids:
            if i != prev and i != self.BLANK:
                out.append(i)
            prev = i
        return out

    def oov(self, text):
        return [c for c in text if c not in self.c2i]
