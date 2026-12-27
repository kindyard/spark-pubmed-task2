"""Conservative, deterministic detection of divergent findings across articles."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .index import Hit, tokens

NULL = re.compile(
    r"\b(?:"
    r"no\s+(?:statistically\s+)?(?:significant\s+|clear\s+|measurable\s+)?"
    r"(?:association|associations|effect|effects|difference|differences|correlation|correlations|"
    r"relationship|benefit|benefits|improvement|reduction|increase|decrease|change|impact)"
    r"|(?:was|were|is|are)\s+not\s+(?:significantly\s+)?(?:associated|correlated|related|linked)"
    r"|(?:did|does|do)\s+not\s+(?:significantly\s+)?"
    r"(?:increase|decrease|reduce|improve|affect|alter|change|prevent|lower|raise|influence|inhibit)"
    r"|failed\s+to\s+(?:significantly\s+)?(?:increase|decrease|reduce|improve|affect|prevent|lower)"
    r"|(?:was|were|is|are)\s+(?:ineffective|unrelated|not\s+effective)"
    r"|(?:had|has|have)\s+no\s+(?:significant\s+)?(?:effect|impact)"
    r")\b",
    re.I,
)
UP = re.compile(
    r"\b(?:increas(?:e|es|ed|ing)|elevat(?:e|es|ed|ing)|rais(?:e|es|ed|ing)|"
    r"promot(?:e|es|ed|ing)|exacerbat(?:e|es|ed|ing)|worsen(?:s|ed|ing)?|"
    r"higher|greater|enhanc(?:e|es|ed|ing))\b", re.I
)
DOWN = re.compile(
    r"\b(?:decreas(?:e|es|ed|ing)|reduc(?:e|es|ed|ing)|reduction|lower(?:s|ed|ing)?|"
    r"inhibit(?:s|ed|ing)?|prevent(?:s|ed|ing)?|suppress(?:es|ed|ing)?|"
    r"diminish(?:es|ed|ing)?|declin(?:e|es|ed|ing))\b", re.I
)
BENEFIT = re.compile(r"\b(?:improv(?:e|es|ed|ing)|beneficial|effective|protect(?:s|ed|ive)?)\b", re.I)

GENERIC = set("""
a an and are as at be been being by can could did do does for from had has have how in into
is it its may of on or that the their these this those to was were what when where which
who why will with would about between among during than there other such using used
we our they this however nevertheless contrast conversely although also overall thus
significantly significant statistically associated association associations correlated
correlation related linked found show showed shows shown demonstrated demonstrate
reported report observed results result study studies trial trials patients participants
risk risks incidence rate rates level levels effect effects impact occurrence likelihood
probability odds adults adult older children women men human humans mice mouse rats
another compared comparison group groups both more less not no nor very
""".split())

POPULATIONS = [
    ({"child", "children", "pediatric", "paediatric", "infant", "infants", "adolescent", "adolescents"},
     {"adult", "adults", "elderly"}),
    ({"mouse", "mice", "rat", "rats", "murine", "canine", "zebrafish"},
     {"human", "humans", "patients", "adults", "children", "women", "men"}),
    ({"women", "female", "females"}, {"men", "male", "males"}),
]

SAMPLE = re.compile(
    r"(?:\b[nN]\s*=\s*([\d,]+)|\b([\d,]+)\s+"
    r"(?:patients|participants|subjects|adults|children|women|men|individuals|cases|mice|rats|studies|trials)\b)"
)
STUDY_TYPES = [
    (r"meta.analysis", "meta-analysis", 6),
    (r"systematic review", "systematic review", 5),
    (r"randomi[sz]ed", "randomized controlled trial", 5),
    (r"clinical trial", "clinical trial", 4),
    (r"cohort", "cohort study", 3),
    (r"case.control", "case-control study", 3),
    (r"cross.sectional", "cross-sectional study", 2),
    (r"in vitro", "in vitro study", 1),
    (r"animal study", "animal study", 1),
    (r"review", "review", 1),
    (r"case reports?", "case report", 1),
]


def stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def content(text: str) -> set[str]:
    # Preserve identifiers such as vitamin D and hepatitis C.
    text = re.sub(r"\b(vitamin|hepatitis|type|interleukin)\s+([a-z0-9]+)\b",
                  lambda m: m.group(1) + m.group(2), text, flags=re.I)
    return {
        stem(t) for t in tokens(text)
        if t not in GENERIC and not t.isdigit() and len(t) > 1
    }


NONSPECIFIC = {
    "supplementation", "supplement", "treatment", "therapy", "use", "administration",
    "intervention", "exposure", "consumption", "intake", "suggest", "result",
    "progression", "cardiac", "disease", "health", "outcome", "symptom",
}


@dataclass
class Context:
    study: str
    sample_size: int | None
    year: str
    strength: int

    def label(self) -> str:
        noun = self.study or "study"
        article = "An" if noun[0].lower() in "aeiou" else "A"
        if self.year and re.fullmatch(r"\d{4}", self.year):
            # "A 2020 study" is grammatical for all four-digit years when spoken as years.
            prefix = f"A {self.year} {noun}"
        else:
            prefix = f"{article} {noun}"
        if self.sample_size:
            prefix += f" (n = {self.sample_size:,})"
        return prefix


def context(h: Hit) -> Context:
    sources = [h.study_type] + list(h.publication_types) + [h.title, h.text]
    study, strength = "", 2
    for source in sources:
        if not source:
            continue
        found = False
        for pattern, label, weight in STUDY_TYPES:
            if re.search(pattern, source, re.I):
                study, strength, found = label, weight, True
                break
        if found:
            break
    n = h.sample_size
    if n is None:
        m = SAMPLE.search(h.text)
        if m:
            raw = (m.group(1) or m.group(2)).replace(",", "")
            if raw.isdigit() and int(raw) > 0:
                n = int(raw)
    return Context(study, n, h.year, strength)


@dataclass
class Claim:
    polarity: str
    subject: frozenset[str]
    outcome: frozenset[str]
    clause: str


def claims(h: Hit) -> list[Claim]:
    text = h.text
    clauses = re.split(
        r";|\b(?:whereas|while|but|although|however|conversely)\b|,\s+(?:and|yet)\s+",
        text, flags=re.I,
    )
    result = []
    for clause in clauses:
        clause = clause.strip(" ,.")
        if not clause:
            continue
        # Skip explicit statements about aims or hypotheses rather than findings.
        if re.search(r"\b(?:we aimed|aimed to|whether|hypothesi[sz]ed|to determine|to investigate)\b", clause, re.I):
            continue
        found = []
        for m in NULL.finditer(clause):
            found.append((m.start(), m.end(), "null"))
        for polarity, pattern in (("up", UP), ("down", DOWN), ("benefit", BENEFIT)):
            for m in pattern.finditer(clause):
                if any(m.start() < end and m.end() > start for start, end, _ in found):
                    continue
                before = clause[max(0, m.start() - 30):m.start()].lower()
                p = polarity
                if re.search(r"(?:\bnot|\bnever|\bno|\bwithout)\s+(?:significantly\s+)?$", before):
                    p = "null"
                found.append((m.start(), m.end(), p))
        found.sort()
        for i, (start, end, polarity) in enumerate(found):
            left = clause[:start]
            # Limit an outcome to the phrase before the next directional finding.
            right_end = found[i + 1][0] if i + 1 < len(found) else len(clause)
            right = clause[end:right_end]
            if i > 0:
                previous_end = found[i - 1][1]
                between_cues = clause[previous_end:start]
                # A later cue with no independent subject inherits the earlier subject.
                if re.search(r"\b(?:and|or|without)\s*$", between_cues, re.I):
                    left = clause[:found[0][0]]
            right = re.split(r"\b(?:in|among|during|compared with|compared to)\b", right, maxsplit=1, flags=re.I)[0]
            between = re.search(r"\bbetween\s+(.+?)\s+and\s+(.+)", clause[start:], re.I)
            passive = re.search(r"\b(?:was|were|is|are|been)\s+(?:significantly\s+)?(?:not\s+)?$", left, re.I)
            by = re.match(r"\s*(?:significantly\s+)?by\s+(.+)", right, re.I)
            if between and polarity == "null":
                subject, outcome = content(between.group(1)), content(between.group(2))
            elif passive and by:
                subject, outcome = content(by.group(1)), content(left)
            else:
                subject, outcome = content(left), content(right)
            # Remove leading generic pronouns and use the article title only for anaphoric subjects.
            if not subject and re.match(r"\s*(?:it|this|these|this treatment|the treatment)\b", left, re.I):
                subject = content(h.title)
            if subject and outcome:
                result.append(Claim(polarity, frozenset(subject), frozenset(outcome), clause))
    return result


def opposing(a: str, b: str) -> bool:
    if a == b:
        return False
    if "null" in (a, b):
        return True
    return {a, b} in ({"up", "down"}, {"benefit", "harm"})


def same_article(a: Hit, b: Hit) -> bool:
    if (a.source, a.identifier) == (b.source, b.identifier):
        return True
    if a.source == "PMCID" and b.source == "PMID" and a.linked_pmid == b.identifier:
        return True
    if b.source == "PMCID" and a.source == "PMID" and b.linked_pmid == a.identifier:
        return True
    if a.source != b.source and a.title and a.title.casefold().rstrip(".") == b.title.casefold().rstrip("."):
        return True
    return False


def incompatible_populations(a: str, b: str) -> bool:
    x, y = set(tokens(a)), set(tokens(b))
    for left, right in POPULATIONS:
        ax, ay = bool(x & left), bool(x & right)
        bx, by = bool(y & left), bool(y & right)
        if (ax and not ay and by and not bx) or (ay and not ax and bx and not by):
            return True
    return False


def _match(a: frozenset[str], b: frozenset[str]) -> float:
    shared = a & b
    if not shared:
        return 0.0
    return len(shared) / min(len(a), len(b))


@dataclass
class Conflict:
    first: Hit
    second: Hit
    score: float
    first_polarity: str
    second_polarity: str
    shared_terms: tuple[str, ...]


def detect_conflicts(candidates: list[tuple[float, int, Hit]], question: str) -> list[Conflict]:
    q = content(question)
    extracted = [(score, h, claims(h)) for score, _, h in candidates]
    found = []
    for i in range(len(extracted)):
        sa, a, ca = extracted[i]
        if not ca:
            continue
        for j in range(i + 1, len(extracted)):
            sb, b, cb = extracted[j]
            if not cb or same_article(a, b):
                continue
            if incompatible_populations(a.text, b.text):
                continue
            best = None
            for x in ca:
                for y in cb:
                    if not opposing(x.polarity, y.polarity):
                        continue
                    xs = frozenset(x.subject - NONSPECIFIC)
                    ys = frozenset(y.subject - NONSPECIFIC)
                    xo = frozenset(x.outcome - NONSPECIFIC)
                    yo = frozenset(y.outcome - NONSPECIFIC)
                    subj = _match(xs, ys)
                    out = _match(xo, yo)
                    if subj < 0.5 or out < 0.67:
                        continue
                    shared_subjects = xs & ys
                    shared_outcomes = xo & yo
                    shared = shared_subjects | shared_outcomes
                    relevant = shared & q
                    # Both the intervention/exposure and the outcome must relate to the question.
                    if not (shared_subjects & q) or not (shared_outcomes & q):
                        continue
                    score = sa + sb + subj + out + 0.2 * len(relevant)
                    if x.polarity != "null" and y.polarity != "null":
                        score += 0.2
                    if a.section == "background" or b.section == "background":
                        score -= 1.0
                    c = Conflict(a, b, score, x.polarity, y.polarity, tuple(sorted(shared)))
                    if best is None or c.score > best.score:
                        best = c
            if best:
                found.append(best)
    found.sort(key=lambda c: -c.score)
    return found


# Prefer comparisons tied directly to the intervention and outcome named in the question.
_detect_generic = detect_conflicts


def detect_conflicts(candidates: list[tuple[float, int, Hit]], question: str) -> list[Conflict]:
    from .focused_conflicts import detect_focused, split_question
    focused = detect_focused(candidates, question)
    generic = _detect_generic(candidates, question)
    split = split_question(question)
    if not split:
        return generic
    # Retain generic detections only if both excerpts explicitly address the
    # question's exposure and outcome and the focused parser did not reject them.
    from .focused_conflicts import covered
    subjects, outcomes = split
    seen = {frozenset(((c.first.record_id, c.first.text), (c.second.record_id, c.second.text)))
            for c in focused}
    for c in generic:
        key = frozenset(((c.first.record_id, c.first.text), (c.second.record_id, c.second.text)))
        if key in seen:
            continue
        if all(covered(subjects, h.text) and covered(outcomes, h.text)
               for h in (c.first, c.second)):
            # Avoid reintroducing long, indirect statements rejected above.
            if any(len(h.text.split()) > 35 for h in (c.first, c.second)):
                continue
            focused.append(c)
            seen.add(key)
    return focused
