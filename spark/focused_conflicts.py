"""Question-focused comparison of findings, using normalized biomedical synonyms."""
from __future__ import annotations

import re

from .relevance import Concept, extract, matches

RELATIONS = [
    r"\b(?:effects?|impacts?|influence|role)\s+of\s+(.+?)\s+(?:on|in)\s+(.+)",
    r"\b(?:association|relationship|correlation)\s+between\s+(.+?)\s+and\s+(.+)",
    r"^(?:does|do|did|can|could|will|would)?\s*(.+?)\s+(?:is|are|was|were)?\s*"
    r"(?:associated|correlated|related|linked)\s+(?:with|to)\s+(.+)",
    r"^(?:how\s+)?(?:does|do|did|is|are)?\s*(.+?)\s+"
    r"(?:affects?|affect|reduces?|reduce|increases?|increase|decreases?|decrease|"
    r"improves?|improve|prevents?|prevent|causes?|cause|alters?|alter|changes?|change)\s+(.+)",
]

NULL = re.compile(
    r"\b(?:no\s+(?:statistically\s+)?(?:significant\s+|clear\s+)?"
    r"(?:association|effect|effects|difference|differences|correlation|benefit|impact|reduction|increase)"
    r"|(?:was|were|is|are)\s+not\s+(?:significantly\s+)?(?:associated|correlated|related|linked)"
    r"|(?:did|does|do)\s+not\s+(?:significantly\s+)?"
    r"(?:increase|decrease|reduce|improve|affect|alter|change|prevent|lower|raise|inhibit)"
    r"|failed\s+to\s+(?:\w+\s+)?(?:increase|decrease|reduce|improve|affect|prevent|inhibit)"
    r"|had\s+no\s+(?:significant\s+)?effect)\b", re.I
)
UP = re.compile(
    r"\b(?:increas\w*|elevat\w*|rais\w*|promot\w*|exacerbat\w*|worsen\w*|"
    r"higher|highest|greater|enhanc\w*|activat\w*|stimulat\w*)\b", re.I
)
DOWN = re.compile(
    r"\b(?:decreas\w*|reduc\w*|lower\w*|inhibit\w*|prevent\w*|suppress\w*|"
    r"diminish\w*|declin\w*)\b", re.I
)
ASSOC = re.compile(r"\b(?:associated|correlated|linked|related)\s+(?:with|to)\b", re.I)
SKIP = re.compile(
    r"\b(?:aims? to|aimed to|whether|hypothesi[sz]ed|to determine|to investigate|"
    r"further studies|future studies|clinicians perceive)\b", re.I
)


def split_question(question: str):
    text = question.strip().rstrip("?.!")
    for pattern in RELATIONS:
        m = re.search(pattern, text, re.I)
        if not m:
            continue
        left, right = m.group(1), m.group(2)
        # Population restrictions are checked by retrieval; keep the main outcome.
        right = re.split(r"\s+(?:in|among)\s+", right, maxsplit=1, flags=re.I)[0]
        subjects = tuple(c for c in extract(left) if c.importance >= 1)
        outcomes = tuple(c for c in extract(right) if c.importance >= 1)
        if subjects and outcomes:
            return subjects, outcomes
    return None


def covered(concepts: tuple[Concept, ...], text: str, minimum: float = 0.67) -> bool:
    if not concepts:
        return False
    return sum(matches(c, text) for c in concepts) / len(concepts) >= minimum


def occurrences(concepts: tuple[Concept, ...], text: str) -> list[tuple[int, int]]:
    result = []
    for c in concepts:
        for v in c.variants:
            parts = re.findall(r"[a-z0-9]+", v.lower())
            if not parts:
                continue
            # Match inflections through the same normalization used for retrieval.
            tokens = list(re.finditer(r"[A-Za-z0-9]+", text))
            n = len(parts)
            for i in range(len(tokens) - n + 1):
                start, end = tokens[i].start(), tokens[i + n - 1].end()
                if matches(Concept(c.key, (v,)), text[start:end]):
                    result.append((start, end))
    return sorted(set(result))


def focused_claims(h, subjects, outcomes, association_question=False):
    result = []
    clauses = re.split(r";|\b(?:whereas|while|but|although|however|conversely)\b", h.text, flags=re.I)
    for clause in clauses:
        if not clause.strip() or SKIP.search(clause):
            continue
        subj = occurrences(subjects, clause)
        out = occurrences(outcomes, clause)
        if not subj or not covered(subjects, clause):
            continue
        outcome_in_clause = bool(out) and covered(outcomes, clause)
        nulls = list(NULL.finditer(clause))

        # A null finding may omit an outcome that is explicit in the article title.
        if not outcome_in_clause:
            if nulls and covered(outcomes, h.title):
                tail = clause[nulls[0].end():]
                # Only allow this when the null statement does not name another outcome.
                if re.fullmatch(
                    r"\s*(?:or\s+was\s+somewhat\s+\w+\s*)?"
                    r"(?:(?:with|under|after|in)\b.*)?[. ]*", tail, re.I
                ):
                    result.append("null")
            continue

        # Prefer an outcome occurring after the subject.
        forward = [(s, o) for s in subj for o in out if o[0] >= s[1]]
        if forward:
            s, o = min(forward, key=lambda pair: pair[1][0] - pair[0][1])
            between = clause[s[1]:o[0]]
            before = clause[:s[0]]
            # Long intervening lists usually mean the exposure is not the cause
            # of the reported outcome.
            if len(between.split()) > 14 or between.count(",") >= 3:
                continue
            if re.search(r"\b(?:including|with|without|during)\s*$", before, re.I):
                # "patients with obesity ... associated with" can still be valid,
                # but a list of conditions is not a direct exposure claim.
                if re.search(r"\b(?:including|without|during)\s*$", before, re.I) or "," in between:
                    continue
            # Hyphenated modifiers describe another entity, e.g. histamine-stimulated.
            between = re.sub(r"\b[A-Za-z0-9]+-(?:stimulated|induced|activated|associated|related)\b",
                             " ", between, flags=re.I)
            # Exclude cases where another intervention is the grammatical subject.
            prefix = re.sub(
                r"^\s*(?:in|among)\b[^,]*,\s*", "", before, flags=re.I
            )
            if re.search(
                r"\b(?:by|via|through|using|including)\s*$", prefix, re.I
            ) and not re.search(r"\b(?:was|were)\b", between, re.I):
                continue
            if NULL.search(between):
                result.append("null")
                continue
            cues = []
            for polarity, pattern in (("up", UP), ("down", DOWN)):
                for m in pattern.finditer(between):
                    cues.append((m.start(), polarity, m.group()))
            if cues:
                cues.sort()
                # Remove exposure adjectives immediately preceding the subject? 
                # Directional words between subject and outcome describe the finding.
                polarity = cues[-1][1]
                # If the subject itself is preceded by a modifier, retain the relation.
                result.append(polarity)
                continue
            if association_question and ASSOC.search(between):
                # An association with a hazard ratio below 1 is not a positive association.
                after = clause[o[1]:]
                ratio = re.match(r"[^.]*?\(\s*(?:HR[: ]*)?(0?\.\d+|1(?:\.\d+)?|[2-9](?:\.\d+)?)", after)
                if ratio and float(ratio.group(1)) < 1:
                    result.append("down")
                else:
                    result.append("up")
                continue
        else:
            # Passive construction: outcome ... increased by subject.
            backward = [(o, s) for o in out for s in subj if s[0] >= o[1]]
            if backward:
                o, s = backward[0]
                between = clause[o[1]:s[0]]
                if re.search(r"\bby\b", between, re.I):
                    if NULL.search(between):
                        result.append("null")
                    elif UP.search(between):
                        result.append("up")
                    elif DOWN.search(between):
                        result.append("down")
    return list(dict.fromkeys(result))


def detect_focused(candidates, question):
    from .conflicts import Conflict, incompatible_populations, opposing, same_article

    split = split_question(question)
    if not split:
        return []
    subjects, outcomes = split
    association_question = bool(re.search(
        r"\b(?:associated|association|correlated|correlation|linked)\b", question, re.I
    ))
    extracted = []
    for score, _, h in candidates:
        ps = focused_claims(h, subjects, outcomes, association_question)
        # Ambiguous sentences reporting several directions are not used alone.
        if len(ps) == 1:
            extracted.append((score, h, ps[0]))
    found = []
    shared = tuple(sorted({c.key for c in subjects + outcomes}))
    for i, (sa, a, pa) in enumerate(extracted):
        for sb, b, pb in extracted[i + 1:]:
            if same_article(a, b) or not opposing(pa, pb):
                continue
            if incompatible_populations(a.text, b.text):
                continue
            score = sa + sb + 2.0
            if pa != "null" and pb != "null":
                score += 0.2
            if a.section == "background" or b.section == "background":
                score -= 1.0
            found.append(Conflict(a, b, score, pa, pb, shared))
    found.sort(key=lambda c: -c.score)
    return found
