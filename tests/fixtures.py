"""Synthetic public fixtures; no supplied challenge data."""


def sample_records():
    import copy
    first_record = _record()
    second_record = copy.deepcopy(first_record)
    second_record["metadata"]["info_need_id"] = "q2"
    return [first_record, second_record]


def _record():
    first = "Vitamin D supplementation reduced fractures in older adults."
    second = "Vitamin D supplementation showed no significant effect on fractures in older adults."
    return {
        "metadata": {
            "team_id": "test", "submission_id": "test", "info_need_id": "q1",
            "info_need": "How does vitamin D supplementation affect fractures?",
        },
        "response_str": (
            f'{first[:-1]} [1]. {second[:-1]} [2].\nReferences\n'
            f'[1] PMID: 101. Abstract excerpt: "{first}"\n'
            f'[2] PMID: 102. Abstract excerpt: "{second}"'
        ),
        "sentences": [
            {"sentence1": {"text": first, "supported_citations": ["1"]}},
            {"sentence2": {"text": second, "supported_citations": ["2"]}},
        ],
        "references": [
            {"reference_id": "1", "record_id": "PMID: 101", "ref_excerpt": first},
            {"reference_id": "2", "record_id": "PMID: 102", "ref_excerpt": second},
        ],
    }
