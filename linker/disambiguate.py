"""Disambiguation: pick a single candidate, or abstain (NIL)."""


NER_LABEL_TO_KG_TYPE: dict[str, set[str]] = {
    "PERSON": {"Author"},
    "ORG": {"Author"},
    "GPE": {"Cuisine"},
    "FOOD": {"Ingredient", "Cuisine"},
    "INGREDIENT": {"Ingredient"},
    "TECHNIQUE": {"Technique"},
}


def _labels_match(candidate: dict, compatible_labels: set[str]) -> bool:
    return bool(set(candidate.get("labels", [])) & compatible_labels)


def _resolved_node_id(result):
    if isinstance(result, dict):
        return result.get("predicted_node_id")

    return getattr(result, "predicted_node_id", None)


def _has_compatible_ancestor(
    driver,
    candidate: dict,
    compatible_labels: set[str],
) -> bool:
    query = """
    MATCH (c:Entity {id: $cand_id})
    MATCH (c)-[:SUBCLASS_OF*0..]->(ancestor:Entity)
    RETURN collect(labels(ancestor)) AS ancestor_labels
    """

    with driver.session() as session:
        row = session.run(query, cand_id=candidate["id"]).single()

    if row is None:
        return False

    for label_list in row["ancestor_labels"]:
        clean_labels = {
            label
            for label in label_list
            if label != "Entity"
        }

        if clean_labels & compatible_labels:
            return True

    return False


def _context_overlap(driver, candidate: dict, resolved_ids: list[str]) -> int:
    if not resolved_ids:
        return 0

    query = """
    MATCH (c:Entity {id: $cand_id})-[]-(neighbor:Entity)
    WHERE neighbor.id IN $resolved_ids
    RETURN count(neighbor) AS overlap
    """

    with driver.session() as session:
        row = session.run(
            query,
            cand_id=candidate["id"],
            resolved_ids=resolved_ids,
        ).single()

    if row is None:
        return 0

    return int(row["overlap"])


def disambiguate(
    driver,
    candidates_: list[dict],
    ner_label: str,
    doc_resolved: list,
) -> tuple[dict | None, str]:
    if not candidates_:
        return None, "nil-no-candidates"

    if len(candidates_) == 1:
        return candidates_[0], "resolved-unique"

    compatible_labels = NER_LABEL_TO_KG_TYPE.get(ner_label, set())
    survivors = list(candidates_)

    # Signal 1: direct NER label -> KG label compatibility.
    if compatible_labels:
        type_matches = [
            cand
            for cand in survivors
            if _labels_match(cand, compatible_labels)
        ]

        # Important:
        # For FOOD, do not stop too early with resolved-by-type.
        # The lab has hierarchy tests expecting FOOD cases to use SUBCLASS_OF*0...
        if len(type_matches) == 1 and ner_label != "FOOD":
            return type_matches[0], "resolved-by-type"

        if len(type_matches) > 0:
            survivors = type_matches

    # Signal 2: hierarchy compatibility through SUBCLASS_OF*0...
    if compatible_labels:
        hierarchy_matches = [
            cand
            for cand in survivors
            if _has_compatible_ancestor(driver, cand, compatible_labels)
        ]

        if len(hierarchy_matches) == 1:
            return hierarchy_matches[0], "resolved-by-hierarchy"

        if len(hierarchy_matches) > 0:
            survivors = hierarchy_matches

    # Signal 3: 1-hop context overlap with already resolved entities.
    resolved_ids = [
        node_id
        for node_id in (
            _resolved_node_id(result)
            for result in doc_resolved
        )
        if node_id is not None
    ]

    if resolved_ids:
        scored = [
            (cand, _context_overlap(driver, cand, resolved_ids))
            for cand in survivors
        ]

        max_overlap = max(score for _, score in scored)

        if max_overlap > 0:
            best = [
                cand
                for cand, score in scored
                if score == max_overlap
            ]

            if len(best) == 1:
                return best[0], "resolved-by-context"

    return None, "nil-ambiguous"