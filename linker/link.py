"""Linker orchestrator.

Wires candidates() -> disambiguate() into one pass over the NER spans of
a document, producing one LinkResult per span.
"""

from linker.candidates import candidates
from linker.disambiguate import disambiguate
from linker.types import LinkResult


def _span_get(span, key, index):
    if isinstance(span, dict):
        return span[key]

    if hasattr(span, key):
        return getattr(span, key)

    return span[index]


def _type_label(candidate):
    if candidate is None:
        return None

    labels = candidate.get("labels", [])

    if not labels:
        return None

    return labels[0]


def link(
    driver,
    doc_id: str,
    text: str,
    ner_spans: list[tuple[int, int, str, str]],
) -> list[LinkResult]:
    """Orchestrate the linker pipeline for one document."""

    predictions = []
    doc_resolved = []

    for span in ner_spans:
        start = _span_get(span, "start", 0)
        end = _span_get(span, "end", 1)
        surface = _span_get(span, "surface", 2)
        ner_label = _span_get(span, "ner_label", 3)

        cands = candidates(driver, surface)

        if not cands:
            result = LinkResult(
                doc_id=doc_id,
                start=start,
                end=end,
                surface=surface,
                predicted_node_id=None,
                predicted_type_label=None,
                reason="nil-no-candidates",
            )

        elif len(cands) == 1:
            result = LinkResult(
                doc_id=doc_id,
                start=start,
                end=end,
                surface=surface,
                predicted_node_id=cands[0]["id"],
                predicted_type_label=_type_label(cands[0]),
                reason="resolved-unique",
            )

        else:
            chosen, reason = disambiguate(
                driver,
                cands,
                ner_label,
                doc_resolved,
            )

            result = LinkResult(
                doc_id=doc_id,
                start=start,
                end=end,
                surface=surface,
                predicted_node_id=chosen["id"] if chosen else None,
                predicted_type_label=_type_label(chosen),
                reason=reason,
            )

        predictions.append(result)
        doc_resolved.append(result)

    return predictions