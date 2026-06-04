"""
Gold-protection validation and apply logic for corpus annotation changes.

Ensures proposed changes never overwrite gold-labeled interpretations.
Validates at proposal time AND at apply time (defense in depth).
"""
from __future__ import annotations

import json
import logging
from typing import Any

from models.corpus_review import CorpusChange
from models.linguistic import Analysis, Annotation, Interpretation, Stanza
from engine.annotation.metrics import ann_status

_log = logging.getLogger(__name__)


def _find_analysis(stanza: Stanza, start: int, end: int) -> Analysis | None:
    for a in (stanza.analyses or []):
        if a.start == start and a.end == end:
            return a
    return None


def validate_corpus_change(
    change: CorpusChange, utterance: Any,
) -> tuple[bool, str]:
    """Check whether *change* is safe to apply to *utterance*.

    Returns (ok, message).  If not ok, the message explains why.
    """
    payload = change.payload
    stanza = utterance.stanza
    if stanza is None:
        return False, "Utterance has no stanza"

    kind = change.change_kind

    if kind == "add_analysis":
        return True, "New analysis span — always valid"

    if kind == "add_interpretation":
        start = payload.get("analysis_start")
        end = payload.get("analysis_end")
        a = _find_analysis(stanza, start, end)
        if a is None:
            return False, f"No analysis at span [{start}:{end}]"
        return True, "Adding new interpretation — does not touch gold"

    if kind == "set_candidate":
        start = payload.get("analysis_start")
        end = payload.get("analysis_end")
        a = _find_analysis(stanza, start, end)
        if a is None:
            return False, f"No analysis at span [{start}:{end}]"
        morph = payload.get("morphologics", "")
        meaning = payload.get("meaning", "")
        for ann in (a.annotations or []):
            interp = ann.interpretation
            if interp.morphologics == morph and interp.meaning == meaning:
                if ann_status(ann) == "gold":
                    return False, (
                        "Target interpretation is gold-labeled — "
                        "cannot overwrite with candidate"
                    )
                return True, "Target interpretation is not gold — safe to mark candidate"
        return False, (
            f"Interpretation ({morph} / {meaning}) not found "
            f"in analysis [{start}:{end}]"
        )

    return False, f"Unknown change_kind: {kind}"


def _build_analysis_with_interpretations(
    surface: str, start: int, end: int,
    interp_dicts: list[dict],
) -> Analysis:
    """Build a new Analysis from payload interpretation dicts."""
    interps = []
    annotations = []
    for i, d in enumerate(interp_dicts):
        interp = Interpretation(
            morphologics=d["morphologics"],
            meaning=d["meaning"],
        )
        interps.append(interp)
        annotations.append(Annotation(
            interpretation=interp,
            index=i,
            labels={"candidate": 1},
        ))
    analysis = Analysis(
        surface=surface,
        start=start,
        end=end,
        interpretations=frozenset(interps),
    )
    analysis.__dict__["annotations"] = annotations
    return analysis


def apply_corpus_change(
    change: CorpusChange,
    corpus_store: Any,
    corpus_review_store: Any,
) -> tuple[bool, str]:
    """Apply a single accepted change to the corpus.

    Returns (ok, message).
    """
    utterance = corpus_store.get_utterance(change.utterance_id)
    if utterance is None:
        return False, f"Utterance {change.utterance_id} not found"

    stored_surface = (change.metadata or {}).get("surface_preview", "")
    if stored_surface and utterance.surface != stored_surface:
        return False, (
            "Utterance surface has changed since proposal — "
            "change is stale"
        )

    ok, msg = validate_corpus_change(change, utterance)
    if not ok:
        return False, f"Re-validation failed: {msg}"

    payload = change.payload
    stanza = utterance.stanza
    kind = change.change_kind

    if kind == "add_analysis":
        new_a = _build_analysis_with_interpretations(
            surface=stanza.surface,
            start=payload["start"],
            end=payload["end"],
            interp_dicts=payload.get("interpretations", []),
        )
        if stanza.analyses is None:
            stanza.analyses = []
        stanza.analyses.append(new_a)

    elif kind == "add_interpretation":
        start = payload["analysis_start"]
        end = payload["analysis_end"]
        a = _find_analysis(stanza, start, end)

        new_interp = Interpretation(
            morphologics=payload["morphologics"],
            meaning=payload["meaning"],
        )
        new_idx = len(a.annotations) if a.annotations else 0
        new_ann = Annotation(
            interpretation=new_interp,
            index=new_idx,
            labels={"candidate": 1},
        )
        new_interps = set(a.interpretations)
        new_interps.add(new_interp)
        a.__dict__["interpretations"] = frozenset(new_interps)
        anns = list(a.annotations or [])
        anns.append(new_ann)
        a.__dict__["annotations"] = anns

    elif kind == "set_candidate":
        start = payload["analysis_start"]
        end = payload["analysis_end"]
        a = _find_analysis(stanza, start, end)
        morph = payload["morphologics"]
        meaning = payload["meaning"]
        for ann in (a.annotations or []):
            interp = ann.interpretation
            if interp.morphologics == morph and interp.meaning == meaning:
                ann.set_label("candidate", 1)
                break

    success = corpus_store.update_utterance(change.utterance_id, utterance)
    if not success:
        return False, "Failed to persist utterance update"

    change.mark_applied()
    corpus_review_store.update_change(change)

    _log.info("Applied corpus change %s (kind=%s) to utterance %d",
              change.id, kind, change.utterance_id)
    return True, "Applied successfully"


def update_session_status(session_id: str, store: Any) -> str:
    """Recompute roll-up status for a session from its children."""
    changes = store.get_changes_by_session(session_id)
    if not changes:
        return "pending"

    statuses = {c.status for c in changes}
    if statuses == {"applied"}:
        new = "applied"
    elif statuses == {"rejected"}:
        new = "rejected"
    elif "applied" in statuses or "accepted" in statuses:
        new = "partially_applied"
    else:
        new = "pending"

    session = store.get_session(session_id)
    if session and session.status != new:
        session.status = new
        store.update_session(session)
    return new
