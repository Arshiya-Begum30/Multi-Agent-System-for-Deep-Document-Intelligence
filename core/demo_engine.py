"""Document-grounded local heuristic engine used in Demo Mode (zero API key)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

from core.models import (
    ActionExtractionOutput,
    ActionItem,
    ChunkDigest,
    ConstraintItem,
    DecisionItem,
    DocumentChunk,
    RiskIssueItem,
    RiskIssuesOutput,
    SummaryOutput,
)

# Regex patterns tailored to transcripts, legal drafts, project briefs, and policies.
DECISION_CUES = re.compile(
    r"\b(decided|agreed|approved|confirmed|committed|resolved to|will adopt|will proceed|selected|chosen|ratified|must comply|shall\b|is required to|finalized)\b",
    re.IGNORECASE,
)
CONSTRAINT_CUES = re.compile(
    r"\b(budget|cap(?:ped)?|limit(?:ed)?|maximum|minimum|deadline|no later than|must not|cannot|prohibited|forbidden|shall not|gdpr|soc\s*2|hipaa|iso\s*27001|compliance|latency|sla|uptime|only|within \$|under \$|\$[\d,.]+[kKmMbB]?|zero-downtime|encryption|retention)\b",
    re.IGNORECASE,
)
ACTION_CUES = re.compile(
    r"\b(will\s+(?:draft|build|create|review|prepare|send|complete|deploy|migrate|update|finalize|audit|run|test|implement|schedule|confirm|share|deliver|configure|publish|conduct|verify|design|validate|establish|provide|submit|negotiate)|needs?\s+to|should\s+(?:draft|build|create|review|prepare|send|complete|deploy|migrate|update|finalize|audit|run|test|implement|schedule|confirm|share|deliver|configure|publish|conduct|verify|provide|submit)|must\s+(?:submit|complete|deliver|implement|audit|encrypt|notify|review|approve|provide|obtain|establish)|action\s*item|todo|assigned\s+to|responsible\s+for|owner:|by\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|monday|tuesday|wednesday|thursday|friday|end of|eod|eow|q[1-4]|next week|tomorrow))\b",
    re.IGNORECASE,
)
RISK_CUES = re.compile(
    r"\b(risk|concern|worry|worried|bottleneck|delay|slip|outage|breach|penalty|fine|liability|indemnif|exposure|single point of failure|untested|legacy|migration|downtime|overrun|shortfall|escalat|warning|vulnerability|failure|blocker|blocked|conflict|threat|non-compliance|revoke|suspend)\b",
    re.IGNORECASE,
)
QUESTION_CUES = re.compile(
    r"(\?|\b(open question|to be determined|tbd|tba|unclear|unconfirmed|unresolved|pending approval|pending review|needs clarification|still deciding|not yet decided|whether\b.*?\bor\b)\b)",
    re.IGNORECASE,
)
MISSING_DATA_CUES = re.compile(
    r"\b(tbd|tba|missing|not provided|placeholder|\[insert|\[tbd|unknown|not yet available|unquantified|no baseline|awaiting data|pending figures|unspecified|\[x\]|\[amount\]|\[date\])\b",
    re.IGNORECASE,
)
ASSUMPTION_CUES = re.compile(
    r"\b(assum(?:e|ed|ing|ption)|presum(?:e|ed|ing)|expected to remain|we expect|baseline assumes|provided that|contingent on|assuming|if no objections|likely\b|estimated at|rough estimate|approx(?:imately)?)\b",
    re.IGNORECASE,
)
DEADLINE_RE = re.compile(
    r"\b((?:by|before|no later than|on or before|due|until|target(?:ing)?)\s+(?:the\s+)?(?:(?:end of\s+)?(?:Q[1-4]\s*\d{4}|Q[1-4]|month|week|quarter|day|EOD|EOW|EOM)|(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:,?\s+\d{4})?|(?:Monday|Tuesday|Wednesday|Thursday|Friday)(?:\s+morning|\s+afternoon|\s+EOD)?|next\s+(?:Monday|Tuesday|Wednesday|Thursday|Friday|week|month|sprint|quarter)|tomorrow|\d{4}-\d{2}-\d{2}|\d+\s+(?:business\s+)?(?:days?|weeks?|hours?)))\b",
    re.IGNORECASE,
)
DEPENDS_RE = re.compile(
    r"\b(after|once|depends on|dependent on|blocked by|following|pending|upon completion of|contingent on|requires|waiting on|prerequisite)\b",
    re.IGNORECASE,
)
SPEAKER_LINE_RE = re.compile(r"^([A-Z][a-zA-Z .'-]{1,32})(?:\s*\([^)]{1,40}\))?:\s+(.+)$")
PERSON_NAME_RE = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:will|needs?\s+to|should|is\s+responsible\s+for|to\s+(?:lead|own|draft|review|build|deliver|finalize|prepare|send|schedule|coordinate|audit|handle))\b"
)
STOP_NAMES = {
    "The", "This", "That", "These", "Those", "Team", "We", "They", "All", "Each",
    "Client", "Vendor", "Company", "Section", "Clause", "Article", "Please", "Also",
    "However", "Next", "Before", "After", "Once", "Note", "Action", "Risk", "Owner",
    "Engineering", "Legal", "Security", "Finance", "Product", "Design", "Operations",
    "Marketing", "Sales", "Support", "Compliance", "Executive", "Leadership", "Users",
    "Customers", "Vendors", "Contractors", "Employees", "Stakeholders", "Management",
    "Department", "It", "There", "Here", "If", "When", "While", "Where", "In", "On",
}
ROLE_OWNERS = re.compile(
    r"\b(Security(?: Team| Lead)?|Legal(?: Counsel| Team)?|Finance(?: Team)?|Product(?: Lead| Team)?|Engineering(?: Lead| Team)?|DevOps|SRE|Data\s+Team|Compliance(?: Officer| Team)?|Privacy\s+Officer|DPO|CISO|CTO|CFO|VP\s+[A-Z][a-z]+|Project\s+Manager|IT\s+Team|HR|Vendor|Customer|Provider|Procurement|Operations|Design\s+Team|QA\s+Team)\b"
)


def _split_sentences(text: str) -> List[str]:
    lines = [ln.strip() for ln in text.replace("\r\n", "\n").split("\n") if ln.strip()]
    sentences: List[str] = []
    for ln in lines:
        if len(ln) <= 3:
            continue
        # Preserve bullet/speaker lines nicely
        cleaned = re.sub(r"^[-*•]\s+", "", ln)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", cleaned)
        for p in parts:
            p = p.strip()
            if len(p.split()) >= 5:
                sentences.append(p)
    return sentences


def _infer_doc_title_and_type(text: str, doc_name: str) -> Tuple[str, str]:
    first_lines = [ln.strip().lstrip("# ").strip() for ln in text.splitlines() if ln.strip()][:5]
    title = doc_name
    for ln in first_lines:
        if 4 <= len(ln) <= 95 and not ln.endswith(".") and not SPEAKER_LINE_RE.match(ln):
            title = ln
            break

    low = text.lower()
    speaker_hits = sum(1 for ln in text.splitlines() if SPEAKER_LINE_RE.match(ln.strip()))
    if speaker_hits >= 4 or "transcript" in low or "meeting minutes" in low:
        doc_type = "Meeting Transcript"
    elif any(k in low for k in ["agreement", "indemnif", "liability", "governing law", "effective date", "clause"]):
        doc_type = "Legal Draft / Contract"
    elif any(k in low for k in ["policy", "compliance", "prohibited", "data retention", "governance", "scope and applicability"]):
        doc_type = "Policy Document"
    elif any(k in low for k in ["project brief", "milestones", "deliverables", "objectives", "success metrics", "out of scope"]):
        doc_type = "Project Brief"
    else:
        doc_type = "Unstructured Document"
    return title, doc_type


def _extract_entities_from_text(text: str) -> List[str]:
    found: List[str] = []
    seen: Set[str] = set()
    for ln in text.splitlines():
        m = SPEAKER_LINE_RE.match(ln.strip())
        if m:
            name = m.group(1).strip()
            if name not in seen and name.split()[0] not in STOP_NAMES:
                seen.add(name)
                found.append(name)
    for m in PERSON_NAME_RE.finditer(text):
        name = m.group(1).strip()
        if name not in seen and name.split()[0] not in STOP_NAMES and len(name) > 2:
            seen.add(name)
            found.append(name)
    for m in ROLE_OWNERS.finditer(text):
        role = m.group(1).strip()
        if role.lower() not in {x.lower() for x in seen}:
            seen.add(role)
            found.append(role)
    return found[:18]


def _classify_constraint(sent: str) -> str:
    low = sent.lower()
    if any(k in low for k in ["$", "budget", "cost", "spend", "cap", "fee"]):
        return "Budget"
    if any(k in low for k in ["gdpr", "hipaa", "soc", "iso", "encrypt", "breach", "pii", "security", "access control"]):
        return "Security"
    if any(k in low for k in ["law", "contract", "indemnif", "liability", "clause", "jurisdiction", "compliance", "regulation"]):
        return "Legal"
    if any(k in low for k in ["deadline", "launch", "date", "quarter", "by ", "week", "day", "freeze"]):
        return "Timeline"
    if any(k in low for k in ["latency", "uptime", "sla", "api", "migration", "architecture", "cloud", "model", "zero-downtime"]):
        return "Technical"
    if any(k in low for k in ["headcount", "engineer", "team", "resource", "staff", "bandwidth"]):
        return "Resource"
    if any(k in low for k in ["out of scope", "only", "scope", "excluded"]):
        return "Scope"
    return "Operational"


def _is_heading_line(sent: str) -> bool:
    s = sent.strip()
    if len(s) <= 85 and not s.endswith((".", "!", "?")) and ":" not in s:
        alpha_words = [w for w in s.split() if w[0].isalpha()]
        if not alpha_words:
            return False
        if s.isupper():
            return True
        if len(alpha_words) <= 10 and sum(1 for w in alpha_words if w[0].isupper()) / len(alpha_words) >= 0.65:
            return True
    return False


def _is_negated_decision(sent: str) -> bool:
    return bool(
        re.search(
            r"\b(not\s+(?:yet\s+)?decided|has\s+not\s+decided|have\s+not\s+decided|open\s+question|whether\b|still\s+deciding|pending\s+decision|undecided)\b",
            sent,
            re.IGNORECASE,
        )
    )


def _shorten(text: str, max_len: int = 160) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    if len(t) <= max_len:
        return t
    return t[: max_len - 3].rsplit(" ", 1)[0] + "..."


def _dedupe_by_similarity(items: List[Tuple[str, int]], limit: int = 10) -> List[Tuple[str, List[int]]]:
    kept: List[Tuple[str, List[int], Set[str]]] = []
    for text, cid in items:
        tokens = set(re.findall(r"[a-z0-9]{4,}", text.lower()))
        if not tokens:
            continue
        merged = False
        for i, (existing, cids, etok) in enumerate(kept):
            overlap = len(tokens & etok) / max(1, min(len(tokens), len(etok)))
            if overlap >= 0.72:
                if cid not in cids:
                    cids.append(cid)
                kept[i] = (existing, cids, etok)
                merged = True
                break
        if not merged:
            kept.append((text, [cid], tokens))
    return [(t, sorted(cids)) for t, cids, _ in kept[:limit]]


def _extract_owner(sent: str, known_people: List[str]) -> Tuple[str, bool]:
    # Speaker self-assignment: "Maya Chen (PM): I will..."
    sm = SPEAKER_LINE_RE.match(sent)
    if sm:
        speaker = sm.group(1).strip()
        body = sm.group(2)
        if re.search(r"\b(i will|i'll|i can|i am going to|i'm going to|my team will)\b", body, re.IGNORECASE):
            return speaker, True
        sent = body

    pm = PERSON_NAME_RE.search(sent)
    if pm and pm.group(1).split()[0] not in STOP_NAMES:
        return pm.group(1).strip(), True

    rm = ROLE_OWNERS.search(sent)
    if rm:
        return rm.group(1).strip(), True

    for person in known_people:
        if person.lower() in sent.lower():
            return person, True

    return "Unassigned", False


def _extract_deadline(sent: str) -> Optional[str]:
    dm = DEADLINE_RE.search(sent)
    if dm:
        return dm.group(1).strip().rstrip(".,;")
    return None


def _build_title(sent: str) -> str:
    body = re.sub(r"^[A-Z][a-zA-Z .'-]{1,32}(?:\([^)]{1,40}\))?:\s+", "", sent)
    body = re.sub(r"^(?:action\s*item\s*[:\-]\s*|todo\s*[:\-]\s*|[-*•]\s*)", "", body, flags=re.IGNORECASE)
    words = body.split()
    if len(words) <= 10:
        return body.rstrip(".,;:")
    return " ".join(words[:10]).rstrip(".,;:") + "..."


def _compute_priority(sent: str, deadline: Optional[str]) -> str:
    low = sent.lower()
    if any(k in low for k in ["critical", "urgent", "blocker", "immediately", "asap", "must ", "security", "breach", "launch-blocking", "p0"]):
        return "Critical"
    if deadline or any(k in low for k in ["high", "compliance", "legal", "audit", "contract", "freeze", "required", "p1"]):
        return "High"
    if any(k in low for k in ["optional", "nice to have", "later", "eventually", "low", "p3"]):
        return "Low"
    return "Medium"


def demo_chunk_digest(chunk: DocumentChunk) -> ChunkDigest:
    sentences = _split_sentences(chunk.text)
    entities = _extract_entities_from_text(chunk.text)
    decisions = [_shorten(s, 140) for s in sentences if DECISION_CUES.search(s)][:3]
    constraints = [_shorten(s, 140) for s in sentences if CONSTRAINT_CUES.search(s)][:3]

    # Pick top 2 informative sentences for rolling digest.
    scored = []
    for s in sentences:
        score = 0
        if DECISION_CUES.search(s):
            score += 3
        if CONSTRAINT_CUES.search(s):
            score += 2
        if ACTION_CUES.search(s):
            score += 2
        if RISK_CUES.search(s):
            score += 1
        if 8 <= len(s.split()) <= 45:
            score += 1
        scored.append((score, s))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_sents = [s for _, s in scored[:2]] if scored else sentences[:2]
    digest_text = " ".join(_shorten(s, 170) for s in top_sents) or _shorten(chunk.text, 220)

    return ChunkDigest(
        chunk_id=chunk.chunk_id,
        section_hint=chunk.section_hint,
        word_count=chunk.word_count,
        summary=digest_text,
        key_entities=entities[:8],
        decisions_found=decisions,
        constraints_found=constraints,
    )


def demo_summarize(
    chunks: List[DocumentChunk],
    digests: List[ChunkDigest],
    full_text: str,
    doc_name: str,
) -> SummaryOutput:
    title, doc_type = _infer_doc_title_and_type(full_text, doc_name)
    all_entities = _extract_entities_from_text(full_text)
    true_word_count = len(re.findall(r"\S+", full_text))

    raw_decisions: List[Tuple[str, int]] = []
    raw_constraints: List[Tuple[str, int]] = []
    raw_timelines: List[Tuple[str, int]] = []
    goal_candidates: List[str] = []

    for ch in chunks:
        for sent in _split_sentences(ch.text):
            low = sent.lower()
            if _is_heading_line(sent):
                continue
            is_question = sent.strip().endswith("?")
            if (
                DECISION_CUES.search(sent)
                and not is_question
                and not _is_negated_decision(sent)
                and len(sent.split()) >= 7
            ):
                raw_decisions.append((_shorten(sent, 210), ch.chunk_id))
            if (
                CONSTRAINT_CUES.search(sent)
                and not is_question
                and len(sent.split()) >= 7
            ):
                raw_constraints.append((_shorten(sent, 210), ch.chunk_id))
            if DEADLINE_RE.search(sent) and not is_question:
                raw_timelines.append((_shorten(sent, 160), ch.chunk_id))
            if (
                not is_question
                and any(
                    k in low
                    for k in [
                        "goal",
                        "objective",
                        "purpose",
                        "aims to",
                        "designed to",
                        "in order to",
                        "mission",
                        "primary focus",
                    ]
                )
            ):
                goal_candidates.append(_shorten(sent, 240))

    decisions_dedup = _dedupe_by_similarity(raw_decisions, limit=8)
    constraints_dedup = _dedupe_by_similarity(raw_constraints, limit=8)
    timelines_dedup = _dedupe_by_similarity(raw_timelines, limit=6)

    key_decisions = [
        DecisionItem(
            id=f"DEC-{idx:02d}",
            decision=txt,
            rationale="Explicitly confirmed or mandated in source text.",
            source_chunks=cids,
        )
        for idx, (txt, cids) in enumerate(decisions_dedup, start=1)
    ]

    constraints = [
        ConstraintItem(
            id=f"CON-{idx:02d}",
            category=_classify_constraint(txt),  # type: ignore[arg-type]
            description=txt,
            source_chunks=cids,
        )
        for idx, (txt, cids) in enumerate(constraints_dedup, start=1)
    ]

    if not goal_candidates and digests:
        goal_candidates = [digests[0].summary]
    intent_and_goals = list(dict.fromkeys(goal_candidates))[:5]

    exec_parts = [
        f"This {doc_type.lower()} ('{title}') spans {true_word_count:,} words across {len(chunks)} overlapping semantic chunks."
    ]
    if intent_and_goals:
        exec_parts.append(intent_and_goals[0])
    if key_decisions:
        exec_parts.append(
            f"It establishes {len(key_decisions)} key decision(s), including: {_shorten(key_decisions[0].decision, 190)}"
        )
    if constraints:
        cats = ", ".join(sorted({c.category for c in constraints})[:4])
        exec_parts.append(
            f"Execution is governed by {len(constraints)} notable constraint(s) spanning {cats}."
        )
    if len(digests) > 1:
        exec_parts.append(
            f"Final sections emphasize: {_shorten(digests[-1].summary, 180)}"
        )

    return SummaryOutput(
        document_title=title,
        document_type=doc_type,
        executive_summary=" ".join(exec_parts),
        intent_and_goals=intent_and_goals,
        key_decisions=key_decisions,
        constraints=constraints,
        stakeholders=all_entities[:12],
        timeline_highlights=[t for t, _ in timelines_dedup],
        chunk_digests=digests,
    )


def demo_extract_actions(
    chunks: List[DocumentChunk],
    summary: SummaryOutput,
) -> ActionExtractionOutput:
    known_people = summary.stakeholders
    candidates: List[Tuple[str, int]] = []
    for ch in chunks:
        for sent in _split_sentences(ch.text):
            if ACTION_CUES.search(sent) and not sent.strip().endswith("?") and len(sent.split()) >= 7:
                candidates.append((sent, ch.chunk_id))

    deduped = _dedupe_by_similarity(candidates, limit=12)
    tasks: List[ActionItem] = []

    decision_keywords: List[Tuple[str, Set[str]]] = [
        (d.id, set(re.findall(r"[a-z0-9]{4,}", d.decision.lower())))
        for d in summary.key_decisions
    ]

    for idx, (sent, cids) in enumerate(deduped, start=1):
        owner, owner_found = _extract_owner(sent, known_people)
        deadline = _extract_deadline(sent)
        priority = _compute_priority(sent, deadline)
        sent_tokens = set(re.findall(r"[a-z0-9]{4,}", sent.lower()))

        linked_decs = [
            did for did, dtoks in decision_keywords
            if len(sent_tokens & dtoks) >= 2
        ][:2]

        ext_deps: List[str] = []
        if re.search(r"\b(legal approval|legal review|counsel sign-off|sign-off|exec(?:utive)? approval)\b", sent, re.IGNORECASE):
            ext_deps.append("Stakeholder / Legal sign-off")
        if re.search(r"\b(vendor|third-party|subprocessor|dpa)\b", sent, re.IGNORECASE):
            ext_deps.append("External vendor / partner response")
        if re.search(r"\b(budget|funding|procurement|po\b|purchase order)\b", sent, re.IGNORECASE):
            ext_deps.append("Budget / procurement approval")

        status = "Pending"
        if re.search(r"\b(blocked|waiting on|pending)\b", sent, re.IGNORECASE):
            status = "Blocked"
        elif re.search(r"\b(tbd|unclear|to be decided)\b", sent, re.IGNORECASE) or not owner_found:
            status = "Needs Clarification"

        tasks.append(
            ActionItem(
                id=f"ACT-{idx:02d}",
                title=_build_title(sent),
                description=_shorten(sent, 240),
                owner=owner,
                owner_mentioned=owner_found,
                deadline=deadline,
                priority=priority,  # type: ignore[arg-type]
                status=status,  # type: ignore[arg-type]
                dependencies=[],
                external_dependencies=ext_deps,
                acceptance_criteria=f"Confirmed complete and aligned with {linked_decs[0]}." if linked_decs else "Verified deliverable reviewed by stakeholder.",
                linked_decision_ids=linked_decs,
                source_chunks=cids,
                confidence=0.88 if (owner_found and deadline) else (0.76 if owner_found or deadline else 0.62),
            )
        )

    # Infer inter-task dependencies using meaningful content-token overlap + cue phrases.
    dep_stopwords = {
        "will", "team", "that", "with", "from", "this", "have", "must", "should",
        "after", "before", "target", "targeting", "january", "february", "march",
        "april", "june", "july", "2026", "days", "week", "weeks", "days", "need",
        "needs", "plan", "draft", "review", "update", "complete", "finalize",
    }
    for i, task in enumerate(tasks):
        if i == 0:
            continue
        desc_tokens = {
            tok for tok in re.findall(r"[a-z0-9]{4,}", task.description.lower())
            if tok not in dep_stopwords
        }
        has_dep_cue = bool(DEPENDS_RE.search(task.description))
        best_prev: Optional[Tuple[float, str]] = None
        for prev in tasks[:i]:
            prev_tokens = {
                tok for tok in re.findall(r"[a-z0-9]{4,}", prev.description.lower())
                if tok not in dep_stopwords
            }
            overlap = len(desc_tokens & prev_tokens)
            if overlap == 0:
                continue
            stage_boost = 0.0
            if re.search(r"\b(draft|build|design|audit|prepare|create|assess|implement|complete|update|purge|cutover)\b", prev.description, re.I) and re.search(
                r"\b(review|deploy|send|publish|finalize|launch|migrate|validate|test|sign|approve|verify|drill)\b", task.description, re.I
            ):
                stage_boost = 1.2
            score = overlap + stage_boost + (0.8 if has_dep_cue else 0.0)
            min_threshold = 2.0 if (has_dep_cue and overlap >= 1) else 3.0
            if score >= min_threshold:
                if best_prev is None or score > best_prev[0]:
                    best_prev = (score, prev.id)
        if best_prev:
            task.dependencies.append(best_prev[1])
            if task.status == "Pending" and has_dep_cue:
                task.status = "Blocked"

    return ActionExtractionOutput(tasks=tasks)


def demo_extract_risks(
    chunks: List[DocumentChunk],
    summary: SummaryOutput,
    actions: ActionExtractionOutput,
) -> RiskIssuesOutput:
    items: List[RiskIssueItem] = []
    seen_sigs: Set[str] = set()

    def _add(
        category: str,
        severity: str,
        likelihood: str,
        title: str,
        description: str,
        impact: str,
        refs: List[str],
        mitigation: str,
        owner: str,
        cids: List[int],
        quote: Optional[str] = None,
        force: bool = False,
    ) -> None:
        sig = " ".join(sorted(re.findall(r"[a-z0-9]{4,}", description.lower())[:8]))
        if sig in seen_sigs or (not force and len(items) >= 14):
            return
        seen_sigs.add(sig)
        items.append(
            RiskIssueItem(
                id=f"RSK-{len(items) + 1:02d}",
                category=category,  # type: ignore[arg-type]
                severity=severity,  # type: ignore[arg-type]
                likelihood=likelihood,  # type: ignore[arg-type]
                title=title,
                description=description,
                impact=impact,
                affected_refs=refs,
                suggested_mitigation=mitigation,
                owner_to_resolve=owner,
                source_chunks=cids,
                evidence_quote=quote,
            )
        )

    # 1. Text-grounded risks, open questions, missing data, assumptions
    for ch in chunks:
        for sent in _split_sentences(ch.text):
            low = sent.lower()
            if MISSING_DATA_CUES.search(sent):
                _add(
                    category="Missing Data",
                    severity="High" if any(k in low for k in ["$", "date", "sla", "limit", "liability", "retention", "budget"]) else "Medium",
                    likelihood="High",
                    title=_build_title(sent),
                    description=f"Unspecified or placeholder information detected: {_shorten(sent, 200)}",
                    impact="Prevents final sign-off, accurate estimation, or enforceable commitments.",
                    refs=[c.id for c in summary.constraints[:1]],
                    mitigation="Supply concrete value/owner and replace placeholder prior to approval.",
                    owner="Document Owner",
                    cids=[ch.chunk_id],
                    quote=_shorten(sent, 150),
                )
            elif QUESTION_CUES.search(sent) and not re.search(r"\b(?:goal|objective|purpose)\b.*\bwhether\b", low):
                _add(
                    category="Open Question",
                    severity="High" if any(k in low for k in ["legal", "security", "budget", "launch", "data", "deadline", "gdpr", "breach"]) else "Medium",
                    likelihood="High",
                    title=_build_title(sent),
                    description=_shorten(sent, 220),
                    impact="Leaves scope or accountability ambiguous until explicitly answered.",
                    refs=[d.id for d in summary.key_decisions[:1]],
                    mitigation="Log in decision tracker and resolve in next stakeholder sync.",
                    owner="Project Lead",
                    cids=[ch.chunk_id],
                    quote=_shorten(sent, 150),
                )
            elif ASSUMPTION_CUES.search(sent):
                _add(
                    category="Assumption",
                    severity="Medium",
                    likelihood="Medium",
                    title=_build_title(sent),
                    description=_shorten(sent, 220),
                    impact="If this assumption does not hold, schedule, budget, or compliance targets may shift.",
                    refs=[],
                    mitigation="Validate assumption empirically with the responsible team before execution.",
                    owner="Workstream Owner",
                    cids=[ch.chunk_id],
                    quote=_shorten(sent, 150),
                )
            elif RISK_CUES.search(sent):
                sev = "Critical" if any(k in low for k in ["breach", "outage", "penalty", "fine", "liability", "untested", "single point of failure"]) else "High"
                _add(
                    category="Risk",
                    severity=sev,
                    likelihood="Medium" if sev == "Critical" else "High",
                    title=_build_title(sent),
                    description=_shorten(sent, 220),
                    impact="May cause schedule slip, operational disruption, or regulatory/contractual exposure.",
                    refs=[t.id for t in actions.tasks if len(set(re.findall(r"[a-z0-9]{4,}", t.description.lower())) & set(re.findall(r"[a-z0-9]{4,}", sent.lower()))) >= 2][:2],
                    mitigation="Define contingency plan, assign mitigation owner, and track during weekly review.",
                    owner="Risk Owner",
                    cids=[ch.chunk_id],
                    quote=_shorten(sent, 150),
                )

    # 2. Cross-agent audit derived from Agent 2's ActionItems (true agent context sharing!)
    unowned = [t for t in actions.tasks if not t.owner_mentioned]
    if unowned:
        _add(
            category="Missing Data",
            severity="High" if any(t.priority in ("Critical", "High") for t in unowned) else "Medium",
            likelihood="High",
            title=f"{len(unowned)} action item(s) lack an explicit owner",
            description="Cross-agent check against Action Agent output found tasks with no named owner: "
            + ", ".join(f"{t.id} ({t.title})" for t in unowned[:4]),
            impact="Unowned tasks frequently stall or slip past launch/compliance milestones.",
            refs=[t.id for t in unowned[:5]],
            mitigation="Assign a single directly responsible individual (DRI) to each unowned task.",
            owner="Orchestrator / PM",
            cids=sorted({c for t in unowned for c in t.source_chunks}),
            force=True,
        )

    no_deadline = [t for t in actions.tasks if not t.deadline and t.priority in ("Critical", "High")]
    if no_deadline:
        _add(
            category="Missing Data",
            severity="Medium",
            likelihood="High",
            title=f"{len(no_deadline)} high-priority task(s) missing deadlines",
            description="Cross-agent check flagged high/critical action items without target dates: "
            + ", ".join(t.id for t in no_deadline[:5]),
            impact="Impossible to sequence critical path or forecast delivery readiness.",
            refs=[t.id for t in no_deadline[:5]],
            mitigation="Attach target completion dates synchronized with milestone constraints.",
            owner="Project Lead",
            cids=sorted({c for t in no_deadline for c in t.source_chunks}),
            force=True,
        )

    crit_count = sum(1 for i in items if i.severity == "Critical")
    high_count = sum(1 for i in items if i.severity == "High")
    if crit_count >= 2:
        readiness = "Blocked - Needs Clarification"
    elif crit_count == 1 or high_count >= 2:
        readiness = "Proceed with Caution"
    else:
        readiness = "Ready"

    assessment = (
        f"Identified {len(items)} total item(s) ({crit_count} Critical, {high_count} High), "
        f"combining document-level analysis with cross-agent audits of {len(summary.key_decisions)} decisions "
        f"and {len(actions.tasks)} extracted tasks."
    )
    return RiskIssuesOutput(
        items=items,
        overall_readiness=readiness,  # type: ignore[arg-type]
        summary_assessment=assessment,
    )
