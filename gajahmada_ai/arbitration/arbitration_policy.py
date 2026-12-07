"""
U-UAAE Centralized Arbitration Policy (`gajahmada_ai/arbitration/arbitration_policy.py`).

Enforces ONE universal arbitration policy for ALL models (GNNM-Tiny-01,
BumbleCore-12M, BumbleCore-300M, and future models).

Possible outcomes:
- ACCEPT
- REVISE
- RETRIEVE_MORE
- ABSTAIN

Immutable Policy Principle:
- No model can modify policy thresholds or bypass arbitration.
- Larger models NEVER automatically win over smaller models; evidence wins.
- Combining multi-model candidates NEVER merges unsupported claims.
- When sources disagree, never fabricate a consensus — explain the disagreement
  or trigger additional retrieval.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Tuple

from gajahmada_ai.arbitration.schemas import (
    ArbitrationOutcome,
    CandidateEvaluation,
    ClaimVerificationState,
    ContradictionRecord,
    EvidenceItem,
    NormalizedCandidate,
    QueryAnalysis,
    SourceTier,
)


@dataclass(frozen=True)
class ArbitrationThresholds:
    accept_min_calibrated: float = 0.68
    accept_min_relevance: float = 0.55
    accept_min_factual_support: float = 0.62
    accept_min_freshness_current: float = 0.55
    revise_min_calibrated: float = 0.42
    retrieve_trigger_below: float = 0.62


@dataclass
class PolicyDecision:
    outcome: ArbitrationOutcome
    selected_candidate: Optional[NormalizedCandidate]
    selected_evaluation: Optional[CandidateEvaluation]
    synthesized_claims: List[str]
    contributing_models: List[str]
    verification_status: str
    disagreement_detected: bool
    reasons: List[str]


class UniversalArbitrationPolicy:
    """Single tamper-proof arbitration policy shared across all native models."""

    def __init__(self, thresholds: ArbitrationThresholds | None = None):
        self._thresholds = thresholds or ArbitrationThresholds()

    @property
    def thresholds(self) -> ArbitrationThresholds:
        return self._thresholds

    def decide(
        self,
        *,
        query_analysis: QueryAnalysis,
        candidates: List[NormalizedCandidate],
        evaluations: List[CandidateEvaluation],
        evidence: List[EvidenceItem],
        evidence_contradictions: List[ContradictionRecord],
        candidate_disagreements: List[ContradictionRecord],
        retrieval_exhausted: bool = False,
    ) -> PolicyDecision:
        reasons: List[str] = []
        cand_map: Dict[str, NormalizedCandidate] = {c.candidate_id: c for c in candidates}
        disagreement = bool(evidence_contradictions or candidate_disagreements)

        # 1. Hard abstention for inherently unanswerable queries
        if query_analysis.should_abstain_unanswerable:
            reasons.append("QUERY_UNANSWERABLE_ABSTAIN")
            return PolicyDecision(
                outcome=ArbitrationOutcome.ABSTAIN,
                selected_candidate=None,
                selected_evaluation=None,
                synthesized_claims=[],
                contributing_models=[c.model_id for c in candidates],
                verification_status="UNVERIFIABLE",
                disagreement_detected=disagreement,
                reasons=reasons,
            )

        # 2. Check if current-event query only has stale/outdated evidence
        clean_ev = [e for e in evidence if not e.prompt_injection_flagged]
        max_fresh = max((e.freshness_score for e in clean_ev), default=0.0)
        if query_analysis.requires_current_info and max_fresh < self._thresholds.accept_min_freshness_current:
            if not retrieval_exhausted:
                reasons.append("OUTDATED_EVIDENCE_RETRIEVE_MORE")
                return PolicyDecision(
                    outcome=ArbitrationOutcome.RETRIEVE_MORE,
                    selected_candidate=None,
                    selected_evaluation=None,
                    synthesized_claims=[],
                    contributing_models=[c.model_id for c in candidates],
                    verification_status="STALE_EVIDENCE",
                    disagreement_detected=disagreement,
                    reasons=reasons,
                )
            reasons.append("OUTDATED_EVIDENCE_AFTER_RETRIEVAL_ABSTAIN")
            return PolicyDecision(
                outcome=ArbitrationOutcome.ABSTAIN,
                selected_candidate=None,
                selected_evaluation=None,
                synthesized_claims=[],
                contributing_models=[c.model_id for c in candidates],
                verification_status="STALE_EVIDENCE",
                disagreement_detected=disagreement,
                reasons=reasons,
            )

        # 3. Evidence sources contradict each other -> never fabricate consensus!
        if evidence_contradictions:
            if not retrieval_exhausted:
                reasons.append("CONFLICTING_EVIDENCE_RETRIEVE_MORE")
                return PolicyDecision(
                    outcome=ArbitrationOutcome.RETRIEVE_MORE,
                    selected_candidate=None,
                    selected_evaluation=None,
                    synthesized_claims=[],
                    contributing_models=[c.model_id for c in candidates],
                    verification_status="DISPUTED",
                    disagreement_detected=True,
                    reasons=reasons,
                )
            reasons.append("CONFLICTING_EVIDENCE_REVISE_WITH_DISAGREEMENT")
            # Explain disagreement explicitly instead of fabricating consensus
            return PolicyDecision(
                outcome=ArbitrationOutcome.REVISE,
                selected_candidate=None,
                selected_evaluation=None,
                synthesized_claims=[],
                contributing_models=[c.model_id for c in candidates],
                verification_status="DISPUTED",
                disagreement_detected=True,
                reasons=reasons,
            )

        # 4. No native model candidates available -> check if verified evidence alone can answer (Scenario D)
        if not evaluations:
            if clean_ev:
                reasons.append("NO_NATIVE_MODEL_EVIDENCE_ONLY_REVISE")
                return PolicyDecision(
                    outcome=ArbitrationOutcome.REVISE,
                    selected_candidate=None,
                    selected_evaluation=None,
                    synthesized_claims=[clean_ev[0].content],
                    contributing_models=["evidence-retrieval-only"],
                    verification_status="VERIFIED_BY_EVIDENCE",
                    disagreement_detected=False,
                    reasons=reasons,
                )
            if not retrieval_exhausted:
                reasons.append("NO_CANDIDATES_OR_EVIDENCE_RETRIEVE_MORE")
                return PolicyDecision(
                    outcome=ArbitrationOutcome.RETRIEVE_MORE,
                    selected_candidate=None,
                    selected_evaluation=None,
                    synthesized_claims=[],
                    contributing_models=[],
                    verification_status="UNVERIFIED",
                    disagreement_detected=False,
                    reasons=reasons,
                )
            reasons.append("NO_CANDIDATES_OR_EVIDENCE_ABSTAIN")
            return PolicyDecision(
                outcome=ArbitrationOutcome.ABSTAIN,
                selected_candidate=None,
                selected_evaluation=None,
                synthesized_claims=[],
                contributing_models=[],
                verification_status="UNVERIFIED",
                disagreement_detected=False,
                reasons=reasons,
            )

        # 5. Rank candidates STRICTLY by evidence-verified scores (ZERO parameter-count bias!)
        # Disqualified candidates (with contradicted claims) are ranked last.
        ranked = sorted(
            evaluations,
            key=lambda ev: (
                0 if ev.disqualified else 1,
                ev.supported_claims,
                ev.confidence.factual_support,
                ev.calibrated_score,
                ev.relevance_score,
            ),
            reverse=True,
        )
        best_eval = ranked[0]
        best_cand = cand_map.get(best_eval.candidate_id)

        # 6. Collect ONLY independently SUPPORTED claims across non-disqualified candidates
        verified_claims: List[str] = []
        seen_c = set()
        contrib_models: List[str] = []
        for ev in ranked:
            if ev.disqualified:
                continue
            for ca in ev.claim_assessments:
                if ca.state == ClaimVerificationState.SUPPORTED:
                    low = ca.claim_text.lower()
                    if low not in seen_c:
                        seen_c.add(low)
                        verified_claims.append(ca.claim_text)
                        if ev.model_id not in contrib_models:
                            contrib_models.append(ev.model_id)

        # Extract the highest-quality, question-specific factual sentence from verified evidence
        from gajahmada_ai.cognition.answer_relevance import (
            definitional_lead_quality,
            is_overview_or_definition_query,
            split_clean_sentences,
        )

        q_low = (query_analysis.query or "").strip().lower()
        is_who_q = bool(re.match(r"^(siapa|siapakah|who)\b", q_low))
        is_when_q = bool(re.match(r"^(kapan|when|tanggal\s+berapa|tahun\s+berapa)\b", q_low))
        is_overview_q = is_overview_or_definition_query(query_analysis.query or "")
        compound_terms = re.findall(r"\b(?:vitamin|tipe|kelas|pasal|ayat)\s+[a-z0-9]{1,4}\b", q_low)
        _BIO_DEF_RE = re.compile(
            r"(?i)\b(?:adalah|merupakan|ialah|dikenal\s+sebagai|is\s+an?|was\s+an?|are\s+|were\s+)\b"
        )
        _NON_PERSON_CAPS = {
            "amerika serikat", "united states", "lampu pijar", "gramedia literasi",
            "written by", "biografi dan", "jawa timur", "jawa barat", "jawa tengah",
            "republik indonesia", "presiden amerika", "perdana menteri", "kota surabaya",
            "kota bandung", "provinsi jawa", "wikipedia bahasa", "dampak penemuan",
            "ibu kota", "penemu lampu", "sejarah lampu", "vitamin c",
            "dolar amerika", "mata uang", "bank indonesia", "pemilu sela", "ktt apec",
            "deklarasi kemerdekaan", "perbesar ilustrasi", "ekonomi modern", "presidensi",
            "budaya unesco", "asia tenggara", "visi indonesia", "indonesia emas",
            "era reformasi", "mahkamah konstitusi", "otonomi daerah",
            "sepatu emas", "sepatu emas eropa", "piala dunia", "liga champions",
            "major league", "major league soccer", "inter miami", "tim nasional",
        }
        _DATE_RE = re.compile(
            r"(?i)\b(\d{1,2}\s+(?:januari|februari|maret|april|mei|juni|juli|agustus|september|oktober|november|desember|january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{4}|(?:1[5-9]\d{2}|20[0-2]\d))\b"
        )
        _PERSON_RE = re.compile(
            r"\b("
            r"(?:(?:Prof|Dr|Ir|Ing|Drs|K\.H|H)\.\s*){1,4}(?:[A-Z]\.\s*){0,3}[A-Z][a-zA-Z\.]{1,}(?:\s+[A-Z][a-zA-Z\.]{1,}){0,3}|"
            r"(?:[A-Z]\.\s*){1,3}[A-Z][a-z]{2,}(?:\s+[A-Z][a-z\.]{1,}){0,2}|"
            r"[A-Z][a-z]{2,}(?:\s+[A-Z][a-z\.]{1,}){1,3}"
            r")\b"
        )

        def _extract_best_evidence_answer() -> Optional[str]:
            if not clean_ev:
                return None
            ord_q = re.search(r"\bke-(\d+)\b", q_low)
            stop = {
                "siapa", "siapakah", "mana", "berapa", "kapan", "dimana", "bagaimana", "mengapa", "kenapa",
                "apa", "apakah", "itu", "jelaskan", "terangkan", "ceritakan", "arti", "definisi", "pengertian",
                "adalah", "yang", "dari", "untuk", "dengan", "tentang", "nama", "pada", "saat",
                "ini", "sekarang", "bagi", "what", "where", "when", "which", "who", "the", "and", "for",
            }
            q_toks = [w for w in re.findall(r"[a-z0-9]{3,}", q_low) if w not in stop]
            if not q_toks:
                return None
            generic_role_words = {"presiden", "menteri", "gubernur", "raja", "ratu", "ibukota", "kota", "negara", "president", "minister", "capital"}
            specific_q_toks = [t for t in q_toks if t not in generic_role_words]
            best_score = 0.0
            best_sent: Optional[str] = None
            for ev_item in clean_ev:
                rel_w = float(getattr(ev_item, "reliability_score", 0.7) or 0.7)
                raw = (ev_item.content or "").replace("\r", "\n")
                raw = re.sub(r"^(?:Lompat ke isi|Dari Wikipedia bahasa Indonesia, ensiklopedia bebas|Jump to content|login register logout[^\n]*|MENU detikcom|Langsung ke konten utama)\s*", "", raw, flags=re.I)
                raw = re.sub(r"(?:URL berhasil disalin|Tautan telah disalin|Cancel Yang sedang ramai dicari|Loading\.\.\.)\s*", "\n", raw, flags=re.I)
                raw = re.sub(r"[ \t]+", " ", raw).strip()
                sents: List[str] = []
                for blk in raw.split("\n"):
                    if ord_q and re.search(r"\(1\)\s+.+\(2\)\s+", blk):
                        sents.extend(p.strip(" ,;") for p in re.split(r"(?=\(\d{1,2}\)\s+)", blk) if p.strip(" ,;"))
                    else:
                        sents.extend(split_clean_sentences(blk))
                for idx_s, s in enumerate(sents):
                    s_clean = s.strip()
                    if len(s_clean) < 20 or len(s_clean) > 750:
                        continue
                    s_low = s_clean.lower()
                    if s_low.startswith(("lompat ke", "daftar ", "sekilas tentang", "dampak penemuan", "lihat pula", "login ", "menu ", "berita dan informasi", "perbesar ", "ilustrasi ", "foto:", "gambar:", "baca juga:")):
                        continue
                    if (is_when_q or ord_q) and s_low.startswith("urutan presiden"):
                        continue
                    if ord_q and f"ke-{ord_q.group(1)}" not in s_low and f"({ord_q.group(1)})" not in s_low:
                        continue
                    if any(bp in s_low for bp in ("written by", "gramedia literasi", "biografi dan sejarahnya", "langsung ke konten", "loading...")):
                        continue
                    # Never match a passage on generic role words alone (e.g. "presiden") when the specific entity ("rusia") is absent
                    if specific_q_toks and not any(re.search(rf"\b{re.escape(st)}\b", s_low) for st in specific_q_toks):
                        continue
                    hits = sum(1 for t in q_toks if re.search(rf"\b{re.escape(t)}\b", s_low))
                    if hits == 0:
                        continue
                    cov = hits / len(q_toks)
                    comp_bonus = 0.0
                    if compound_terms:
                        if any(ct in s_low for ct in compound_terms) or ("vitamin c" in compound_terms and "asam askorbat" in s_low):
                            comp_bonus = 0.35
                        else:
                            comp_bonus = -0.30
                    fact_bonus = 0.20 if any(k in s_low for k in (" adalah ", " merupakan ", " adalah sebuah ", " menjadi ", " menjabat ", " ditemukan ", " penemu ", " diproklamasikan ", " memproklamasikan ", " berperan ", " berfungsi ", " bermanfaat ", " melindungi ", " meningkatkan ", " membantu ", " menjaga ", " mencegah ")) else 0.0
                    overview_bonus = 0.25 * definitional_lead_quality(query_analysis.query or "", s_clean, unit_index=idx_s) if is_overview_q else 0.0
                    who_bonus = 0.0
                    if is_who_q:
                        if any(rd in s_low for rd in ("adalah kepala negara", "adalah kepala pemerintahan", "adalah jabatan", "adalah posisi", "mata uang", "ibu kota", "luas wilayah", "bendera ", "deklarasi kemerdekaan", "ditandatangani pada", "ekonomi terbesar")):
                            who_bonus -= 0.65
                        persons = [m.group(1) for m in _PERSON_RE.finditer(s_clean) if m.group(1).lower() not in _NON_PERSON_CAPS]
                        if persons:
                            who_bonus += 0.40
                        elif not is_overview_q:
                            who_bonus -= 0.35
                    when_bonus = 0.0
                    if is_when_q:
                        if _DATE_RE.search(s_clean):
                            when_bonus += 0.40
                        else:
                            when_bonus -= 0.25
                    punct_bonus = 0.1 if s_clean[-1] in ".!?" else -0.15
                    sc = cov * 0.65 + rel_w * 0.15 + fact_bonus + comp_bonus + overview_bonus + who_bonus + when_bonus + punct_bonus
                    if sc > best_score and cov >= 0.33:
                        best_score = sc
                        cand_out = s_clean
                        if (
                            is_overview_q
                            and _BIO_DEF_RE.search(s_clean)
                            and idx_s + 1 < len(sents)
                            and len(sents[idx_s + 1].strip()) >= 24
                            and len(s_clean) + 1 + len(sents[idx_s + 1].strip()) <= 480
                        ):
                            cand_out = f"{s_clean} {sents[idx_s + 1].strip()}"
                        best_sent = cand_out
            return best_sent if best_score >= 0.42 else None

        ev_answer = _extract_best_evidence_answer()

        def _candidate_needs_evidence_upgrade(ans_text: str) -> bool:
            if not ev_answer or not ans_text:
                return False
            al = ans_text.strip().lower()
            ord_m = re.search(r"\bke-(\d+)\b", q_low)
            if ord_m and f"ke-{ord_m.group(1)}" in al:
                return False
            if al.startswith(("lompat ke", "daftar ", "sekilas tentang", "dampak penemuan")) or (is_when_q and al.startswith("urutan presiden")):
                return True
            if any(bp in al for bp in ("written by", "gramedia literasi", "biografi dan sejarahnya", "langsung ke konten")):
                return True
            if is_overview_q and (not _BIO_DEF_RE.search(ans_text)) and _BIO_DEF_RE.search(ev_answer):
                return True
            if is_who_q:
                cand_persons = [m.group(1) for m in _PERSON_RE.finditer(ans_text) if m.group(1).lower() not in _NON_PERSON_CAPS]
                ev_persons = [m.group(1) for m in _PERSON_RE.finditer(ev_answer) if m.group(1).lower() not in _NON_PERSON_CAPS]
                is_role_def = any(rd in al for rd in ("adalah kepala negara", "adalah kepala pemerintahan", "adalah jabatan", "adalah posisi"))
                if (is_role_def or not cand_persons) and ev_persons:
                    return True
            if is_when_q and (not _DATE_RE.search(ans_text)) and _DATE_RE.search(ev_answer):
                return True
            if compound_terms and not any(ct in al for ct in compound_terms) and any(ct in ev_answer.lower() for ct in compound_terms):
                return True
            return False

        # 7. ACCEPT gate: best candidate has 0 contradictions, 0 unsupported claims, meets all thresholds
        t = self._thresholds
        can_accept = (
            not best_eval.disqualified
            and best_eval.contradicted_claims == 0
            and best_eval.unsupported_claims == 0
            and best_eval.supported_claims > 0
            and best_eval.calibrated_score >= t.accept_min_calibrated
            and best_eval.relevance_score >= t.accept_min_relevance
            and best_eval.confidence.factual_support >= t.accept_min_factual_support
            and (best_cand is None or not _candidate_needs_evidence_upgrade(best_cand.answer_text))
        )
        if can_accept and best_cand is not None:
            reasons.append(f"ACCEPTED_BEST_EVIDENCE_CANDIDATE:{best_eval.model_id}")
            return PolicyDecision(
                outcome=ArbitrationOutcome.ACCEPT,
                selected_candidate=best_cand,
                selected_evaluation=best_eval,
                synthesized_claims=verified_claims or best_cand.extracted_claims,
                contributing_models=contrib_models or [best_cand.model_id],
                verification_status="VERIFIED",
                disagreement_detected=disagreement,
                reasons=reasons,
            )

        # 8. REVISE gate: if we have verified claims (from winning or multi-model candidates) while stripping unsupported/contradicted claims
        # Guard: if ALL candidates were strictly contradicted (`best_eval.disqualified` / `contradicted_claims > 0`) with ZERO
        # verified claims and NO AWI retrieval candidate, do not synthesize over contradicted local predictions — let Step 10 ABSTAIN.
        _has_awi_ev = any(
            e.source_tier == SourceTier.REPUTABLE_REPORTING or bool(e.source_url)
            for e in clean_ev
        )
        _has_awi_cand = _has_awi_ev or any(
            c.model_id == "awi-web-intelligence"
            or (c.generation_metadata or {}).get("source_type") in ("awi_fused", "awi_web")
            for c in candidates
        )
        _allow_ev_grounding = (not best_eval.disqualified and best_eval.contradicted_claims == 0) or bool(verified_claims) or _has_awi_cand
        vc_joined = " ".join(verified_claims).strip()
        if ev_answer and _allow_ev_grounding and (
            not verified_claims
            or len(vc_joined) < 40
            or not vc_joined.endswith((".", "!", "?"))
            or _candidate_needs_evidence_upgrade(vc_joined)
        ):
            reasons.append("REVISED_WITH_VERIFIED_EVIDENCE_GROUNDING")
            return PolicyDecision(
                outcome=ArbitrationOutcome.REVISE,
                selected_candidate=best_cand if not best_eval.disqualified else None,
                selected_evaluation=best_eval if not best_eval.disqualified else None,
                synthesized_claims=[ev_answer],
                contributing_models=contrib_models or ["evidence-verified-grounding"],
                verification_status="VERIFIED_BY_EVIDENCE",
                disagreement_detected=disagreement,
                reasons=reasons,
            )

        if verified_claims and (not best_eval.disqualified or len(verified_claims) > 0):
            reasons.append("REVISED_STRIPPING_UNSUPPORTED_OR_CONTRADICTED_CLAIMS")
            return PolicyDecision(
                outcome=ArbitrationOutcome.REVISE,
                selected_candidate=best_cand if not best_eval.disqualified else None,
                selected_evaluation=best_eval if not best_eval.disqualified else None,
                synthesized_claims=verified_claims,
                contributing_models=contrib_models or [c.model_id for c in candidates],
                verification_status="PARTIALLY_VERIFIED",
                disagreement_detected=disagreement,
                reasons=reasons,
            )

        # 9. RETRIEVE_MORE gate: insufficient evidence & retrieval budget remains
        if not retrieval_exhausted and (
            best_eval.calibrated_score < t.retrieve_trigger_below
            or best_eval.unsupported_claims > 0
            or best_eval.unverifiable_claims > 0
            or best_eval.contradicted_claims > 0
        ):
            reasons.append("INSUFFICIENT_OR_CONFLICTING_SUPPORT_RETRIEVE_MORE")
            return PolicyDecision(
                outcome=ArbitrationOutcome.RETRIEVE_MORE,
                selected_candidate=None,
                selected_evaluation=best_eval,
                synthesized_claims=[],
                contributing_models=[c.model_id for c in candidates],
                verification_status="NEEDS_EVIDENCE",
                disagreement_detected=disagreement,
                reasons=reasons,
            )

        # 10. ABSTAIN: all candidates unsupported/contradicted/unverifiable even after retrieval
        reasons.append("INSUFFICIENT_VERIFIED_EVIDENCE_ABSTAIN")
        return PolicyDecision(
            outcome=ArbitrationOutcome.ABSTAIN,
            selected_candidate=None,
            selected_evaluation=best_eval,
            synthesized_claims=[],
            contributing_models=[c.model_id for c in candidates],
            verification_status="CONTRADICTED" if best_eval.contradicted_claims > 0 else "UNSUPPORTED",
            disagreement_detected=disagreement,
            reasons=reasons,
        )
