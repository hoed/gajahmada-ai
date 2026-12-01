"""
Multilingual Balanced Corpus Cleaning, SHA-256 Deduplication & Sequence Packing Pipeline
for GajahMada Native Neural Model (GNNM).
"""

import hashlib
import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from gajahmada_ai.gnnm.bumblecore.dataset_governance import _band_keys, _hamming_distance, _simhash64
from gajahmada_ai.gnnm.tokenizer import GNNMBPETokenizer
from gajahmada_ai.knowledge.indonesia_corpus import get_indonesia_knowledge_corpus
from gajahmada_ai.knowledge.open_knowledge import OFFLINE_ENCYCLOPEDIA


class GNNMCorpusBuilder:
    """Builds clean, deduplicated, provenance-tracked multilingual training corpora."""

    def __init__(self):
        self._seen_hashes = set()
        self.documents: List[Dict[str, Any]] = []

    @staticmethod
    def clean_text(text: str) -> str:
        clean = re.sub(r"\s+", " ", (text or "").strip())
        return clean

    def add_document(
        self,
        text: str,
        lang: str = "id",
        source: str = "local",
        category: str = "general_high_quality_text",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> bool:
        clean = self.clean_text(text)
        if len(clean) < 16:
            return False
        doc_hash = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        if doc_hash in self._seen_hashes:
            return False
        self._seen_hashes.add(doc_hash)
        self.documents.append({
            "hash": doc_hash,
            "simhash": _simhash64(clean),
            "lang": lang,
            "source": source,
            "category": category,
            "metadata": dict(metadata or {}),
            "text": clean,
        })
        return True

    def load_seed_multilingual_corpus(self) -> int:
        """Seed balanced Indonesian + English foundational knowledge for GNNM-01 PoC."""
        added = 0
        for doc in get_indonesia_knowledge_corpus():
            if self.add_document(doc, lang="id", source="gajahmada_indonesia_corpus"):
                added += 1
        for item in OFFLINE_ENCYCLOPEDIA:
            if self.add_document(f"{item['title']}: {item['extract']}", lang="id", source="gajahmada_encyclopedia"):
                added += 1
        english_seeds = [
            "GajahMada is a sovereign, independent, hybrid distributed intelligence architecture combining native neural language modeling with symbolic and evidence-based reasoning.",
            "A Decoder-Only Transformer predicts the next token autoregressively using causal self-attention, rotary positional embeddings (RoPE), RMSNorm, and SwiGLU feed-forward blocks.",
            "Photosynthesis converts carbon dioxide and water into glucose and oxygen using sunlight energy in chlorophyll-bearing plants.",
            "Ed25519 (RFC 8032) provides fast, deterministic public-key digital signatures for cryptographic node identity and tamper-evident audit ledgers.",
            "In distributed collective intelligence, independent verification and source provenance outweigh unverified majority consensus.",
            "Byte-level BPE tokenization encodes any UTF-8 text without unknown token loss across Indonesian, English, Arabic, and programming languages.",
        ]
        for en_doc in english_seeds:
            if self.add_document(en_doc, lang="en", source="gajahmada_multilingual_seed"):
                added += 1
        return added

    def load_from_jsonl(
        self,
        path: str,
        text_field: str = "text",
        lang: str = "multi",
        max_docs: int = 100000,
        category: str = "general_high_quality_text",
    ) -> int:
        """Stream-load and deduplicate documents from a `.jsonl` corpus file."""
        if not os.path.exists(path):
            return 0
        added = 0
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if added >= max_docs:
                    break
                raw = line.strip()
                if not raw:
                    continue
                try:
                    obj = json.loads(raw)
                    txt = obj.get(text_field, "") if isinstance(obj, dict) else str(obj)
                    doc_lang = obj.get("lang", obj.get("language", lang)) if isinstance(obj, dict) else lang
                    doc_cat = obj.get("category", category) if isinstance(obj, dict) else category
                    doc_src = obj.get("source", os.path.basename(path)) if isinstance(obj, dict) else os.path.basename(path)
                    if self.add_document(txt, lang=doc_lang, source=doc_src, category=doc_cat):
                        added += 1
                except Exception:
                    continue
        return added

    def load_from_directory(self, dir_path: str, max_docs: int = 100000, category: str = "general_high_quality_text") -> int:
        """Load `.txt`, `.md`, and `.jsonl` files from a corpus directory with SHA-256 deduplication."""
        if not os.path.isdir(dir_path):
            return 0
        added = 0
        for root, _, files in os.walk(dir_path):
            for fn in sorted(files):
                if added >= max_docs:
                    break
                full = os.path.join(root, fn)
                if fn.endswith(".jsonl"):
                    added += self.load_from_jsonl(full, max_docs=max_docs - added, category=category)
                elif fn.endswith((".txt", ".md")):
                    try:
                        with open(full, "r", encoding="utf-8", errors="replace") as f:
                            for para in f.read().split("\n\n"):
                                if added >= max_docs:
                                    break
                                if self.add_document(para, lang="multi", source=fn, category=category):
                                    added += 1
                    except Exception:
                        continue
        return added

    def texts(self) -> List[str]:
        return [d["text"] for d in self.documents]

    def split_documents(
        self,
        train_ratio: float = 0.80,
        val_ratio: float = 0.10,
        test_ratio: float = 0.10,
        seed: int = 42,
        near_dup_hamming_max: int = 3,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Deterministically partition documents into disjoint `train`, `validation`, and `test`
        splits BEFORE tokenizer training, clustering near-duplicate SimHash matches into the
        same split so zero near-duplicate leakage can cross split boundaries.
        """
        if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

        rng = random.Random(seed)
        docs = list(self.documents)
        rng.shuffle(docs)

        # Deterministic assignment with SimHash cluster inheritance to block near-dup cross-split leakage
        band_to_split: Dict[str, List[Tuple[int, str]]] = {}
        splits: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "test": []}
        seen_hashes: Dict[str, str] = {}

        for doc in docs:
            dh = doc["hash"]
            sh = int(doc.get("simhash", _simhash64(doc["text"])))
            if dh in seen_hashes:
                continue

            assigned_split: Optional[str] = None
            for bk in _band_keys(sh):
                for prev_sh, prev_sp in band_to_split.get(bk, ()):
                    if _hamming_distance(sh, prev_sh) <= near_dup_hamming_max:
                        assigned_split = prev_sp
                        break
                if assigned_split is not None:
                    break

            if assigned_split is None:
                hv = int(hashlib.sha256(f"{seed}:{dh}".encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
                if hv < train_ratio:
                    assigned_split = "train"
                elif hv < train_ratio + val_ratio:
                    assigned_split = "validation"
                else:
                    assigned_split = "test"

            seen_hashes[dh] = assigned_split
            for bk in _band_keys(sh):
                band_to_split.setdefault(bk, []).append((sh, assigned_split))
            splits[assigned_split].append(doc)

        # Ensure non-empty validation/test splits when >= 3 unique non-duplicate docs exist
        if len(docs) >= 3 and not splits["validation"] and len(splits["train"]) > 2:
            moved = splits["train"].pop()
            # Ensure no near-dup remains in train
            m_sh = int(moved.get("simhash", _simhash64(moved["text"])))
            has_train_nd = any(_hamming_distance(m_sh, int(d.get("simhash", _simhash64(d["text"])))) <= near_dup_hamming_max for d in splits["train"])
            if not has_train_nd:
                splits["validation"].append(moved)
            else:
                splits["train"].append(moved)
        if len(docs) >= 4 and not splits["test"] and len(splits["train"]) > 2:
            moved = splits["train"].pop()
            m_sh = int(moved.get("simhash", _simhash64(moved["text"])))
            has_other_nd = any(
                _hamming_distance(m_sh, int(d.get("simhash", _simhash64(d["text"])))) <= near_dup_hamming_max
                for d in (splits["train"] + splits["validation"])
            )
            if not has_other_nd:
                splits["test"].append(moved)
            else:
                splits["train"].append(moved)
        return splits

    @staticmethod
    def verify_no_split_leakage(
        train_docs: List[Dict[str, Any]],
        val_docs: List[Dict[str, Any]],
        test_docs: List[Dict[str, Any]],
        near_dup_hamming_max: int = 3,
    ) -> Dict[str, Any]:
        """Check exact SHA-256 and SimHash near-duplicate separation across all split pairs."""
        pairs = [("train", train_docs), ("validation", val_docs), ("test", test_docs)]
        exact_overlaps = 0
        near_overlaps = 0
        details: List[Dict[str, Any]] = []

        for idx_a in range(len(pairs)):
            name_a, list_a = pairs[idx_a]
            hashes_a = {d["hash"] for d in list_a}
            bands_a: Dict[str, List[int]] = {}
            for d in list_a:
                sh = int(d.get("simhash", _simhash64(d["text"])))
                for bk in _band_keys(sh):
                    bands_a.setdefault(bk, []).append(sh)

            for idx_b in range(idx_a + 1, len(pairs)):
                name_b, list_b = pairs[idx_b]
                for db in list_b:
                    if db["hash"] in hashes_a:
                        exact_overlaps += 1
                        details.append({"type": "EXACT_DUPLICATE", "splits": f"{name_a}<->{name_b}", "hash": db["hash"][:16]})
                        continue
                    sh_b = int(db.get("simhash", _simhash64(db["text"])))
                    matched = False
                    for bk in _band_keys(sh_b):
                        for sh_a in bands_a.get(bk, ()):
                            if _hamming_distance(sh_a, sh_b) <= near_dup_hamming_max:
                                near_overlaps += 1
                                details.append({"type": "NEAR_DUPLICATE", "splits": f"{name_a}<->{name_b}", "hash": db["hash"][:16]})
                                matched = True
                                break
                        if matched:
                            break

        return {
            "clean": (exact_overlaps == 0 and near_overlaps == 0),
            "exact_overlaps": exact_overlaps,
            "near_duplicate_overlaps": near_overlaps,
            "details": details[:20],
        }

    @staticmethod
    def pack_token_blocks_for_docs(
        docs: List[Dict[str, Any]],
        tokenizer: GNNMBPETokenizer,
        seq_len: int = 128,
    ) -> List[Tuple[List[int], List[int]]]:
        """Pack tokenized documents from a single split into fixed-length causal LM blocks."""
        stream: List[int] = []
        for doc in docs:
            stream.extend(tokenizer.encode(doc["text"], add_bos=True, add_eos=True))

        pairs: List[Tuple[List[int], List[int]]] = []
        step = max(1, seq_len)
        for i in range(0, max(0, len(stream) - seq_len), step):
            x = stream[i : i + seq_len]
            y = stream[i + 1 : i + 1 + seq_len]
            if len(x) == seq_len and len(y) == seq_len:
                pairs.append((x, y))
        return pairs

    def pack_token_blocks(
        self,
        tokenizer: GNNMBPETokenizer,
        seq_len: int = 128,
    ) -> List[Tuple[List[int], List[int]]]:
        """Pack all documents into fixed-length (input_ids, target_ids) causal LM training pairs."""
        return self.pack_token_blocks_for_docs(self.documents, tokenizer, seq_len=seq_len)

    @staticmethod
    def pack_conversation_pairs(
        tokenizer: GNNMBPETokenizer,
        conversations: List[List[Dict[str, str]]],
        seq_len: int = 128,
    ) -> List[Tuple[List[int], List[int]]]:
        """
        Pack multi-turn or single-turn chat conversations preserving role order
        (`<|sys|>`, `<|user|>`, `<|assistant|>`, `<|eos|>`) with `-100` prompt masking.
        """
        s_sys = tokenizer.special_to_id["<|sys|>"]
        s_usr = tokenizer.special_to_id["<|user|>"]
        s_ast = tokenizer.special_to_id["<|assistant|>"]
        pad_id = tokenizer.pad_id

        pairs: List[Tuple[List[int], List[int]]] = []
        for msgs in conversations:
            if not isinstance(msgs, list) or not msgs:
                continue
            full: List[int] = [tokenizer.bos_id]
            mask_flags: List[bool] = [True]  # True = mask in targets

            has_assistant = False
            for turn in msgs:
                role = str(turn.get("role", "")).lower().strip()
                content = str(turn.get("content", "")).strip()
                if not content:
                    continue
                if role == "system":
                    toks = [s_sys] + tokenizer.encode(content, add_bos=False, add_eos=False)
                    full.extend(toks)
                    mask_flags.extend([True] * len(toks))
                elif role == "user":
                    toks = [s_usr] + tokenizer.encode(content, add_bos=False, add_eos=False)
                    full.extend(toks)
                    mask_flags.extend([True] * len(toks))
                elif role == "assistant":
                    has_assistant = True
                    full.append(s_ast)
                    mask_flags.append(True)
                    ans_toks = tokenizer.encode(content, add_bos=False, add_eos=False) + [tokenizer.eos_id]
                    full.extend(ans_toks)
                    mask_flags.extend([False] * len(ans_toks))

            if not has_assistant or len(full) < 2:
                continue
            full = full[: seq_len + 1]
            mask_flags = mask_flags[: seq_len + 1]
            x = full[:-1]
            y = full[1:]
            y_masked = [(-100 if mask_flags[idx + 1] else tok) for idx, tok in enumerate(y)]
            if not any(t != -100 for t in y_masked):
                continue
            if len(x) < seq_len:
                pad_n = seq_len - len(x)
                x = x + [pad_id] * pad_n
                y_masked = y_masked + [-100] * pad_n
            pairs.append((x[:seq_len], y_masked[:seq_len]))
        return pairs

    @staticmethod
    def build_seed_instruction_examples() -> List[Dict[str, str]]:
        """Balanced Indonesian + English concise instruction-tuning (SFT) seed examples."""
        sys_msg = "Kamu adalah GajahMada, AI berdaulat. Jawab ringkas dan akurat."
        return [
            {"system": sys_msg, "user": "Siapa kamu?", "assistant": "Saya GajahMada, mesin kecerdasan hibrida berdaulat dan terdistribusi."},
            {"system": sys_msg, "user": "Apa isi Sumpah Palapa?", "assistant": "Sumpah Palapa (1336 M) adalah ikrar Mahapatih Gajah Mada untuk menyatukan seluruh Nusantara."},
            {"system": sys_msg, "user": "Apa itu fotosintesis?", "assistant": "Fotosintesis adalah proses tumbuhan mengubah CO2 dan air menjadi glukosa dan oksigen dengan cahaya matahari."},
            {"system": sys_msg, "user": "Who are you?", "assistant": "I am GajahMada, a sovereign hybrid distributed intelligence node."},
            {"system": sys_msg, "user": "What is Ed25519?", "assistant": "Ed25519 (RFC 8032) is a fast, deterministic public-key digital signature algorithm."},
            {"system": sys_msg, "user": "What is RoPE in a Transformer?", "assistant": "RoPE (Rotary Positional Embedding) encodes token positions by rotating query and key vectors."},
        ]

    @staticmethod
    def pack_instruction_pairs(
        tokenizer: GNNMBPETokenizer,
        examples: List[Dict[str, str]],
        seq_len: int = 64,
    ) -> List[Tuple[List[int], List[int]]]:
        """
        Build Supervised Fine-Tuning (SFT) (input_ids, target_ids) pairs using GNNM native
        chat tokens (<|sys|>, <|user|>, <|assistant|>, <|eos|>) with `-100` loss masking
        on system/user prompt tokens so gradients only optimize assistant answers.
        """
        s_sys = tokenizer.special_to_id["<|sys|>"]
        s_usr = tokenizer.special_to_id["<|user|>"]
        s_ast = tokenizer.special_to_id["<|assistant|>"]
        pad_id = tokenizer.pad_id

        pairs: List[Tuple[List[int], List[int]]] = []
        for ex in examples:
            prompt_ids = (
                [tokenizer.bos_id, s_sys]
                + tokenizer.encode(ex.get("system", ""))
                + [s_usr]
                + tokenizer.encode(ex.get("user", ""))
                + [s_ast]
            )
            answer_ids = tokenizer.encode(ex.get("assistant", "")) + [tokenizer.eos_id]
            # Guarantee assistant answer tokens fit inside seq_len (never mask 100% of targets)
            max_prompt = max(4, seq_len - min(len(answer_ids), max(8, seq_len // 2)))
            if len(prompt_ids) > max_prompt:
                prompt_ids = prompt_ids[: max_prompt - 1] + [s_ast]
            full = (prompt_ids + answer_ids)[: seq_len + 1]
            if len(full) < 2:
                continue

            x = full[:-1]
            y = full[1:]
            # Mask prompt tokens so CE loss ignores everything before the first assistant token
            mask_len = max(0, len(prompt_ids) - 1)
            y_masked = [(-100 if idx < mask_len else tok) for idx, tok in enumerate(y)]

            if len(x) < seq_len:
                pad_n = seq_len - len(x)
                x = x + [pad_id] * pad_n
                y_masked = y_masked + [-100] * pad_n
            pairs.append((x[:seq_len], y_masked[:seq_len]))
        return pairs
