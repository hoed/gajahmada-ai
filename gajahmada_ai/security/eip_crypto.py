"""
GajahMada AI — Pure-Python Ethereum / SIWE / EIP-191 / EIP-712 / ERC-1271 Crypto (`eip_crypto.py`).

Uses Keccak-256 (Ethereum padding 0x01) + secp256k1 (`ecdsa` library) with zero
seed-phrase or private-key storage on the backend and zero gas-fee requirement.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import re
import secrets
from typing import Any, Callable, Dict, List, Optional, Tuple

# ─── Pure-Python Keccak-256 (Ethereum 0x01 domain separation) ──────────────
_KECCAK_ROUND_CONSTANTS = [
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
]
_ROTATION_OFFSETS = [
    [0, 36, 3, 41, 18],
    [1, 44, 10, 45, 2],
    [62, 6, 43, 15, 61],
    [28, 55, 25, 21, 56],
    [27, 20, 39, 8, 14],
]
_MASK64 = (1 << 64) - 1


def _rol64(val: int, n: int) -> int:
    return ((val << n) | (val >> (64 - n))) & _MASK64


def _keccak_f1600(state: List[List[int]]) -> None:
    for rc in _KECCAK_ROUND_CONSTANTS:
        c = [state[x][0] ^ state[x][1] ^ state[x][2] ^ state[x][3] ^ state[x][4] for x in range(5)]
        d = [c[(x - 1) % 5] ^ _rol64(c[(x + 1) % 5], 1) for x in range(5)]
        for x in range(5):
            for y in range(5):
                state[x][y] ^= d[x]
        b = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                b[y][(2 * x + 3 * y) % 5] = _rol64(state[x][y], _ROTATION_OFFSETS[x][y])
        for x in range(5):
            for y in range(5):
                state[x][y] = b[x][y] ^ ((~b[(x + 1) % 5][y]) & b[(x + 2) % 5][y])
        state[0][0] ^= rc


def keccak256(data: bytes) -> bytes:
    """Compute Ethereum Keccak-256 digest (rate=136 bytes, pad=0x01)."""
    rate = 136
    padded = bytearray(data)
    padded.append(0x01)
    while len(padded) % rate != 0:
        padded.append(0x00)
    padded[-1] |= 0x80

    state = [[0] * 5 for _ in range(5)]
    for offset in range(0, len(padded), rate):
        block = padded[offset : offset + rate]
        for i in range(rate // 8):
            lane = int.from_bytes(block[i * 8 : (i + 1) * 8], "little")
            state[i % 5][i // 5] ^= lane
        _keccak_f1600(state)

    out = bytearray()
    for i in range(4):
        out.extend(state[i % 5][i // 5].to_bytes(8, "little"))
    return bytes(out)


def is_valid_eth_address(address: str) -> bool:
    return bool(re.fullmatch(r"0x[0-9a-fA-F]{40}", (address or "").strip()))


def to_checksum_address(address: str) -> str:
    addr = (address or "").strip()
    if not is_valid_eth_address(addr):
        raise ValueError(f"Invalid Ethereum address: '{address}'")
    low = addr[2:].lower()
    digest = keccak256(low.encode("ascii")).hex()
    return "0x" + "".join(ch.upper() if int(digest[i], 16) >= 8 else ch for i, ch in enumerate(low))


# ─── Pure-Python secp256k1 Elliptic Curve Operations ──────────────────────
_SECP256K1_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
_SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
_SECP256K1_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
_SECP256K1_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
_SECP256K1_G = (_SECP256K1_GX, _SECP256K1_GY)


def _point_add(p1: Optional[Tuple[int, int]], p2: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if (y1 + y2) % _SECP256K1_P == 0:
            return None
        lam = (3 * x1 * x1 * pow(2 * y1, -1, _SECP256K1_P)) % _SECP256K1_P
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % _SECP256K1_P, -1, _SECP256K1_P)) % _SECP256K1_P
    x3 = (lam * lam - x1 - x2) % _SECP256K1_P
    y3 = (lam * (x1 - x3) - y1) % _SECP256K1_P
    return (x3, y3)


def _point_mul(k: int, pt: Tuple[int, int] = _SECP256K1_G) -> Optional[Tuple[int, int]]:
    res: Optional[Tuple[int, int]] = None
    addend: Optional[Tuple[int, int]] = pt
    k = k % _SECP256K1_N
    while k:
        if k & 1:
            res = _point_add(res, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return res


def secp256k1_pubkey_to_eth_address(pub_xy: Tuple[int, int]) -> str:
    raw64 = pub_xy[0].to_bytes(32, "big") + pub_xy[1].to_bytes(32, "big")
    return to_checksum_address("0x" + keccak256(raw64)[12:].hex())


def secp256k1_privkey_to_eth_address(private_key_hex: str) -> str:
    sk_hex = private_key_hex[2:] if private_key_hex.startswith("0x") else private_key_hex
    priv = int(sk_hex, 16) % _SECP256K1_N
    pub = _point_mul(priv)
    if pub is None:
        raise ValueError("Invalid private key")
    return secp256k1_pubkey_to_eth_address(pub)


def generate_secp256k1_keypair() -> Tuple[str, str]:
    """Generate `(eth_address, private_key_hex)` using stdlib secrets + secp256k1."""
    priv = 1 + secrets.randbelow(_SECP256K1_N - 1)
    sk_hex = "0x" + priv.to_bytes(32, "big").hex()
    return secp256k1_privkey_to_eth_address(sk_hex), sk_hex


def personal_sign_digest(message: str) -> bytes:
    msg_bytes = message.encode("utf-8")
    prefix = f"\x19Ethereum Signed Message:\n{len(msg_bytes)}".encode("utf-8")
    return keccak256(prefix + msg_bytes)


def ecrecover_digest(digest32: bytes, signature_hex: str) -> Optional[str]:
    """Recover checksummed Ethereum address from a 32-byte digest and 65-byte hex signature."""
    sig_clean = (signature_hex or "").strip()
    if sig_clean.startswith("0x"):
        sig_clean = sig_clean[2:]
    try:
        sig_bytes = bytes.fromhex(sig_clean)
    except ValueError:
        return None
    if len(sig_bytes) != 65:
        return None
    r = int.from_bytes(sig_bytes[:32], "big")
    s = int.from_bytes(sig_bytes[32:64], "big")
    v = sig_bytes[64]
    if v >= 27:
        v -= 27
    if v not in (0, 1) or r <= 0 or r >= _SECP256K1_N or s <= 0 or s >= _SECP256K1_N:
        return None
    try:
        # Recover R = (r, y) on secp256k1 with parity v
        y_sq = (pow(r, 3, _SECP256K1_P) + 7) % _SECP256K1_P
        y = pow(y_sq, (_SECP256K1_P + 1) // 4, _SECP256K1_P)
        if pow(y, 2, _SECP256K1_P) != y_sq:
            return None
        if (y & 1) != v:
            y = _SECP256K1_P - y
        R = (r, y)
        z = int.from_bytes(digest32, "big")
        r_inv = pow(r, -1, _SECP256K1_N)
        # Q = r^-1 * (s*R - z*G)
        sR = _point_mul(s, R)
        neg_zG = _point_mul((_SECP256K1_N - (z % _SECP256K1_N)) % _SECP256K1_N, _SECP256K1_G)
        Q = _point_mul(r_inv, _point_add(sR, neg_zG))  # type: ignore[arg-type]
        if Q is None:
            return None
        return secp256k1_pubkey_to_eth_address(Q)
    except Exception:
        return None


def ecrecover_personal_sign(message: str, signature_hex: str) -> Optional[str]:
    return ecrecover_digest(personal_sign_digest(message), signature_hex)


def sign_digest_secp256k1(digest32: bytes, private_key_hex: str) -> str:
    """Sign a 32-byte digest with a secp256k1 private key hex (deterministic k, low-s)."""
    sk_hex = private_key_hex[2:] if private_key_hex.startswith("0x") else private_key_hex
    priv = int(sk_hex, 16) % _SECP256K1_N
    z = int.from_bytes(digest32, "big") % _SECP256K1_N
    # Deterministic nonce via HMAC-SHA256
    k_bytes = hmac.new(priv.to_bytes(32, "big"), digest32, hashlib.sha256).digest()
    k = 1 + (int.from_bytes(k_bytes, "big") % (_SECP256K1_N - 1))
    R = _point_mul(k)
    assert R is not None
    r = R[0] % _SECP256K1_N
    s = (pow(k, -1, _SECP256K1_N) * (z + r * priv)) % _SECP256K1_N
    v = R[1] & 1
    if s > _SECP256K1_N // 2:
        s = _SECP256K1_N - s
        v ^= 1
    return "0x" + r.to_bytes(32, "big").hex() + s.to_bytes(32, "big").hex() + f"{27 + v:02x}"


def sign_personal_message(message: str, private_key_hex: str) -> str:
    return sign_digest_secp256k1(personal_sign_digest(message), private_key_hex)


# ─── EIP-712 Typed Data Hashing ───────────────────────────────────────────
def _encode_type(primary_type: str, types: Dict[str, List[Dict[str, str]]]) -> str:
    deps = set()

    def _collect(t: str) -> None:
        for f in types.get(t, []):
            ft = f["type"].rstrip("[]")
            if ft in types and ft != primary_type and ft not in deps:
                deps.add(ft)
                _collect(ft)

    _collect(primary_type)
    ordered = [primary_type] + sorted(deps)
    return "".join(
        f"{t}(" + ",".join(f"{f['type']} {f['name']}" for f in types[t]) + ")"
        for t in ordered
    )


def _type_hash(primary_type: str, types: Dict[str, List[Dict[str, str]]]) -> bytes:
    return keccak256(_encode_type(primary_type, types).encode("utf-8"))


def _encode_value(ftype: str, val: Any, types: Dict[str, List[Dict[str, str]]]) -> bytes:
    if ftype in types:
        return _hash_struct(ftype, val, types)
    if ftype == "string":
        return keccak256(str(val).encode("utf-8"))
    if ftype == "bytes":
        b = bytes.fromhex(val[2:]) if isinstance(val, str) and val.startswith("0x") else bytes(val)
        return keccak256(b)
    if ftype == "address":
        return bytes(12) + bytes.fromhex(to_checksum_address(str(val))[2:])
    if ftype == "bool":
        return (1 if val else 0).to_bytes(32, "big")
    if ftype.startswith("uint") or ftype.startswith("int"):
        signed = ftype.startswith("int")
        return int(val).to_bytes(32, "big", signed=signed)
    if ftype.startswith("bytes"):
        b = bytes.fromhex(val[2:]) if isinstance(val, str) and val.startswith("0x") else bytes(val)
        return b.ljust(32, b"\x00")[:32]
    return keccak256(str(val).encode("utf-8"))


def _hash_struct(primary_type: str, data: Dict[str, Any], types: Dict[str, List[Dict[str, str]]]) -> bytes:
    enc = bytearray(_type_hash(primary_type, types))
    for field in types[primary_type]:
        enc.extend(_encode_value(field["type"], data.get(field["name"]), types))
    return keccak256(bytes(enc))


def eip712_digest(typed_data: Dict[str, Any]) -> bytes:
    types = dict(typed_data["types"])
    if "EIP712Domain" not in types:
        domain = typed_data.get("domain", {})
        dom_fields = []
        for k, t in (("name", "string"), ("version", "string"), ("chainId", "uint256"), ("verifyingContract", "address")):
            if k in domain:
                dom_fields.append({"name": k, "type": t})
        types["EIP712Domain"] = dom_fields
    dom_hash = _hash_struct("EIP712Domain", typed_data.get("domain", {}), types)
    msg_hash = _hash_struct(typed_data["primaryType"], typed_data["message"], types)
    return keccak256(b"\x19\x01" + dom_hash + msg_hash)


def ecrecover_eip712(typed_data: Dict[str, Any], signature_hex: str) -> Optional[str]:
    return ecrecover_digest(eip712_digest(typed_data), signature_hex)


# ─── EIP-4361 (Sign-In with Ethereum / SIWE) ─────────────────────────────
def parse_siwe_message(message: str) -> Dict[str, Any]:
    lines = (message or "").splitlines()
    if len(lines) < 4 or not lines[0].endswith(" wants you to sign in with your Ethereum account:"):
        raise ValueError("INVALID_SIWE_HEADER")
    domain = lines[0][: -len(" wants you to sign in with your Ethereum account:")].strip()
    address = to_checksum_address(lines[1].strip())

    fields: Dict[str, str] = {}
    for ln in lines[2:]:
        for key in ("URI:", "Version:", "Chain ID:", "Nonce:", "Issued At:", "Expiration Time:", "Not Before:"):
            if ln.startswith(key):
                fields[key[:-1]] = ln[len(key) :].strip()
                break

    for req in ("URI", "Version", "Chain ID", "Nonce", "Issued At"):
        if req not in fields or not fields[req]:
            raise ValueError(f"MISSING_SIWE_FIELD:{req}")
    return {
        "domain": domain,
        "address": address,
        "uri": fields["URI"],
        "version": fields["Version"],
        "chain_id": int(fields["Chain ID"]),
        "nonce": fields["Nonce"],
        "issued_at": fields["Issued At"],
        "expiration_time": fields.get("Expiration Time"),
        "not_before": fields.get("Not Before"),
    }


def verify_siwe_message(
    message: str,
    signature_hex: str,
    *,
    expected_domain: Optional[str] = None,
    expected_uri: Optional[str] = None,
    expected_nonce: Optional[str] = None,
    expected_chain_id: Optional[int] = None,
    erc1271_verifier: Optional[Callable[[str, bytes, str], bool]] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    parsed = parse_siwe_message(message)
    if expected_domain and parsed["domain"] != expected_domain:
        raise PermissionError(f"SIWE_DOMAIN_MISMATCH: expected={expected_domain}, got={parsed['domain']}")
    if expected_uri and parsed["uri"] != expected_uri:
        raise PermissionError(f"SIWE_URI_MISMATCH: expected={expected_uri}, got={parsed['uri']}")
    if expected_nonce and parsed["nonce"] != expected_nonce:
        raise PermissionError("SIWE_NONCE_MISMATCH")
    if expected_chain_id is not None and parsed["chain_id"] != int(expected_chain_id):
        raise PermissionError(f"SIWE_CHAIN_ID_MISMATCH: expected={expected_chain_id}, got={parsed['chain_id']}")

    cur = now or datetime.now(timezone.utc)
    if parsed.get("expiration_time"):
        exp = datetime.fromisoformat(parsed["expiration_time"].replace("Z", "+00:00"))
        if cur > exp:
            raise PermissionError("SIWE_MESSAGE_EXPIRED")
    if parsed.get("not_before"):
        nb = datetime.fromisoformat(parsed["not_before"].replace("Z", "+00:00"))
        if cur < nb:
            raise PermissionError("SIWE_MESSAGE_NOT_YET_VALID")

    recovered = ecrecover_personal_sign(message, signature_hex)
    if recovered == parsed["address"]:
        return {**parsed, "verified": True, "auth_scheme": "EIP-4361/personal_sign"}

    if erc1271_verifier is not None:
        digest = personal_sign_digest(message)
        if erc1271_verifier(parsed["address"], digest, signature_hex):
            return {**parsed, "verified": True, "auth_scheme": "ERC-1271"}

    raise PermissionError("INVALID_WALLET_SIGNATURE")


ERC1271_MAGIC_VALUE = "0x1626ba7e"


def verify_erc1271_result(return_hex: str) -> bool:
    """Validate ERC-1271 `isValidSignature(bytes32,bytes)` magic value 0x1626ba7e."""
    clean = (return_hex or "").strip().lower()
    return clean.startswith(ERC1271_MAGIC_VALUE)
