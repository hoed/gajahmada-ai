"""
Production BIP-322 Simple Signature Verification (`gajahmada_ai/bitcoin/bip322.py`).

Pure-Python, zero-external-dependency cryptographic verifier implementing:
- BIP-173 (Bech32) & BIP-350 (Bech32m) address decoding & checksum verification
- BIP-322 tagged message hashing & virtual `to_spend` / `to_sign` transactions
- BIP-143 SegWit v0 sighash + secp256k1 ECDSA verification for **P2WPKH** (`bc1q`/`tb1q`/`bcrt1q`)
- BIP-341 Taproot key-path sighash + BIP-340 Schnorr verification for **P2TR** (`bc1p`/`tb1p`/`bcrt1p`)

Security invariants:
- Strictly fail-closed on malformed base64, invalid DER, wrong sighash, bad checksum,
  wrong network HRP, wrong address, wrong message, or unsupported script types (`P2WSH`/`P2SH`).
- Never logs or accepts private keys in verification paths.
"""
from __future__ import annotations

import base64
import hashlib
import struct
from typing import List, Optional, Tuple

from gajahmada_ai.bitcoin.models import BitcoinNetwork

# ── secp256k1 Curve Constants ─────────────────────────────────────────────────

_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
_G = (
    0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
    0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8,
)
_Point = Optional[Tuple[int, int]]


def _point_add(p1: _Point, p2: _Point) -> _Point:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2 and y1 != y2:
        return None
    if x1 == x2:
        lam = (3 * x1 * x1 * pow(2 * y1, _P - 2, _P)) % _P
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % _P, _P - 2, _P)) % _P
    x3 = (lam * lam - x1 - x2) % _P
    y3 = (lam * (x1 - x3) - y1) % _P
    return (x3, y3)


def _point_mul(k: int, p: _Point) -> _Point:
    k = k % _N
    if k == 0 or p is None:
        return None
    res: _Point = None
    addend: _Point = p
    while k:
        if k & 1:
            res = _point_add(res, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return res


def _lift_x(x: int) -> _Point:
    """BIP-340 lift_x: return curve point with even Y for x-coordinate `x`, or None."""
    if x < 0 or x >= _P:
        return None
    c = (pow(x, 3, _P) + 7) % _P
    y = pow(c, (_P + 1) // 4, _P)
    if pow(y, 2, _P) != c:
        return None
    return (x, y if (y % 2 == 0) else (_P - y))


def _decompress_pubkey(pub: bytes) -> _Point:
    if len(pub) != 33 or pub[0] not in (0x02, 0x03):
        return None
    x = int.from_bytes(pub[1:], "big")
    pt = _lift_x(x)
    if pt is None:
        return None
    px, py = pt
    want_odd = pub[0] == 0x03
    if (py % 2 == 1) != want_odd:
        py = _P - py
    return (px, py)


# ── Hash Primitives ───────────────────────────────────────────────────────────

def _sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _dsha256(data: bytes) -> bytes:
    return _sha256(_sha256(data))


def _tagged_hash(tag: str, msg: bytes) -> bytes:
    th = _sha256(tag.encode("utf-8"))
    return _sha256(th + th + msg)


def _ripemd160(data: bytes) -> bytes:
    try:
        h = hashlib.new("ripemd160")
        h.update(data)
        return h.digest()
    except ValueError:
        # Pure-Python RIPEMD-160 fallback (OpenSSL 3 without legacy provider)
        return _ripemd160_pure(data)


def _ripemd160_pure(msg: bytes) -> bytes:
    def rol(x: int, n: int) -> int:
        return ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF

    def f(j: int, x: int, y: int, z: int) -> int:
        if j < 16:
            return x ^ y ^ z
        if j < 32:
            return (x & y) | (~x & z)
        if j < 48:
            return (x | ~y) ^ z
        if j < 64:
            return (x & z) | (y & ~z)
        return x ^ (y | ~z)

    r1 = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15, 7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8, 3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12, 1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2, 4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13]
    r2 = [5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12, 6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2, 15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13, 8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14, 12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11]
    s1 = [11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8, 7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12, 11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5, 11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12, 9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6]
    s2 = [8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6, 9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11, 9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5, 15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8, 8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11]
    k1 = [0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E]
    k2 = [0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0x00000000]

    bit_len = len(msg) * 8
    padded = msg + b"\x80" + b"\x00" * ((55 - len(msg)) % 64) + struct.pack("<Q", bit_len)
    h = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0]
    for i in range(0, len(padded), 64):
        x = list(struct.unpack("<16I", padded[i : i + 64]))
        al, bl, cl, dl, el = h
        ar, br, cr, dr, er = h
        for j in range(80):
            t = (al + f(j, bl, cl, dl) + x[r1[j]] + k1[j // 16]) & 0xFFFFFFFF
            t = (rol(t, s1[j]) + el) & 0xFFFFFFFF
            al, el, dl, cl, bl = el, dl, rol(cl, 10), bl, t
            t = (ar + f(79 - j, br, cr, dr) + x[r2[j]] + k2[j // 16]) & 0xFFFFFFFF
            t = (rol(t, s2[j]) + er) & 0xFFFFFFFF
            ar, er, dr, cr, br = er, dr, rol(cr, 10), br, t
        t = (h[1] + cl + dr) & 0xFFFFFFFF
        h[1] = (h[2] + dl + er) & 0xFFFFFFFF
        h[2] = (h[3] + el + ar) & 0xFFFFFFFF
        h[3] = (h[4] + al + br) & 0xFFFFFFFF
        h[4] = (h[0] + bl + cr) & 0xFFFFFFFF
        h[0] = t
    return struct.pack("<5I", *h)


def hash160(data: bytes) -> bytes:
    return _ripemd160(_sha256(data))


# ── Bech32 / Bech32m Decoder (BIP-173 & BIP-350) ──────────────────────────────

_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_BECH32_CONST = 1
_BECH32M_CONST = 0x2BC830A3


def _bech32_polymod(values: List[int]) -> int:
    gen = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)
    chk = 1
    for v in values:
        b = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ v
        for i in range(5):
            chk ^= gen[i] if ((b >> i) & 1) else 0
    return chk


def _bech32_hrp_expand(hrp: str) -> List[int]:
    return [ord(x) >> 5 for x in hrp] + [0] + [ord(x) & 31 for x in hrp]


def _convertbits(data: List[int], frombits: int, tobits: int, pad: bool = True) -> Optional[List[int]]:
    acc = 0
    bits = 0
    ret: List[int] = []
    maxv = (1 << tobits) - 1
    max_acc = (1 << (frombits + tobits - 1)) - 1
    for value in data:
        if value < 0 or (value >> frombits):
            return None
        acc = ((acc << frombits) | value) & max_acc
        bits += frombits
        while bits >= tobits:
            bits -= tobits
            ret.append((acc >> bits) & maxv)
    if pad:
        if bits:
            ret.append((acc << (tobits - bits)) & maxv)
    elif bits >= frombits or ((acc << (tobits - bits)) & maxv):
        return None
    return ret


def decode_segwit_address(address: str) -> Tuple[str, int, bytes]:
    """Decode & verify Bech32/Bech32m SegWit address -> `(hrp, witver, witprog)`."""
    if not address or (address.lower() != address and address.upper() != address):
        raise ValueError("Mixed-case or empty Bech32 address.")
    addr = address.lower()
    pos = addr.rfind("1")
    if pos < 1 or pos + 7 > len(addr) or len(addr) > 90:
        raise ValueError("Invalid Bech32 separator or length.")
    hrp = addr[:pos]
    data_part = addr[pos + 1 :]
    if not all(c in _CHARSET for c in data_part):
        raise ValueError("Invalid Bech32 character.")
    data = [_CHARSET.find(c) for c in data_part]
    spec = _bech32_polymod(_bech32_hrp_expand(hrp) + data)
    if spec not in (_BECH32_CONST, _BECH32M_CONST):
        raise ValueError("Invalid Bech32/Bech32m checksum.")
    witver = data[0]
    if witver > 16:
        raise ValueError("Invalid witness version.")
    if witver == 0 and spec != _BECH32_CONST:
        raise ValueError("Witness v0 must use Bech32 encoding.")
    if witver != 0 and spec != _BECH32M_CONST:
        raise ValueError("Witness v1+ must use Bech32m encoding.")
    decoded = _convertbits(data[1:-6], 5, 8, pad=False)
    if decoded is None or len(decoded) < 2 or len(decoded) > 40:
        raise ValueError("Invalid witness program length.")
    prog = bytes(decoded)
    if witver == 0 and len(prog) not in (20, 32):
        raise ValueError("Witness v0 program must be 20 or 32 bytes.")
    if witver == 1 and len(prog) != 32:
        raise ValueError("Witness v1 (Taproot) program must be 32 bytes.")
    return hrp, witver, prog


def encode_segwit_address(hrp: str, witver: int, witprog: bytes) -> str:
    """Encode SegWit address (Bech32 for v0, Bech32m for v1+)."""
    conv = _convertbits(list(witprog), 8, 5, pad=True)
    if conv is None:
        raise ValueError("Invalid witness program.")
    data = [witver] + conv
    spec = _BECH32_CONST if witver == 0 else _BECH32M_CONST
    polymod = _bech32_polymod(_bech32_hrp_expand(hrp) + data + [0, 0, 0, 0, 0, 0]) ^ spec
    checksum = [(polymod >> 5 * (5 - i)) & 31 for i in range(6)]
    return hrp + "1" + "".join(_CHARSET[d] for d in data + checksum)


_NETWORK_HRPS = {
    BitcoinNetwork.MAINNET: "bc",
    BitcoinNetwork.TESTNET: "tb",
    BitcoinNetwork.SIGNET: "tb",
    BitcoinNetwork.REGTEST: "bcrt",
}


# ── VarInt, DER & Witness Serialization ───────────────────────────────────────

def _encode_varint(n: int) -> bytes:
    if n < 0xFD:
        return bytes([n])
    if n <= 0xFFFF:
        return b"\xfd" + struct.pack("<H", n)
    if n <= 0xFFFFFFFF:
        return b"\xfe" + struct.pack("<I", n)
    return b"\xff" + struct.pack("<Q", n)


def _read_varint(buf: bytes, offset: int) -> Tuple[int, int]:
    if offset >= len(buf):
        raise ValueError("Unexpected EOF reading varint.")
    first = buf[offset]
    if first < 0xFD:
        return first, offset + 1
    if first == 0xFD:
        if offset + 3 > len(buf):
            raise ValueError("Unexpected EOF reading 2-byte varint.")
        return struct.unpack_from("<H", buf, offset + 1)[0], offset + 3
    if first == 0xFE:
        if offset + 5 > len(buf):
            raise ValueError("Unexpected EOF reading 4-byte varint.")
        return struct.unpack_from("<I", buf, offset + 1)[0], offset + 5
    if offset + 9 > len(buf):
        raise ValueError("Unexpected EOF reading 8-byte varint.")
    return struct.unpack_from("<Q", buf, offset + 1)[0], offset + 9


def _parse_witness_stack(sig_b64: str) -> List[bytes]:
    try:
        raw = base64.b64decode(sig_b64.strip(), validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 BIP-322 signature.") from exc
    if not raw:
        raise ValueError("Empty BIP-322 witness stack.")
    count, off = _read_varint(raw, 0)
    if count == 0 or count > 16:
        raise ValueError("Invalid witness stack item count.")
    items: List[bytes] = []
    for _ in range(count):
        item_len, off = _read_varint(raw, off)
        if off + item_len > len(raw):
            raise ValueError("Truncated witness item.")
        items.append(raw[off : off + item_len])
        off += item_len
    if off != len(raw):
        raise ValueError("Trailing bytes in BIP-322 witness stack.")
    return items


def _parse_der_sig(der: bytes) -> Tuple[int, int]:
    if len(der) < 8 or der[0] != 0x30 or der[1] != len(der) - 2:
        raise ValueError("Malformed DER signature envelope.")
    idx = 2
    if der[idx] != 0x02:
        raise ValueError("Missing DER integer tag for r.")
    r_len = der[idx + 1]
    idx += 2
    if r_len == 0 or idx + r_len > len(der):
        raise ValueError("Invalid DER r length.")
    r_bytes = der[idx : idx + r_len]
    idx += r_len
    if idx >= len(der) or der[idx] != 0x02:
        raise ValueError("Missing DER integer tag for s.")
    s_len = der[idx + 1]
    idx += 2
    if s_len == 0 or idx + s_len != len(der):
        raise ValueError("Invalid DER s length.")
    s_bytes = der[idx : idx + s_len]
    r = int.from_bytes(r_bytes, "big")
    s = int.from_bytes(s_bytes, "big")
    if not (1 <= r < _N and 1 <= s < _N):
        raise ValueError("DER (r, s) out of curve order range.")
    return r, s


# ── BIP-322 Virtual Transactions & Sighashes ──────────────────────────────────

def _build_to_spend_txid(message: str, script_pubkey: bytes) -> bytes:
    msg_hash = _tagged_hash("BIP0322-signed-message", message.encode("utf-8"))
    script_sig = b"\x00\x20" + msg_hash
    to_spend = (
        struct.pack("<I", 0)                       # nVersion = 0
        + b"\x01"                                  # 1 input
        + (b"\x00" * 32)                           # prevout txid = 0x00*32
        + struct.pack("<I", 0xFFFFFFFF)            # prevout vout = 0xffffffff
        + _encode_varint(len(script_sig)) + script_sig
        + struct.pack("<I", 0)                     # nSequence = 0
        + b"\x01"                                  # 1 output
        + struct.pack("<Q", 0)                     # value = 0
        + _encode_varint(len(script_pubkey)) + script_pubkey
        + struct.pack("<I", 0)                     # nLockTime = 0
    )
    return _dsha256(to_spend)


def bip322_p2wpkh_sighash(message: str, witprog20: bytes) -> bytes:
    """Compute exact BIP-143 SegWit v0 sighash (SIGHASH_ALL) for BIP-322 `to_sign`."""
    script_pubkey = b"\x00\x14" + witprog20
    to_spend_txid = _build_to_spend_txid(message, script_pubkey)
    outpoint = to_spend_txid + struct.pack("<I", 0)
    hash_prevouts = _dsha256(outpoint)
    hash_sequence = _dsha256(struct.pack("<I", 0))
    op_return_output = struct.pack("<Q", 0) + b"\x01\x6a"
    hash_outputs = _dsha256(op_return_output)
    script_code = b"\x19\x76\xa9\x14" + witprog20 + b"\x88\xac"

    preimage = (
        struct.pack("<I", 0)     # nVersion
        + hash_prevouts
        + hash_sequence
        + outpoint
        + script_code
        + struct.pack("<Q", 0)   # amount = 0
        + struct.pack("<I", 0)   # nSequence = 0
        + hash_outputs
        + struct.pack("<I", 0)   # nLockTime = 0
        + struct.pack("<I", 1)   # nHashType = SIGHASH_ALL (1)
    )
    return _dsha256(preimage)


def bip322_p2tr_sighash(message: str, witprog32: bytes, hash_type: int = 0x00) -> bytes:
    """Compute exact BIP-341 Taproot key-path sighash for BIP-322 `to_sign`."""
    if hash_type not in (0x00, 0x01):
        raise ValueError(f"Unsupported Taproot sighash type: {hash_type}")
    script_pubkey = b"\x51\x20" + witprog32
    to_spend_txid = _build_to_spend_txid(message, script_pubkey)
    outpoint = to_spend_txid + struct.pack("<I", 0)
    sha_prevouts = _sha256(outpoint)
    sha_amounts = _sha256(struct.pack("<Q", 0))
    sha_scriptpubkeys = _sha256(_encode_varint(len(script_pubkey)) + script_pubkey)
    sha_sequences = _sha256(struct.pack("<I", 0))
    sha_outputs = _sha256(struct.pack("<Q", 0) + b"\x01\x6a")

    sig_msg = (
        b"\x00"                     # epoch 0
        + bytes([hash_type])        # hash_type
        + struct.pack("<I", 0)      # nVersion
        + struct.pack("<I", 0)      # nLockTime
        + sha_prevouts
        + sha_amounts
        + sha_scriptpubkeys
        + sha_sequences
        + sha_outputs
        + b"\x00"                   # spend_type = 0 (key-path, no annex)
        + struct.pack("<I", 0)      # input_index = 0
    )
    return _tagged_hash("TapSighash", sig_msg)


# ── ECDSA & BIP-340 Schnorr Verification ──────────────────────────────────────

def _verify_ecdsa_secp256k1(msg_hash32: bytes, r: int, s: int, pubkey_pt: Tuple[int, int]) -> bool:
    if not (1 <= r < _N and 1 <= s < _N):
        return False
    z = int.from_bytes(msg_hash32, "big")
    w = pow(s, _N - 2, _N)
    u1 = (z * w) % _N
    u2 = (r * w) % _N
    pt = _point_add(_point_mul(u1, _G), _point_mul(u2, pubkey_pt))
    if pt is None:
        return False
    return (pt[0] % _N) == r


def _verify_schnorr_bip340(msg_hash32: bytes, sig64: bytes, pubkey_x32: bytes) -> bool:
    if len(sig64) != 64 or len(pubkey_x32) != 32:
        return False
    px = int.from_bytes(pubkey_x32, "big")
    P = _lift_x(px)
    if P is None:
        return False
    rx = int.from_bytes(sig64[:32], "big")
    s = int.from_bytes(sig64[32:], "big")
    if rx >= _P or s >= _N:
        return False
    e = int.from_bytes(_tagged_hash("BIP0340/challenge", sig64[:32] + pubkey_x32 + msg_hash32), "big") % _N
    # R = s*G - e*P = s*G + (N - e)*P
    neg_eP = _point_mul((_N - e) % _N, P)
    R = _point_add(_point_mul(s, _G), neg_eP)
    if R is None:
        return False
    return (R[1] % 2 == 0) and (R[0] == rx)


# ── Public Production Verifier Entrypoint ─────────────────────────────────────

def verify_bip322_simple(
    address: str,
    message: str,
    signature_b64: str,
    *,
    expected_network: Optional[BitcoinNetwork] = None,
) -> Tuple[bool, str]:
    """
    Verify a BIP-322 Simple proof for P2WPKH (`v0`) or P2TR (`v1`).

    Returns `(is_valid, reason)`. Strictly fail-closed on any malformed or unsupported input.
    """
    try:
        hrp, witver, witprog = decode_segwit_address(address.strip())
    except ValueError as exc:
        return False, f"INVALID_SEGWIT_ADDRESS:{exc}"

    if expected_network is not None:
        want_hrp = _NETWORK_HRPS.get(expected_network)
        if hrp != want_hrp:
            return False, f"NETWORK_HRP_MISMATCH:expected={want_hrp},got={hrp}"

    try:
        stack = _parse_witness_stack(signature_b64)
    except ValueError as exc:
        return False, f"MALFORMED_BIP322_SIGNATURE:{exc}"

    # P2WPKH (SegWit v0, 20-byte pubkey hash)
    if witver == 0 and len(witprog) == 20:
        if len(stack) != 2:
            return False, "INVALID_P2WPKH_WITNESS_STACK_LEN"
        sig_bytes, pub_bytes = stack[0], stack[1]
        if len(sig_bytes) < 9 or sig_bytes[-1] != 0x01:
            return False, "INVALID_P2WPKH_SIGHASH_TYPE"
        pub_pt = _decompress_pubkey(pub_bytes)
        if pub_pt is None or hash160(pub_bytes) != witprog:
            return False, "P2WPKH_PUBKEY_HASH_MISMATCH"
        try:
            r, s = _parse_der_sig(sig_bytes[:-1])
        except ValueError as exc:
            return False, f"INVALID_DER_SIGNATURE:{exc}"
        sighash = bip322_p2wpkh_sighash(message, witprog)
        if _verify_ecdsa_secp256k1(sighash, r, s, pub_pt):
            return True, "VERIFIED_BIP322_P2WPKH"
        return False, "INVALID_BIP322_P2WPKH_SIGNATURE"

    # P2TR (SegWit v1 Taproot, 32-byte x-only pubkey)
    if witver == 1 and len(witprog) == 32:
        if len(stack) != 1:
            return False, "INVALID_P2TR_WITNESS_STACK_LEN"
        sig_bytes = stack[0]
        if len(sig_bytes) == 64:
            hash_type = 0x00
            sig64 = sig_bytes
        elif len(sig_bytes) == 65 and sig_bytes[64] == 0x01:
            hash_type = 0x01
            sig64 = sig_bytes[:64]
        else:
            return False, "INVALID_P2TR_SIGNATURE_LENGTH_OR_HASHTYPE"
        sighash = bip322_p2tr_sighash(message, witprog, hash_type=hash_type)
        if _verify_schnorr_bip340(sighash, sig64, witprog):
            return True, "VERIFIED_BIP322_P2TR"
        return False, "INVALID_BIP322_P2TR_SIGNATURE"

    return False, f"UNSUPPORTED_BIP322_WITNESS_TYPE:v{witver}_len{len(witprog)}"
