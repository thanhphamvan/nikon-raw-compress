"""Lossless (byte-exact) recompression of Nikon lossless-compressed 14-bit NEF files (tested on Nikon Z 8).

compress():   decode Nikon's Huffman raw strip back to the 14-bit sensor values, then
              - pixels: per-CFA-plane LS prediction (classed by brightness x texture, using already-coded planes)
                + context-adaptive binary arithmetic coding (two averaged models, per-context bias correction)
              - every embedded JPEG (previews, thumbnails): lossless JPEG-XL transcode
              - remaining metadata: lzma
decompress(): reverse, re-encoding the Nikon Huffman stream bit-exactly.
compress() verifies its own output decodes to the original; otherwise it stores plain lzma.
"""

import json
import lzma
import struct
from pathlib import Path

import imagecodecs as ic
import numba
import numpy as np

MAGIC = b"NEFZ1"
# dcraw/LibRaw nikon_tree[5]: 14-bit lossless (code-length counts, symbols)
COUNTS = [0, 1, 4, 2, 2, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0]
SYMS = [7, 6, 8, 5, 9, 4, 10, 3, 11, 12, 2, 0, 1, 13, 14]


def _tables():
    lut_sym = np.zeros(1 << 16, np.uint8)
    lut_len = np.zeros(1 << 16, np.uint8)
    enc_code = np.zeros(16, np.uint32)
    enc_len = np.zeros(16, np.uint8)
    code, k = 0, 0
    for length in range(1, 17):
        for _ in range(COUNTS[length - 1]):
            s = SYMS[k]
            k += 1
            lut_sym[code << (16 - length):(code + 1) << (16 - length)] = s
            lut_len[code << (16 - length):(code + 1) << (16 - length)] = length
            enc_code[s], enc_len[s] = code, length
            code += 1
        code <<= 1
    return lut_sym, lut_len, enc_code, enc_len


LUT_SYM, LUT_LEN, ENC_CODE, ENC_LEN = _tables()


@numba.njit(cache=True)
def _huff_decode(buf, h, w, vp, lut_sym, lut_len):
    out = np.empty((h, w), np.uint16)
    vpred = vp.copy()
    acc = np.uint64(0)
    nb, pos, n, hp0, hp1 = 0, 0, buf.size, 0, 0
    for r in range(h):
        for c in range(w):
            while nb <= 48:
                acc = (acc << np.uint64(8)) | np.uint64(buf[pos] if pos < n else 0)
                pos += 1
                nb += 8
            peek = int((acc >> np.uint64(nb - 16)) & np.uint64(0xFFFF))
            ln = int(lut_sym[peek])
            nb -= int(lut_len[peek])
            d = 0
            if ln:
                d = int((acc >> np.uint64(nb - ln)) & np.uint64((1 << ln) - 1))
                nb -= ln
                if d < (1 << (ln - 1)):
                    d -= (1 << ln) - 1
            if c < 2:
                vpred[(r & 1) * 2 + c] += d
                v = vpred[(r & 1) * 2 + c]
                if c == 0:
                    hp0 = v
                else:
                    hp1 = v
            elif c & 1:
                hp1 += d
                v = hp1
            else:
                hp0 += d
                v = hp0
            if v < 0 or v > 0xFFFF:
                return out, -1  # not representable -> caller falls back
            out[r, c] = v
    return out, pos * 8 - nb


@numba.njit(cache=True)
def _huff_encode(img, vp, enc_code, enc_len):
    h, w = img.shape
    out = np.empty(h * w * 4 + 16, np.uint8)
    vpred = vp.copy()
    acc = np.uint64(0)
    nb, pos, hp0, hp1 = 0, 0, 0, 0
    for r in range(h):
        for c in range(w):
            v = int(img[r, c])
            if c < 2:
                d = v - vpred[(r & 1) * 2 + c]
                vpred[(r & 1) * 2 + c] = v
            elif c & 1:
                d = v - hp1
            else:
                d = v - hp0
            if c & 1:
                hp1 = v
            else:
                hp0 = v
            a = d if d >= 0 else -d
            ln = 0
            while a:
                ln += 1
                a >>= 1
            bits = d if d >= 0 else d + (1 << ln) - 1
            acc = (acc << np.uint64(enc_len[ln])) | np.uint64(enc_code[ln])
            nb += int(enc_len[ln])
            acc = (acc << np.uint64(ln)) | np.uint64(bits)
            nb += ln
            while nb >= 8:
                nb -= 8
                out[pos] = (acc >> np.uint64(nb)) & np.uint64(0xFF)
                pos += 1
    return out[:pos]  # trailing partial byte is restored from the stored tail


# --- Pixel coder: LS prediction (own causal neighbours + earlier CFA planes) + context-adaptive binary arithmetic coding
PAD = 3
SAME = np.array([(dy, dx) for dy in (-2, -1, 0) for dx in range(-2, 3) if dy < 0 or dx < 0], np.int64)
PREV = np.array([(dy, dx) for dy in range(-2, 3) for dx in range(-2, 3)], np.int64)
WSH, NA, NB = 11, 64, 26  # weight fixed-point shift, activity buckets, brightness buckets
NCB, NCA = 10, 8  # predictor classes: brightness x texture, each with its own LS weights
ORDER = (1, 2, 3, 0)  # CFA plane coding order (index = 2*row_parity + col_parity): greens first
RT = np.array([int(65536 / (n + 1.6)) for n in range(384)], np.int64)  # adaptation rate 1/(n+1.6), floor 1/384


@numba.njit(inline="always")
def _bitlen(v):
    n = 0
    while v:
        n += 1
        v >>= 1
    return n


@numba.njit(inline="always")
def _pfeat(pp, k, y, x):
    """Predictor-class features from already-decoded pixels: (brightness bucket, texture relative to noise)."""
    bm = max((pp[k, y, x - 1] + pp[k, y - 1, x]) // 2 - 1000, 0)
    cb = min(max(_bitlen(bm) - 3, 0), NCB - 1)
    g = abs(pp[k, y, x - 1] - pp[k, y, x - 2]) + abs(pp[k, y - 1, x] - pp[k, y - 2, x]) + abs(pp[k, y - 1, x - 1] - pp[k, y - 1, x + 1])
    if k:
        gq = 0
        for q in range(k):
            gq += abs(pp[q, y, x - 1] - pp[q, y, x + 1]) + abs(pp[q, y - 1, x] - pp[q, y + 1, x])
        g += gq * 3 // (2 * k)
    return cb, (g * g * 256) // (bm + 100)


@numba.njit(cache=True)
def _sample_feats(pp, k, ys, xs):
    cb, rel = np.empty(ys.size, np.int64), np.empty(ys.size, np.int64)
    for i in range(ys.size):
        cb[i], rel[i] = _pfeat(pp, k, ys[i], xs[i])
    return cb, rel


def _fit_weights(pp, k, n=2000000):
    """Per-class least-squares predictor weights for plane k as fixed-point ints (last = bias), + texture thresholds."""
    _, hp, wp = pp.shape
    rng = np.random.default_rng(k)
    ys, xs = rng.integers(PAD, hp - PAD, n), rng.integers(PAD, wp - PAD, n)
    cols = [pp[k, ys + dy, xs + dx] for dy, dx in SAME]
    cols += [pp[q, ys + dy, xs + dx] for q in range(k) for dy, dx in PREV]
    a = np.stack(cols + [np.ones(n)], 1).astype(np.float64)
    v = pp[k, ys, xs].astype(np.float64)
    cb, rel = _sample_feats(pp, k, ys, xs)
    th = np.quantile(rel, np.linspace(0, 1, NCA + 1)[1:-1]).astype(np.int64)
    cls = cb * NCA + np.searchsorted(th, rel, side="right")
    w_all = np.linalg.lstsq(a, v, rcond=None)[0]
    w = np.empty((NCB * NCA, a.shape[1]))
    for c in range(NCB * NCA):
        s = cls == c
        w[c] = np.linalg.lstsq(a[s], v[s], rcond=None)[0] if s.sum() > 20 * a.shape[1] else w_all
    return np.round(w * (1 << WSH)).astype(np.int64), th


@numba.njit(inline="always")
def _upd(y, pr, i, cnt):
    if y:
        pr[i] += ((65536 - pr[i]) * RT[cnt[i]]) >> 16
    else:
        pr[i] -= (pr[i] * RT[cnt[i]]) >> 16
    if cnt[i] < RT.size - 1:
        cnt[i] += 1


@numba.njit(inline="always")
def _bit(enc, y, pr, i, st, buf, cnt, pr2, i2, cnt2):
    """Code one binary decision, P(y==1) = average of adaptive 16-bit models pr[i] and (if i2 >= 0) pr2[i2].
    st = [x1, x2, x, pos] is the arithmetic coder state."""
    p = min(max((pr[i] + pr2[i2]) >> 5 if i2 >= 0 else pr[i] >> 4, 1), 4095)
    x1, x2 = st[0], st[1]
    xmid = x1 + ((x2 - x1) >> 12) * p
    if not enc:
        y = 1 if st[2] <= xmid else 0
    if y:
        x2 = xmid
    else:
        x1 = xmid + 1
    _upd(y, pr, i, cnt)
    if i2 >= 0:
        _upd(y, pr2, i2, cnt2)
    while ((x1 ^ x2) & 0xFF000000) == 0:
        if enc:
            if st[3] < buf.size:
                buf[st[3]] = x2 >> 24
        else:
            st[2] = ((st[2] << 8) & 0xFFFFFFFF) | (buf[st[3]] if st[3] < buf.size else 0)
        st[3] += 1
        x1 = (x1 << 8) & 0xFFFFFFFF
        x2 = ((x2 << 8) & 0xFFFFFFFF) | 255
    st[0], st[1] = x1, x2
    return y


@numba.njit(cache=True)
def _code_plane(enc, pp, k, w, th, buf, rra):
    """enc=1: encode plane k of padded planes pp into buf, return byte count. enc=0: decode buf into pp[k]."""
    _, hp, wp = pp.shape
    rr = rra[k]  # |residual| per pixel, used as context by later pixels and planes
    pt = np.full(NA * NB * 20, 32768, np.int64)
    pm = np.full(NA * NB * 20 * 4, 32768, np.int64)
    pr = np.full(20 * 20, 32768, np.int64)
    ps = np.full(1, 32768, np.int64)
    c_pt, c_pm = np.zeros(pt.size, np.int64), np.zeros(pm.size, np.int64)
    c_pr, c_ps = np.zeros(pr.size, np.int64), np.zeros(1, np.int64)
    n2 = NCA * NB * 16  # second model context: texture class x brightness x coarse activity
    pt2, c_pt2 = np.full(n2 * 20, 32768, np.int64), np.zeros(n2 * 20, np.int64)
    pm2, c_pm2 = np.full(n2 * 20 * 4, 32768, np.int64), np.zeros(n2 * 20 * 4, np.int64)
    bsum, bcnt = np.zeros(NA * NB, np.int64), np.zeros(NA * NB, np.int64)
    st = np.zeros(4, np.int64)
    st[1] = 0xFFFFFFFF
    if not enc:
        for _ in range(4):
            st[2] = (st[2] << 8) | (buf[st[3]] if st[3] < buf.size else 0)
            st[3] += 1
    for y in range(PAD, hp - PAD):
        for x in range(PAD, wp - PAD):
            cb, rel = _pfeat(pp, k, y, x)
            c = 0
            while c < th.size and rel >= th[c]:
                c += 1
            wc = w[cb * NCA + c]
            acc = wc[wc.size - 1]
            for f in range(SAME.shape[0]):
                acc += wc[f] * pp[k, y + SAME[f, 0], x + SAME[f, 1]]
            f = SAME.shape[0]
            for q in range(k):
                for g in range(PREV.shape[0]):
                    acc += wc[f] * pp[q, y + PREV[g, 0], x + PREV[g, 1]]
                    f += 1
            pred = min(max((acc + (1 << (WSH - 1))) >> WSH, 0), 65535)
            # context: local residual activity (own plane + earlier planes) x brightness
            a = 2 * rr[y, x - 1] + 2 * rr[y - 1, x] + rr[y - 1, x - 1] + rr[y - 1, x + 1] + rr[y, x - 2] + rr[y - 2, x]
            if k:
                cs = 0
                for q in range(k):
                    cs += 2 * rra[q, y, x] + rra[q, y, x + 1] + rra[q, y + 1, x] + rra[q, y - 1, x] + rra[q, y, x - 1]
                a += (cs * 4) // (3 * k)
            bl, t_ = 0, a
            while t_:
                bl += 1
                t_ >>= 1
            ai = min(4 * bl + ((a >> (bl - 3)) & 3 if bl >= 3 else 0), NA - 1)
            b, bl2 = max(pred - 1000, 0), 0
            t_ = b
            while t_:
                bl2 += 1
                t_ >>= 1
            bb = min(2 * bl2 + ((b >> (bl2 - 2)) & 1 if bl2 >= 2 else 0), NB - 1)
            ctx = ai * NB + bb
            p0 = pred  # CALIC-style per-context bias correction
            if bcnt[ctx]:
                bs, bc = bsum[ctx], bcnt[ctx]
                pred += (bs + bc // 2) // bc if bs >= 0 else -((-bs + bc // 2) // bc)
            e, m, t = 0, 0, 0
            if enc:
                e = pp[k, y, x] - pred
                m = abs(e)
                t_ = m
                while t_:
                    t += 1
                    t_ >>= 1
            ctx2 = (c * NB + bb) * 16 + ai // 4
            j = 0  # bit length of |e|, unary
            while _bit(enc, 1 if t > j else 0, pt, ctx * 20 + j, st, buf, c_pt, pt2, ctx2 * 20 + j, c_pt2):
                j += 1
            t = j
            mm = m if enc else (1 << (t - 1) if t else 0)
            node = 1
            for pos in range(t - 2, -1, -1):  # bits below the leading one: top 2 contexted, rest by position
                bt = (mm >> pos) & 1 if enc else 0
                if node < 4:
                    bt = _bit(enc, bt, pm, (ctx * 20 + t) * 4 + node, st, buf, c_pm, pm2, (ctx2 * 20 + t) * 4 + node, c_pm2)
                    node = node * 2 + bt
                else:
                    bt = _bit(enc, bt, pr, t * 20 + pos, st, buf, c_pr, pr, -1, c_pr)
                mm |= bt << pos
            m = mm
            if m:
                e = -m if _bit(enc, 1 if e < 0 else 0, ps, 0, st, buf, c_ps, ps, -1, c_ps) else m
            if not enc:
                pp[k, y, x] = pred + e
            rr[y, x] = m
            bsum[ctx] += pp[k, y, x] - p0
            bcnt[ctx] += 1
            if bcnt[ctx] >= 1024:
                bsum[ctx] //= 2
                bcnt[ctx] //= 2
    if enc:
        for s in (24, 16, 8, 0):
            if st[3] < buf.size:
                buf[st[3]] = (st[0] >> s) & 255
            st[3] += 1
    return st[3]


def _encode_pixels(img):
    h, w = img.shape
    pp = np.full((4, h // 2 + 2 * PAD, w // 2 + 2 * PAD), 1024, np.int32)
    for k in range(4):
        pp[k, PAD:-PAD, PAD:-PAD] = img[ORDER[k] >> 1::2, ORDER[k] & 1::2]
    rra = np.zeros(pp.shape, np.int32)
    weights, blobs = [], []
    for k in range(4):
        wk, th = _fit_weights(pp, k)
        buf = np.empty(pp[k].size * 5, np.uint8)
        n = _code_plane(1, pp, k, wk, th, buf, rra)
        assert n <= buf.size
        weights.append([wk.tolist(), th.tolist()])
        blobs.append(buf[:n].tobytes())
    return weights, blobs


def _decode_pixels(h, w, weights, blobs):
    pp = np.full((4, h // 2 + 2 * PAD, w // 2 + 2 * PAD), 1024, np.int32)
    rra = np.zeros(pp.shape, np.int32)
    img = np.empty((h, w), np.uint16)
    for k in range(4):
        wk, th = (np.array(v, np.int64) for v in weights[k])
        _code_plane(0, pp, k, wk, th, np.frombuffer(blobs[k], np.uint8).copy(), rra)
        img[ORDER[k] >> 1::2, ORDER[k] & 1::2] = pp[k, PAD:-PAD, PAD:-PAD]
    return img


def _ifd(f, off, end="<"):
    """Return {tag: (type, count, value_or_offset, entry_value_pos)} and next-IFD offset."""
    n = struct.unpack_from(end + "H", f, off)[0]
    tags = {}
    for i in range(n):
        tag, typ, cnt, val = struct.unpack_from(end + "HHII", f, off + 2 + 12 * i)
        tags[tag] = (typ, cnt, val, off + 2 + 12 * i + 8)
    return tags, struct.unpack_from(end + "I", f, off + 2 + 12 * n)[0]


def _parse(f):
    """Locate the Nikon raw strip, its decoder params, and embedded JPEGs. Raises on anything unexpected."""
    assert f[:4] == b"II*\x00"
    ifd0, _ = _ifd(f, 8)
    _, cnt, val, p = ifd0[0x14A]
    subs = struct.unpack_from("<%dI" % cnt, f, val if cnt > 1 else p)
    raw = None
    for s in subs:
        t, _ = _ifd(f, s)
        if t.get(0x103, (0, 0, 0))[2] == 34713 and (raw is None or t[0x117][2] > raw[0x117][2]):
            raw = t  # largest one; a small 12-bit thumbnail uses the same compression id
    assert raw and raw[0x102][2] == 14 and raw[0x116][2] == raw[0x101][2]
    h, w = raw[0x101][2], raw[0x100][2]
    off, size = raw[0x111][2], raw[0x117][2]
    exif, _ = _ifd(f, ifd0[0x8769][2])
    mn = exif[0x927C][2]
    assert f[mn:mn + 6] == b"Nikon\x00" and f[mn + 10:mn + 12] == b"II"
    base = mn + 10
    mtags, _ = _ifd(f, base + struct.unpack_from("<I", f, base + 4)[0])
    meta = base + mtags[0x96][2]
    assert f[meta] == 0x46  # 14-bit lossless tree, no curve, no split
    vpred = list(struct.unpack_from("<4h", f, meta + 2))
    return h, w, off, size, vpred


def _compress_fast(f):
    h, w, off, size, vpred = _parse(f)
    vp = np.array(vpred, np.int32)
    img, nbits = _huff_decode(np.frombuffer(f, np.uint8, size, off), h, w, vp, LUT_SYM, LUT_LEN)
    assert nbits > 0 and (nbits + 7) // 8 <= size
    full = nbits // 8
    tail = f[off + full:off + size]
    assert _huff_encode(img, vp, ENC_CODE, ENC_LEN).tobytes() == f[off:off + full]
    assert h % 2 == 0 and w % 2 == 0
    weights, planes = _encode_pixels(img)

    # embedded JPEGs (previews, makernote/EXIF thumbnails): found by SOI..EOI markers, kept only if
    # the JPEG-XL transcode restores them exactly
    found = [(off, size, "raw")]
    for lo, hi in ((0, off), (off + size, len(f))):
        o = f.find(b"\xff\xd8\xff", lo, hi)
        while o >= 0:
            e = f.find(b"\xff\xd9", o, hi)
            if e < 0:
                break
            jpg = f[o:e + 2]
            try:
                jxl = ic.jpegxl_encode_jpeg(jpg)
                if ic.jpegxl_decode_jpeg(jxl) == jpg and len(jxl) < len(jpg):
                    found.append((o, len(jpg), jxl))
            except Exception:
                pass  # not a clean JPEG: stays in the lzma'd remainder
            o = f.find(b"\xff\xd8\xff", e + 2, hi)
    blobs, rest, regions, cur = [], [], [], 0
    for o, n, kind in sorted(found, key=lambda r: r[0]):
        rest.append(f[cur:o])
        cur = o + n
        if kind != "raw":
            blobs.append(kind)
            kind = "jxl"
        regions.append((o, n, kind))
    rest.append(f[cur:])
    head = {"h": h, "w": w, "vpred": vpred, "tail": tail.hex(), "regions": regions, "weights": weights,
            "planes": [len(p) for p in planes], "blobs": [len(b) for b in blobs]}
    rest_z = lzma.compress(b"".join(rest), preset=9 | lzma.PRESET_EXTREME)
    hj = lzma.compress(json.dumps(head).encode(), preset=9 | lzma.PRESET_EXTREME)
    return b"".join([MAGIC, b"F", struct.pack("<II", len(hj), len(rest_z)), hj, rest_z, *planes, *blobs])


def _decompress_fast(d):
    hl, rl = struct.unpack_from("<II", d, 6)
    pos = 14
    head = json.loads(lzma.decompress(d[pos:pos + hl]))
    pos += hl
    rest = lzma.decompress(d[pos:pos + rl])
    pos += rl
    blobs = []
    for n in head["planes"]:
        blobs.append(d[pos:pos + n])
        pos += n
    img = _decode_pixels(head["h"], head["w"], head["weights"], blobs)
    out, rp, bi = [], 0, 0
    for o, n, kind in head["regions"]:
        gap = o - sum(len(x) for x in out)
        out.append(rest[rp:rp + gap])
        rp += gap
        if kind == "raw":
            vp = np.array(head["vpred"], np.int32)
            out.append(_huff_encode(img, vp, ENC_CODE, ENC_LEN).tobytes() + bytes.fromhex(head["tail"]))
        else:
            b = d[pos:pos + head["blobs"][bi]]
            pos += head["blobs"][bi]
            bi += 1
            out.append(ic.jpegxl_decode_jpeg(b))
    out.append(rest[rp:])
    return b"".join(out)


def compress(src: str | Path, dst: str | Path) -> int:
    """Losslessly compress a NEF file to dst. Returns the compressed size in bytes."""
    f = Path(src).read_bytes()
    try:
        data = _compress_fast(f)
        assert _decompress_fast(data) == f  # never write something we can't restore exactly
    except Exception:
        data = MAGIC + b"L" + lzma.compress(f, preset=9)
    Path(dst).write_bytes(data)
    return len(data)


def decompress(src: str | Path, dst: str | Path) -> None:
    """Restore the original NEF file, byte-for-byte, from a compress() output."""
    d = Path(src).read_bytes()
    if d[:5] != MAGIC:
        raise ValueError("not a NEFZ1 file")
    Path(dst).write_bytes(_decompress_fast(d) if d[5:6] == b"F" else lzma.decompress(d[6:]))
