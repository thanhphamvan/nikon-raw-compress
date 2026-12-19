//! Nikon NEF: find the raw strip, and undo / redo Nikon's 14-bit lossless Huffman coding bit for bit.
#![forbid(unsafe_code)]

use crate::raw::{Info, Maker, Raw};
use crate::tiff::{Ifd, bytes, date_iso, u16_at, u32_at};
use crate::{Error, Res};

const MAX_VALUE: i32 = (1 << 14) - 1;
pub const BLACK: i32 = 1000; // just under Nikon's black level (1008)
/// Nikon's 14-bit lossless tree: how many codes of each length (1..=16), and their symbols.
const COUNTS: [u8; 16] = [0, 1, 4, 2, 2, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0];
const SYMS: [u8; 15] = [7, 6, 8, 5, 9, 4, 10, 3, 11, 12, 2, 0, 1, 13, 14];

/// Read a NEF's tags. Only needs the part of the file before the raw strip.
pub fn info(f: &[u8]) -> Res<Info> {
    if bytes(f, 0, 4)? != b"II*\0" {
        return Err(Error::Unsupported("not a NEF file"));
    }
    let ifd0 = Ifd::read(f, u32_at(f, 4)?)?;
    let exif = Ifd::read(f, ifd0.get(0x8769)?)?;
    let subs = match ifd0.tag(0x14A) {
        Some(t) if t.count > 1 => (0..t.count.min(16)).map(|i| u32_at(f, t.value + 4 * i)).collect::<Res<Vec<_>>>()?,
        Some(t) => vec![u32_at(f, t.value_at)?],
        None => return Err(Error::Unsupported("not a NEF file")),
    };
    let subs = subs.into_iter().map(|at| Ifd::read(f, at)).collect::<Res<Vec<_>>>()?;
    let mut previews: Vec<_> = subs.iter().filter_map(|s| Some((s.get(0x201).ok()?, s.get(0x202).ok()?))).collect();
    previews.sort_by_key(|p| std::cmp::Reverse(p.1));
    let (date, iso) = date_iso(f, &exif);
    let orientation = ifd0.get(0x112).unwrap_or(1);
    Ok(Info { model: ifd0.text(f, 0x110), date, iso, orientation, previews, raw: raw_strip(f, &subs, &exif) })
}

fn raw_strip(f: &[u8], subs: &[Ifd], exif: &Ifd) -> Res<Raw> {
    // largest one: some bodies also store a small raw thumbnail with the same compression id
    let t = subs
        .iter()
        .filter(|t| t.get(0x103) == Ok(34713))
        .max_by_key(|t| t.get(0x117).unwrap_or(0))
        .ok_or(Error::Unsupported("not a Nikon-compressed raw"))?;
    let (h, w) = (t.get(0x101)?, t.get(0x100)?);
    if t.get(0x102)? != 14 || t.get(0x116)? != h || h % 2 != 0 || w % 2 != 0 || h < 64 || w < 64 || h * w > 1 << 28 {
        return Err(Error::Unsupported("not a 14-bit single-strip raw"));
    }
    let note = exif.get(0x927C)?;
    if bytes(f, note, 6)? != b"Nikon\0" || bytes(f, note + 10, 2)? != b"II" {
        return Err(Error::Unsupported("unknown maker note"));
    }
    let base = note + 10;
    let tags = Ifd::read(f, base + u32_at(f, base + 4)?)?;
    let meta = base + tags.get(0x96).map_err(|_| Error::Unsupported("High Efficiency raw"))?;
    if bytes(f, meta, 1)? != [0x46] {
        return Err(Error::Unsupported("not Nikon 14-bit lossless"));
    }
    let mut vpred = [0; 4];
    for (i, v) in vpred.iter_mut().enumerate() {
        *v = u16_at(f, meta + 2 + 2 * i)? as i32;
    }
    Ok(Raw { h, w, off: t.get(0x111)?, size: t.get(0x117)?, black: BLACK, max: MAX_VALUE, maker: Maker::Nikon { vpred } })
}

/// Huffman codes as (code, length) by symbol. Symbol = number of bits in the difference that follows.
const fn codes() -> [(u32, u32); 32] {
    let (mut out, mut code, mut k, mut len) = ([(0, 0); 32], 0, 0, 1);
    while len <= 16 {
        let mut i = 0;
        while i < COUNTS[len - 1] {
            out[SYMS[k] as usize] = (code, len as u32);
            code += 1;
            k += 1;
            i += 1;
        }
        code <<= 1;
        len += 1;
    }
    out
}
static CODES: [(u32, u32); 32] = codes();

/// Decode the raw strip. Returns the pixels and the number of bits read.
pub fn decode(strip: &[u8], h: usize, w: usize, vpred: [i32; 4]) -> Res<(Vec<u16>, usize)> {
    let mut table = vec![(0u8, 0u8); 1 << 8]; // the longest code is 8 bits
    for (sym, &(code, len)) in CODES.iter().enumerate().filter(|(_, c)| c.1 > 0) {
        let first = (code as usize) << (8 - len);
        table[first..first + (1 << (8 - len))].fill((sym as u8, len as u8));
    }
    let mut out = vec![0u16; h * w];
    let mut first = vpred;
    let (mut acc, mut nb, mut pos) = (0u64, 0usize, 0usize);
    for (y, row) in out.chunks_exact_mut(w).enumerate() {
        let mut left = [0i32; 2];
        for (x, px) in row.iter_mut().enumerate() {
            while nb <= 48 {
                acc = acc << 8 | strip.get(pos).copied().unwrap_or(0) as u64;
                pos += 1;
                nb += 8;
            }
            let (ln, used) = table[(acc >> (nb - 8)) as usize & 0xFF];
            if used == 0 {
                return Err(Error::Unsupported("raw strip doesn't follow Nikon's lossless code"));
            }
            nb -= used as usize + ln as usize;
            let mut d = (acc >> nb) as i32 & ((1 << ln) - 1);
            if ln > 0 && d < 1 << (ln - 1) {
                d -= (1 << ln) - 1;
            }
            let v = if x < 2 { first[(y & 1) * 2 + x] + d } else { left[x & 1] + d };
            if x < 2 {
                first[(y & 1) * 2 + x] = v;
            }
            left[x & 1] = v;
            if !(0..=MAX_VALUE).contains(&v) {
                return Err(Error::Unsupported("raw strip holds values outside 14 bits"));
            }
            *px = v as u16;
        }
    }
    Ok((out, pos * 8 - nb))
}

/// Re-create Nikon's Huffman stream, appended to `out`. A partial last byte is left out (it's stored with the archive).
pub fn encode(img: &[u16], w: usize, vpred: [i32; 4], out: &mut Vec<u8>) {
    let mut first = vpred;
    let (mut acc, mut nb) = (0u64, 0u32);
    for (y, row) in img.chunks_exact(w).enumerate() {
        let mut left = [0i32; 2];
        for (x, &px) in row.iter().enumerate() {
            let v = px as i32;
            let d = v - if x < 2 { std::mem::replace(&mut first[(y & 1) * 2 + x], v) } else { left[x & 1] };
            left[x & 1] = v;
            let ln = 32 - d.unsigned_abs().leading_zeros();
            let bits = if d >= 0 { d } else { d + (1 << ln) - 1 } as u64;
            let (code, len) = CODES[ln as usize];
            acc = (acc << len | code as u64) << ln | bits;
            nb += len + ln;
            while nb >= 8 {
                nb -= 8;
                out.push((acc >> nb) as u8);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huffman_round_trip() {
        let vpred = [2048, 1000, 0, 5000];
        let mut seed = 1u32;
        // two rows more than we decode, because the encoder leaves out a partial last byte
        let img: Vec<u16> = (0..66 * 64)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                // noise of every size, plus jumps between the extremes
                if i % 7 == 0 { if seed >> 31 == 0 { 0 } else { MAX_VALUE as u16 } } else { (seed >> (18 + i % 12)) as u16 }
            })
            .collect();
        let mut s = Vec::new();
        encode(&img, 64, vpred, &mut s);
        let (back, bits) = decode(&s, 64, 64, vpred).unwrap();
        assert!(back == img[..64 * 64] && bits <= s.len() * 8);
    }
}
