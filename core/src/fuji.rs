//! Fujifilm RAF: find the raw strip, and undo / redo Fujifilm's lossless Bayer coding bit for bit.
//!
//! The image is stored as vertical strips of 768 pixels. Each pixel is predicted from its neighbours, and the error is
//! stored with an adaptive Golomb code. Format reference: LibRaw's fuji_compressed.cpp.
#![forbid(unsafe_code)]

use crate::raw::{Info, Maker, Raw};
use crate::tiff::{Ifd, bytes, date_iso, u32_at};
use crate::{Error, Res};
use rayon::prelude::*;

const STRIP: usize = 768;
const HALF: usize = STRIP / 2;

fn be(f: &[u8], at: usize, n: usize) -> Res<usize> {
    Ok(bytes(f, at, n)?.iter().fold(0, |v, &b| v << 8 | b as usize))
}

/// Read a RAF's tags. Only needs the part of the file before the raw strip.
pub fn info(f: &[u8]) -> Res<Info> {
    let preview = (be(f, 84, 4)?, be(f, 88, 4)?);
    let jpg = bytes(f, preview.0, preview.1)?;
    let exif = jpg.windows(6).take(4096).position(|w| w == b"Exif\0\0").map(|at| &jpg[at + 6..]);
    let (date, iso) = exif
        .and_then(|e| Some(date_iso(e, &Ifd::read(e, Ifd::read(e, u32_at(e, 4).ok()?).ok()?.get(0x8769).ok()?).ok()?)))
        .unwrap_or_default();
    let model = String::from_utf8_lossy(bytes(f, 28, 32)?.split(|&b| b == 0).next().unwrap_or(&[])).trim().to_string();
    // the preview is a complete JPEG that carries its own orientation
    Ok(Info { model, date, iso, orientation: 1, previews: vec![preview], raw: raw_strip(f) })
}

fn raw_strip(f: &[u8]) -> Res<Raw> {
    let at = be(f, 100, 4)?;
    let cfa = f.get(at..).ok_or(Error::Corrupt("file is cut short"))?;
    if bytes(cfa, 0, 2)? != b"II" {
        return Err(Error::Unsupported("unknown RAF layout"));
    }
    let t = Ifd::read(cfa, Ifd::read(cfa, u32_at(cfa, 4)?)?.get(0xF000)?)?;
    let (off, size) = (at + t.get(0xF007)?, t.get(0xF008)?);
    let black = (0..4).map(|i| u32_at(cfa, t.get(0xF00A)? + 4 * i)).collect::<Res<Vec<_>>>()?.into_iter().min().unwrap_or(0);
    if be(f, off, 2)? != 0x4953 {
        return Err(Error::Unsupported("uncompressed RAF"));
    }
    if be(f, off + 2, 1)? != 1 {
        return Err(Error::Unsupported("lossy compressed RAF"));
    }
    if be(f, off + 3, 1)? != 0 {
        return Err(Error::Unsupported("X-Trans sensor"));
    }
    let (bits, h, wide, w) = (be(f, off + 4, 1)?, be(f, off + 5, 2)?, be(f, off + 7, 2)?, be(f, off + 9, 2)?);
    let n = be(f, off + 13, 1)?;
    let sane = (12..=16).contains(&bits) && h % 2 == 0 && w % 2 == 0 && h >= 64 && w >= 64 && h * w <= 1 << 28;
    if !sane || be(f, off + 11, 2)? != STRIP || wide != n * STRIP || w.div_ceil(STRIP) != n || black >= 1 << bits {
        return Err(Error::Unsupported("unknown RAF layout"));
    }
    Ok(Raw { h, w, off, size, black: black as i32, max: (1 << bits) - 1, maker: Maker::Fuji { bits: bits as u32 } })
}

/// Decode the raw strip: the pixels, and its header with the size of each vertical strip.
pub fn decode(strip: &[u8], h: usize, w: usize, bits: u32) -> Res<(Vec<u16>, &[u8])> {
    let n = w.div_ceil(STRIP);
    let mut at = 16 + (4 * n).next_multiple_of(16);
    let header = bytes(strip, 0, at)?;
    let mut parts = Vec::new();
    for i in 0..n {
        parts.push(bytes(strip, at, be(header, 16 + 4 * i, 4)?)?);
        at += parts[i].len();
    }
    if at != strip.len() {
        return Err(Error::Unsupported("unknown RAF layout"));
    }
    let blocks: Vec<Vec<u16>> = parts
        .into_par_iter()
        .map(|p| {
            let mut px = vec![0; h * STRIP];
            block::<false>(&mut px, bits, &mut Bits::new(p));
            px
        })
        .collect();
    let mut img = vec![0; h * w];
    img.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for (dst, b) in row.chunks_mut(STRIP).zip(&blocks) {
            dst.copy_from_slice(&b[y * STRIP..][..dst.len()]);
        }
    });
    // the last strip is stored full width; the camera fills the part outside the image with zeros
    let used = (w - 1) % STRIP + 1;
    if blocks[n - 1].chunks_exact(STRIP).any(|r| r[used..].iter().any(|&v| v != 0)) {
        return Err(Error::Unsupported("unexpected data beside the image"));
    }
    Ok((img, header))
}

/// Re-create all vertical strips, each padded with zeros to a multiple of 16 bytes.
pub fn encode(img: &[u16], w: usize, bits: u32, out: &mut Vec<u8>) {
    let strips: Vec<Vec<u8>> = (0..w.div_ceil(STRIP))
        .into_par_iter()
        .map(|i| {
            let mut px = vec![0; img.len() / w * STRIP];
            for (dst, src) in px.chunks_exact_mut(STRIP).zip(img.chunks_exact(w)) {
                let src = &src[i * STRIP..w.min((i + 1) * STRIP)];
                dst[..src.len()].copy_from_slice(src);
            }
            let mut b = Bits::new(&[]);
            block::<true>(&mut px, bits, &mut b);
            b.put(0, 7); // complete the last byte
            b.out.resize(b.out.len().next_multiple_of(16), 0);
            b.out
        })
        .collect();
    strips.iter().for_each(|s| out.extend(s));
}

/// Reads bits from `input`, or writes them to `out`.
struct Bits<'a> {
    input: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
    out: Vec<u8>,
}

impl<'a> Bits<'a> {
    fn new(input: &'a [u8]) -> Self {
        Bits { input, pos: 0, acc: 0, n: 0, out: Vec::new() }
    }
    /// Write the lowest `n` bits of `v`, at most 32.
    fn put(&mut self, v: u32, n: u32) {
        self.acc = self.acc << n | v as u64;
        self.n += n;
        while self.n >= 8 {
            self.n -= 8;
            self.out.push((self.acc >> self.n) as u8);
        }
    }
    fn fill(&mut self) {
        while self.n <= 48 {
            self.acc = self.acc << 8 | self.input.get(self.pos).copied().unwrap_or(0) as u64;
            self.pos += 1;
            self.n += 8;
        }
    }
    /// Read `n` bits, at most 32.
    fn take(&mut self, n: u32) -> u32 {
        self.fill();
        self.n -= n;
        (self.acc >> self.n & ((1 << n) - 1)) as u32
    }
    /// Count zeros up to the next 1, and skip that 1. Gives up after 64, which only damaged files have.
    fn zeros(&mut self) -> u32 {
        let mut count = 0;
        while count < 64 {
            self.fill();
            let z = (self.acc << (64 - self.n)).leading_zeros().min(self.n);
            count += z;
            self.n -= z;
            if self.n > 0 {
                self.n -= 1;
                break;
            }
        }
        count
    }
}

/// How steep a difference is, in 4 steps each way.
#[inline(always)]
fn steep(d: i32) -> i32 {
    let a = d.abs();
    d.signum() * ((a >= 1) as i32 + (a >= 0x12) as i32 + (a >= 0x43) as i32 + (a >= 0x114) as i32)
}

/// Code one pixel. `stats` holds the sum and count of recent errors where the surroundings were this steep.
#[inline(always)]
fn sample<const ENC: bool>(px: i32, pred: i32, grad: i32, stats: &mut [(i32, i32); 41], bits: u32, b: &mut Bits) -> i32 {
    let s = &mut stats[grad.unsigned_abs() as usize];
    let mut k = 0;
    while k < 15 && s.1 << k < s.0 {
        k += 1;
    }
    let (limit, half) = (3 * bits - 1, 1 << (bits - 1));
    let (v, e): (i32, i32);
    if ENC {
        v = px;
        let d = if grad < 0 { pred - v } else { v - pred };
        e = (d + half & 2 * half - 1) - half; // differences wrap around
        let code = if e >= 0 { 2 * e } else { -2 * e - 1 } as u32;
        if code >> k >= limit {
            b.put(0, limit);
            b.put(1 << bits | (code - 1), bits + 1);
        } else {
            b.put(0, code >> k);
            b.put(1 << k | (code & ((1 << k) - 1)), k + 1);
        }
    } else {
        let zeros = b.zeros();
        let code = if zeros >= limit { b.take(bits) + 1 } else { zeros << k | b.take(k) } as i32;
        e = if code & 1 == 1 { -1 - code / 2 } else { code / 2 };
        v = if grad < 0 { pred - e } else { pred + e } & (2 * half - 1);
    }
    s.0 += e.abs();
    if s.1 == 64 {
        *s = (s.0 >> 1, s.1 >> 1);
    }
    s.1 += 1;
    v
}

/// Code (ENC) or decode one vertical strip, two colours at a time: red and green rows, then green and blue rows.
fn block<const ENC: bool>(px: &mut [u16], bits: u32, b: &mut Bits) {
    // per colour: two rows up, the row above, and the current one, with a spare pixel on both sides
    let mut rows = [[[0i32; HALF + 2]; 3]; 3];
    let start = (((1 << bits) + 32) >> 6).max(2);
    let mut stats = [[[(start, 1); 41]; 3]; 2];
    for (y, line) in px.chunks_exact_mut(STRIP).enumerate() {
        let colours = y & 1;
        for r in &mut rows[colours..colours + 2] {
            r.rotate_left(1);
            (r[2][0], r[2][HALF + 1]) = (r[1][1], r[1][HALF]);
        }
        let [even, odd] = &mut stats;
        let (even, odd) = (&mut even[y % 3], &mut odd[y % 3]);
        // odd pixels follow four even ones behind, so their right neighbour is already known
        for x in (0..HALF + 8).step_by(2) {
            if x < HALF {
                for c in 0..2 {
                    let i = x + 1;
                    let [up2, up, cur] = &mut rows[colours + c];
                    let (n, nw, ne, nn) = (up[i], up[i - 1], up[i + 1], up2[i]);
                    let (dw, dn, de) = ((nw - n).abs(), (nn - n).abs(), (ne - n).abs());
                    let pair = if dw > dn && dw > de { nn + ne } else if de > dw && de > dn { nn + nw } else { ne + nw };
                    let grad = 9 * steep(n - nn) + steep(nw - n);
                    let p = &mut line[2 * x + c];
                    cur[i] = sample::<ENC>(*p as i32, (pair + 2 * n) >> 2, grad, even, bits, b);
                    *p = cur[i] as u16;
                }
            }
            if x >= 8 {
                for c in 0..2 {
                    let i = x - 6;
                    let [_, up, cur] = &mut rows[colours + c];
                    let (n, nw, ne, w, e) = (up[i], up[i - 1], up[i + 1], cur[i - 1], cur[i + 1]);
                    let peak = (n > nw && n > ne) || (n < nw && n < ne);
                    let pred = if peak { (e + w + 2 * n) >> 2 } else { (w + e) >> 1 };
                    let grad = 9 * steep(n - nw) + steep(nw - w);
                    let p = &mut line[2 * (i - 1) + c];
                    cur[i] = sample::<ENC>(*p as i32, pred, grad, odd, bits, b);
                    *p = cur[i] as u16;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_round_trip() {
        let (h, w) = (60, 1000);
        let mut seed = 3u32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 16
        };
        for bits in [14, 16] {
            let max = (1u32 << bits) - 1;
            let noise: Vec<u16> = (0..h * w).map(|_| (rnd() & max) as u16).collect();
            let extremes: Vec<u16> = (0..h * w).map(|_| if rnd() & 1 == 0 { 0 } else { max as u16 }).collect();
            let smooth: Vec<u16> = (0..h * w).map(|i| (3000 + i % w + (rnd() as usize & 31)) as u16).collect();
            for img in [noise, extremes, smooth, vec![0; h * w]] {
                let mut s = Vec::new();
                encode(&img, w, bits, &mut s);
                // build the header that lists the size of both strips
                let mut first = Bits::new(&[]);
                let mut px: Vec<u16> = img.chunks(w).flat_map(|r| r[..STRIP].to_vec()).collect();
                block::<true>(&mut px, bits, &mut first);
                first.put(0, 7);
                let n = first.out.len().next_multiple_of(16);
                let mut all = vec![0; 16];
                for v in [n, s.len() - n, 0, 0] {
                    all.extend((v as u32).to_be_bytes());
                }
                all.extend(&s);
                assert!(decode(&all, h, w, bits).unwrap().0 == img);
            }
        }
    }
}
