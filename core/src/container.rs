//! The `.nefz` file: everything needed to rebuild one raw file byte for byte, plus its SHA-256 to prove it.
//!
//! All numbers are little-endian. A "block" is a 4-byte length followed by that many bytes.
//!
//! | Field | Size |
//! |---|---|
//! | `NEFZ3` | 5 |
//! | SHA-256 of the original file | 32 |
//! | original size, modified time (ns since 1970) | 8 + 8 |
//! | raw strip: height, width, offset, size | 4 x 4 |
//! | camera maker: 0 Nikon, 1 Fujifilm | 1 |
//! | Nikon: starting predictors. Fujifilm: bits per pixel, black level, 0, 0 | 4 x 2 |
//! | original file name (UTF-8) | block |
//! | bytes of the raw strip that can't be recomputed. Nikon: its end. Fujifilm: its header | block |
//! | everything outside the raw strip and the previews below, LZMA | block |
//! | previews: offset and size in the original, 4 bytes each | block |
//! | each preview, as Lepton | blocks |
//! | predictor weights, LZMA | block |
//! | 8 pixel strips, top to bottom: size of the arithmetic coded part (4), that part, plain bits | 8 blocks |
//! | SHA-256 of everything above | 32 |
#![forbid(unsafe_code)]

use crate::raw::{self, Maker, Raw};
use crate::tiff::{bytes, u16_at, u32_at};
use crate::{Error, Res, nikon, pixel};
use lepton_jpeg::{DEFAULT_THREAD_POOL, EnabledFeatures, decode_lepton, encode_lepton_verify};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::io::{Cursor, Read, Write};

const MAGIC: &[u8] = b"NEFZ3";
const BLOCKS_AT: usize = 78;

pub struct Header<'a> {
    pub sha256: [u8; 32],
    pub size: usize,
    pub mtime_ns: i64,
    pub raw: Raw,
    pub name: &'a str,
    extra: &'a [u8],
    outside: &'a [u8],
    /// Offset and size in the original, and the preview as Lepton.
    previews: Vec<(usize, usize, &'a [u8])>,
    /// Weights and pixels.
    rest: &'a [u8],
}

pub fn sha256(d: &[u8]) -> [u8; 32] {
    Sha256::digest(d).into()
}

fn lzma(d: &[u8]) -> Res<Vec<u8>> {
    let options = lzma_rust2::LzmaOptions::with_preset(6);
    let mut w = lzma_rust2::LzmaWriter::new_use_header(Vec::new(), &options, Some(d.len() as u64))?;
    w.write_all(d)?;
    Ok(w.finish()?)
}
fn unlzma(d: &[u8], limit: usize) -> Res<Vec<u8>> {
    let mut out = Vec::new();
    lzma_rust2::LzmaReader::new_mem_limit(d, 1 << 17, None)?.take(limit as u64 + 1).read_to_end(&mut out)?;
    if out.len() > limit { Err(Error::Corrupt("block is too long")) } else { Ok(out) }
}

fn put_block(out: &mut Vec<u8>, d: &[u8]) {
    out.extend((d.len() as u32).to_le_bytes());
    out.extend(d);
}
fn take_block<'a>(d: &'a [u8], at: &mut usize) -> Res<&'a [u8]> {
    let b = bytes(d, *at + 4, u32_at(d, *at)?)?;
    *at += 4 + b.len();
    Ok(b)
}

/// Compress a raw file held in memory.
pub fn pack(f: &[u8], name: &str, mtime_ns: i64) -> Res<Vec<u8>> {
    let info = raw::info(f)?;
    let raw = info.raw?;
    let strip = bytes(f, raw.off, raw.size)?;

    let pixels = || {
        let (img, extra) = raw.decode(strip)?;
        let (weights, strips) = pixel::encode(&img, raw.h, raw.w, raw.black, raw.max);
        let mut w = Vec::new();
        weights.iter().for_each(|k| k.write(&mut w));
        Res::Ok((extra, lzma(&w)?, strips))
    };
    let around = || {
        // only previews that Lepton restores exactly; any other stays in the LZMA block
        let mut previews: Vec<(usize, usize, Vec<u8>)> = info
            .previews
            .par_iter()
            .filter(|&&(at, n)| at + n <= raw.off || at >= raw.off + raw.size)
            .filter_map(|&(at, n)| {
                let jpg = bytes(f, at, n).ok()?;
                let packed = encode_lepton_verify(jpg, &EnabledFeatures::compat_lepton_vector_write(), &DEFAULT_THREAD_POOL).ok()?.0;
                (packed.len() < n).then_some((at, n, packed))
            })
            .collect();
        previews.sort_by_key(|p| p.0);
        let mut end = 0;
        previews.retain(|p| p.0 >= end && { end = p.0 + p.1; true }); // never twice the same bytes
        let mut holes: Vec<(usize, usize)> = previews.iter().map(|p| (p.0, p.1)).chain([(raw.off, raw.size)]).collect();
        holes.sort();
        let (mut outside, mut at) = (Vec::new(), 0);
        for (o, n) in holes {
            outside.extend(&f[at..o]);
            at = o + n;
        }
        outside.extend(&f[at..]);
        Res::Ok((lzma(&outside)?, previews))
    };
    let ((pixels, around), sha) = rayon::join(|| rayon::join(pixels, around), || sha256(f));
    let ((extra, weights, strips), (outside, previews)) = (pixels?, around?);

    let mut out = Vec::with_capacity(f.len());
    out.extend(MAGIC);
    out.extend(sha);
    out.extend((f.len() as u64).to_le_bytes());
    out.extend(mtime_ns.to_le_bytes());
    for v in [raw.h, raw.w, raw.off, raw.size] {
        out.extend((v as u32).to_le_bytes());
    }
    let (id, values) = match raw.maker {
        Maker::Nikon { vpred } => (0, vpred),
        Maker::Fuji { bits } => (1, [bits as i32, raw.black, 0, 0]),
    };
    out.push(id);
    values.iter().for_each(|&v| out.extend((v as u16).to_le_bytes()));
    let places: Vec<u8> = previews.iter().flat_map(|p| [p.0 as u32, p.1 as u32]).flat_map(u32::to_le_bytes).collect();
    for b in [name.as_bytes(), extra, &outside, &places] {
        put_block(&mut out, b);
    }
    previews.iter().for_each(|p| put_block(&mut out, &p.2));
    put_block(&mut out, &weights);
    strips.iter().for_each(|s| put_block(&mut out, s));
    let sum = sha256(&out);
    out.extend(sum);
    Ok(out)
}

/// Open a complete archive, checking that no byte has changed since it was written.
pub fn open(d: &[u8]) -> Res<Header<'_>> {
    let h = header(d)?;
    match d.split_last_chunk::<32>() {
        Some((body, sum)) if sha256(body) == *sum => Ok(h),
        _ => Err(Error::Corrupt("the compressed file is damaged")),
    }
}

/// Read the fields before the pixels. Works on the first part of an archive, so it can't check for damage.
pub fn header(d: &[u8]) -> Res<Header<'_>> {
    if bytes(d, 0, 5)? != MAGIC {
        return Err(Error::Unsupported("not a .nefz file"));
    }
    let long = |at| Res::Ok(u64::from_le_bytes(bytes(d, at, 8)?.try_into().unwrap()));
    let mut v = [0; 4];
    for (i, v) in v.iter_mut().enumerate() {
        *v = u16_at(d, 70 + 2 * i)? as i32;
    }
    let (maker, black, bits) = match bytes(d, 69, 1)?[0] {
        0 => (Maker::Nikon { vpred: v }, nikon::BLACK, 14),
        1 => (Maker::Fuji { bits: v[0] as u32 }, v[1], v[0]),
        _ => return Err(Error::Unsupported("made by a newer version of this program")),
    };
    let (h, w, off, size) = (u32_at(d, 53)?, u32_at(d, 57)?, u32_at(d, 61)?, u32_at(d, 65)?);
    let total = long(37)? as usize;
    let sane = [h, w].iter().all(|s| (64..1 << 16).contains(s) && s % 2 == 0) && h * w <= 1 << 28 && (12..=16).contains(&bits);
    if !sane || total > 1 << 31 || off + size > total {
        return Err(Error::Corrupt("impossible sizes in the header"));
    }
    let raw = Raw { h, w, off, size, black, max: (1 << bits) - 1, maker };
    let mut at = BLOCKS_AT;
    let name = std::str::from_utf8(take_block(d, &mut at)?).map_err(|_| Error::Corrupt("bad file name"))?;
    let (extra, outside) = (take_block(d, &mut at)?, take_block(d, &mut at)?);
    let previews = take_block(d, &mut at)?
        .chunks_exact(8)
        .map(|p| Ok((u32_at(p, 0)?, u32_at(p, 4)?, take_block(d, &mut at)?)))
        .collect::<Res<Vec<_>>>()?;
    let sha256 = bytes(d, 5, 32)?.try_into().unwrap();
    Ok(Header { sha256, size: total, mtime_ns: long(45)? as i64, raw, name, extra, outside, previews, rest: &d[at..] })
}

impl Header<'_> {
    /// The original without its raw strip: tags and previews.
    pub fn outside(&self) -> Res<Vec<u8>> {
        const BAD: Error = Error::Corrupt("tags and previews don't fit");
        let total = self.size - self.raw.size;
        let other = unlzma(self.outside, total)?;
        let previews = self
            .previews
            .par_iter()
            .map(|&(at, n, packed)| {
                let mut jpg = Vec::with_capacity(n.min(total));
                decode_lepton(&mut Cursor::new(packed), &mut jpg, &EnabledFeatures::compat_lepton_vector_read(), &DEFAULT_THREAD_POOL)
                    .map_err(|_| Error::Corrupt("a preview is damaged"))?;
                // where it goes once the raw strip is taken out
                let at = if at >= self.raw.off + self.raw.size { at - self.raw.size } else { at };
                if jpg.len() == n { Ok((at, jpg)) } else { Err(BAD) }
            })
            .collect::<Res<Vec<_>>>()?;
        let (mut out, mut used) = (Vec::with_capacity(total), 0);
        for (at, jpg) in previews {
            let n = at.checked_sub(out.len()).ok_or(BAD)?;
            out.extend(bytes(&other, used, n)?);
            out.extend(jpg);
            used += n;
        }
        out.extend(&other[used..]);
        if out.len() == total { Ok(out) } else { Err(BAD) }
    }

    /// Rebuild the original file. Fails unless the result has the original's SHA-256.
    pub fn unpack(&self) -> Res<Vec<u8>> {
        let mut at = 0;
        let weights = pixel::Weights::read_all(&unlzma(take_block(self.rest, &mut at)?, 1 << 20)?)?;
        let strips = (0..pixel::STRIPS).map(|_| take_block(self.rest, &mut at)).collect::<Res<Vec<_>>>()?;
        let r = &self.raw;
        let (outside, img) = rayon::join(|| self.outside(), || pixel::decode(r.h, r.w, r.black, r.max, &weights, &strips));
        let (outside, img) = (outside?, img?);
        let mut out = Vec::with_capacity(self.size + 16);
        out.extend(&outside[..r.off]);
        r.encode(&img, self.extra, &mut out);
        out.extend(&outside[r.off..]);
        if sha256(&out) != self.sha256 {
            return Err(Error::Corrupt("the restored photo doesn't match the original's SHA-256"));
        }
        Ok(out)
    }
}
