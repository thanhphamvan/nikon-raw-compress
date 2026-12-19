//! What the supported cameras have in common: where the raw strip is, and how to take it apart and rebuild it.
#![forbid(unsafe_code)]

use crate::{Error, Res, fuji, nikon};

/// The camera maker's own lossless coding of the raw strip.
#[derive(Clone, Debug, PartialEq)]
pub enum Maker {
    /// Huffman coding, with starting predictors for the first two pixels of even and odd rows.
    Nikon { vpred: [i32; 4] },
    /// Adaptive Golomb coding in vertical strips.
    Fuji { bits: u32 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Raw {
    pub h: usize,
    pub w: usize,
    pub off: usize,
    pub size: usize,
    /// Roughly the value of a pixel that got no light.
    pub black: i32,
    pub max: i32,
    pub maker: Maker,
}

pub struct Info {
    pub model: String,
    pub date: String,
    pub iso: usize,
    /// EXIF orientation to show the previews with (1 = as stored).
    pub orientation: usize,
    /// Embedded JPEG previews as (offset, length), biggest first.
    pub previews: Vec<(usize, usize)>,
    /// The raw strip, or why this file can't be compressed.
    pub raw: Res<Raw>,
}

/// Read a raw file's tags. Only needs the part of the file before the raw strip.
pub fn info(f: &[u8]) -> Res<Info> {
    if f.starts_with(b"FUJIFILMCCD-RAW ") { fuji::info(f) } else { nikon::info(f) }
}

impl Raw {
    /// Decode the raw strip: the pixels, and the few bytes of the strip that can't be recomputed from them.
    pub fn decode<'a>(&self, strip: &'a [u8]) -> Res<(Vec<u16>, &'a [u8])> {
        match self.maker {
            Maker::Nikon { vpred } => {
                let (img, bits) = nikon::decode(strip, self.h, self.w, vpred)?;
                Ok((img, strip.get(bits / 8..).ok_or(Error::Unsupported("raw strip is cut short"))?))
            }
            Maker::Fuji { bits } => fuji::decode(strip, self.h, self.w, bits),
        }
    }
    /// Append the raw strip, exactly as the camera wrote it.
    pub fn encode(&self, img: &[u16], extra: &[u8], out: &mut Vec<u8>) {
        match self.maker {
            Maker::Nikon { vpred } => {
                nikon::encode(img, self.w, vpred, out);
                out.extend(extra);
            }
            Maker::Fuji { bits } => {
                out.extend(extra);
                fuji::encode(img, self.w, bits, out);
            }
        }
    }
}
