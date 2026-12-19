//! Reading the TIFF structure that raw files and EXIF data are built on (little-endian, as Nikon and Fujifilm write it).
#![forbid(unsafe_code)]

use crate::{Error, Res};

pub fn bytes(f: &[u8], at: usize, n: usize) -> Res<&[u8]> {
    at.checked_add(n).and_then(|end| f.get(at..end)).ok_or(Error::Corrupt("file is cut short"))
}
pub fn u16_at(f: &[u8], at: usize) -> Res<usize> {
    Ok(u16::from_le_bytes(bytes(f, at, 2)?.try_into().unwrap()) as usize)
}
pub fn u32_at(f: &[u8], at: usize) -> Res<usize> {
    Ok(u32::from_le_bytes(bytes(f, at, 4)?.try_into().unwrap()) as usize)
}

pub struct Tag {
    pub id: usize,
    pub count: usize,
    /// The value, or where it is stored if it doesn't fit in 4 bytes.
    pub value: usize,
    pub value_at: usize,
}
/// A TIFF tag directory.
pub struct Ifd(Vec<Tag>);

impl Ifd {
    pub fn read(f: &[u8], at: usize) -> Res<Ifd> {
        (0..u16_at(f, at)?)
            .map(|i| {
                let e = at + 2 + 12 * i;
                // SHORT values (type 3) only use the first two bytes
                let value = if u16_at(f, e + 2)? == 3 && u32_at(f, e + 4)? == 1 { u16_at(f, e + 8)? } else { u32_at(f, e + 8)? };
                Ok(Tag { id: u16_at(f, e)?, count: u32_at(f, e + 4)?, value, value_at: e + 8 })
            })
            .collect::<Res<_>>()
            .map(Ifd)
    }
    pub fn tag(&self, id: usize) -> Option<&Tag> {
        self.0.iter().find(|t| t.id == id)
    }
    pub fn get(&self, id: usize) -> Res<usize> {
        self.tag(id).map(|t| t.value).ok_or(Error::Unsupported("a required tag is missing"))
    }
    pub fn text(&self, f: &[u8], id: usize) -> String {
        let raw = self.tag(id).filter(|t| t.count > 4).and_then(|t| bytes(f, t.value, t.count).ok()).unwrap_or(&[]);
        String::from_utf8_lossy(raw.split(|&b| b == 0).next().unwrap_or(&[])).trim().to_string()
    }
}

/// Capture date and ISO from an EXIF directory.
pub fn date_iso(f: &[u8], exif: &Ifd) -> (String, usize) {
    let iso = match exif.get(0x8827).unwrap_or(0) {
        65535 => exif.get(0x8832).unwrap_or(65535), // too big for the 16-bit tag
        iso => iso,
    };
    (exif.text(f, 0x9003), iso)
}
