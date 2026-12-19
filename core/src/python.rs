//! Python bindings. Files are passed by path, and the GIL is released while working.

use crate::{Error, Res, container, raw, tiff};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

impl From<Error> for PyErr {
    fn from(e: Error) -> Self {
        match e {
            Error::Unsupported(m) => Unsupported::new_err(m),
            Error::Corrupt(m) => Corrupt::new_err(m),
            Error::Io(m) => PyOSError::new_err(m),
        }
    }
}
pyo3::create_exception!(_core, Unsupported, PyValueError, "A file this program can't compress. Leave it as it is.");
pyo3::create_exception!(_core, Corrupt, PyValueError, "A damaged file.");

fn write_new(path: &Path, d: &[u8]) -> Res<()> {
    let mut f = OpenOptions::new().write(true).create_new(true).open(path)?; // never overwrites
    f.write_all(d)?;
    Ok(f.sync_all()?)
}
fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Compress raw file `src` into the new file `dst`, then read `dst` again and check it restores to exactly the same bytes.
/// Returns (size of dst, SHA-256 of src).
#[pyfunction]
fn compress(py: Python, src: PathBuf, dst: PathBuf) -> PyResult<(usize, String)> {
    Ok(py.detach(|| -> Res<_> {
        let f = fs::read(&src)?;
        let mtime = fs::metadata(&src)?.modified()?.duration_since(UNIX_EPOCH).map_or(0, |t| t.as_nanos() as i64);
        let name = src.file_name().and_then(|n| n.to_str()).ok_or(Error::Unsupported("file name isn't valid text"))?;
        write_new(&dst, &container::pack(&f, name, mtime)?)?;
        let d = fs::read(&dst)?;
        let h = container::open(&d)?;
        if h.unpack()? != f {
            return Err(Error::Corrupt("the test restore didn't match"));
        }
        Ok((d.len(), hex(&h.sha256)))
    })?)
}

/// Restore the original raw file from `src` into the new file `dst`. Returns the original modified time in ns.
#[pyfunction]
fn restore(py: Python, src: PathBuf, dst: PathBuf) -> PyResult<i64> {
    Ok(py.detach(|| -> Res<_> {
        let d = fs::read(src)?;
        let h = container::open(&d)?;
        write_new(&dst, &h.unpack()?)?;
        Ok(h.mtime_ns)
    })?)
}

/// Restore in memory only, to prove the archive is intact.
#[pyfunction]
fn verify(py: Python, path: PathBuf) -> PyResult<()> {
    Ok(py.detach(|| container::open(&fs::read(path)?)?.unpack().map(|_| ()))?)
}

/// SHA-256 of any file.
#[pyfunction]
fn sha256(py: Python, path: PathBuf) -> PyResult<String> {
    Ok(py.detach(|| Res::Ok(hex(&container::sha256(&fs::read(path)?))))?)
}

#[pyclass(get_all, frozen)]
struct Info {
    model: String,
    /// Capture time as "YYYY:MM:DD HH:MM:SS".
    date: String,
    iso: usize,
    /// EXIF orientation to show `preview` with.
    orientation: usize,
    /// Why this file can't be compressed, or None.
    unsupported: Option<String>,
    /// Original name, size, modified time and SHA-256, known only for .nefz files.
    original: Option<(String, usize, i64, String)>,
}

/// Read what comes before the pixels: the tags and previews, and the header if it's a .nefz.
fn read_tags<T>(path: &Path, read: impl Fn(&[u8], Option<&container::Header>) -> Res<T>) -> Res<T> {
    let archive = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("nefz"));
    let parse = |d: &[u8]| {
        if archive {
            let h = container::header(d)?;
            read(&h.outside()?, Some(&h))
        } else {
            read(d, None)
        }
    };
    // the start of the file is nearly always enough, and a hard disk needs a while for more
    let (mut f, mut d) = (File::open(path)?, Vec::new());
    for more in [1 << 20, 3 << 20, 4 << 20, u64::MAX] {
        let got = (&mut f).take(more).read_to_end(&mut d)? as u64;
        match parse(&d) {
            Err(Error::Corrupt(_)) if got == more => {}
            r => return r,
        }
    }
    parse(&d)
}

/// Camera, date and ISO of a raw file or .nefz.
#[pyfunction]
fn info(py: Python, path: PathBuf) -> PyResult<Info> {
    Ok(py.detach(|| {
        read_tags(&path, |d, h| {
            let i = raw::info(d)?;
            let unsupported = match i.raw {
                Err(Error::Unsupported(m)) => Some(m.to_string()),
                // in a .nefz the raw strip has been taken out, so its tags may point nowhere
                Err(e) if h.is_none() => return Err(e),
                _ => None,
            };
            let original = h.map(|h| (h.name.to_string(), h.size, h.mtime_ns, hex(&h.sha256)));
            let unsupported = if original.is_some() { None } else { unsupported };
            Ok(Info { model: i.model, date: i.date, iso: i.iso, orientation: i.orientation, unsupported, original })
        })
    })?)
}

/// The biggest JPEG preview inside a raw file or .nefz, without restoring the raw.
#[pyfunction]
fn preview(py: Python, path: PathBuf) -> PyResult<Vec<u8>> {
    Ok(py.detach(|| {
        read_tags(&path, |d, h| {
            let &(at, n) = raw::info(d)?.previews.first().ok_or(Error::Unsupported("no preview inside"))?;
            // in a .nefz the raw strip has been taken out, which moves everything behind it
            let at = h.filter(|h| at >= h.raw.off).map_or(at, |h| at - h.raw.size.min(at));
            Ok(tiff::bytes(d, at, n)?.to_vec())
        })
    })?)
}

#[pymodule]
fn _core(m: &Bound<PyModule>) -> PyResult<()> {
    m.add("Unsupported", m.py().get_type::<Unsupported>())?;
    m.add("Corrupt", m.py().get_type::<Corrupt>())?;
    m.add_class::<Info>()?;
    m.add_function(wrap_pyfunction!(compress, m)?)?;
    m.add_function(wrap_pyfunction!(restore, m)?)?;
    m.add_function(wrap_pyfunction!(verify, m)?)?;
    m.add_function(wrap_pyfunction!(sha256, m)?)?;
    m.add_function(wrap_pyfunction!(info, m)?)?;
    m.add_function(wrap_pyfunction!(preview, m)?)
}
