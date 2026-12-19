//! Lossless compression for Nikon and Fujifilm raw photos. See `docs/how-compression-works.md`.

pub mod container;
pub mod fuji;
pub mod nikon;
pub mod pixel;
pub mod raw;
pub mod tiff;
#[cfg(feature = "python")]
mod python;

#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A valid file this program doesn't handle. Leave it alone.
    Unsupported(&'static str),
    Corrupt(&'static str),
    Io(String),
}
pub type Res<T> = Result<T, Error>;

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}
