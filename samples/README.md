# Test photos

The tests need real raw photos. Put your own here under these names. Git ignores everything in this folder except this file.

| Name | What |
|---|---|
| `a.NEF` and `a.JPG` | Nikon 14-bit **lossless** raw, with the JPEG shot alongside it |
| `b.NEF`, `c.NEF`, `d.NEF`, `e.NEF` | four more different Nikon lossless raws |
| `he.NEF` | Nikon **High Efficiency** raw, to check it's left alone |
| `fuji.RAF` | Fujifilm **lossless** raw from a camera with a Bayer sensor (GFX) |
| `xtrans.RAF` | Fujifilm raw from an X-Trans camera (X-Pro, X-T, X100…), to check it's left alone |

If one is missing, the Python tests are skipped and the message says which. `cargo test` needs no photos.
