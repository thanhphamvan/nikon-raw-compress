//! Pixel coder: predict each pixel from its neighbours, then code the error with adaptive binary arithmetic coding.
//!
//! The image is cut into horizontal strips that don't depend on each other, so they run in parallel. Inside a strip the
//! four Bayer colours are coded one after the other (both greens first), and each can look at the colours before it.
//! Decoding only uses integers, so it gives the same result on every computer.
#![forbid(unsafe_code)]

use crate::tiff::{bytes, u32_at};
use crate::{Error, Res};
use rayon::prelude::*;

pub const STRIPS: usize = 8;
const PAD: usize = 8; // only 2 are looked at, but prediction reads 8 pixels at a time
/// Coding order of the colours, as 2 * row parity + column parity.
const ORDER: [usize; 4] = [1, 2, 3, 0];
const SAME: usize = 12; // neighbours in the same colour: two rows above (5 each) and two pixels to the left
const PREV: usize = 25; // neighbours in each earlier colour: a 5 x 5 block
const WSH: u32 = 14; // predictor weights are fixed-point with this many fraction bits
const BRIGHT: usize = 10; // predictor classes: brightness x texture, each with its own weights
const TEXTURE: usize = 8;
const ACT: usize = 64; // coding contexts: how noisy the neighbourhood is ...
const LUMA: usize = 26; // ... and how bright
const SYM: usize = 20;
const SAMPLES: usize = 1_000_000;

const fn features(k: usize) -> usize {
    SAME + PREV * k
}

/// Predictor for one colour: texture limits, then per class the weights followed by the bias.
pub struct Weights {
    limits: [i64; TEXTURE - 1],
    w: Vec<i32>,
}

/// One strip: padded planes in coding order, and the size of each pixel's prediction error.
struct Strip {
    h: usize,
    stride: usize,
    black: i32,
    max: i32,
    px: [Vec<u16>; 4],
    err: [Vec<u16>; 4],
}

fn bit_len(v: i64) -> usize {
    (64 - v.max(0).leading_zeros()) as usize
}

impl Strip {
    fn new(h: usize, w: usize, black: i32, max: i32) -> Strip {
        let n = (h + 2 * PAD) * (w + 2 * PAD);
        let px = std::array::from_fn(|_| vec![black as u16; n]);
        Strip { h, stride: w + 2 * PAD, black, max, px, err: std::array::from_fn(|_| vec![0; n]) }
    }
    fn width(&self) -> usize {
        self.stride - 2 * PAD
    }
}

/// Predictor class of a pixel: (brightness, texture relative to the expected noise).
/// `left` and `up` hold the nearest pixels first, `corners` are up-left and up-right, `q` is the texture in `k` earlier colours.
#[inline(always)]
fn class(left: [u16; 2], up: [u16; 2], corners: [u16; 2], q: i32, k: usize, black: i32) -> (usize, i64) {
    let bright = ((left[0] as i32 + up[0] as i32) / 2 - black).max(0) as i64;
    let mut g = [left, up, corners].iter().map(|v| v[0].abs_diff(v[1]) as i32).sum::<i32>();
    if k > 0 {
        g += q * 3 / (2 * k as i32);
    }
    let g = g as i64;
    (bit_len(bright).saturating_sub(3).min(BRIGHT - 1), g * g * 256 / (bright + 100))
}

/// The same for pixel `i` of a plane that is already complete.
fn class_at(cur: &[u16], prev: &[Vec<u16>], i: usize, s: usize, black: i32) -> (usize, i64) {
    let q = prev.iter().map(|p| p[i - 1].abs_diff(p[i + 1]) as i32 + p[i - s].abs_diff(p[i + s]) as i32).sum();
    class([cur[i - 1], cur[i - 2]], [cur[i - s], cur[i - 2 * s]], [cur[i - s - 1], cur[i - s + 1]], q, prev.len(), black)
}

/// Visit the neighbours used for prediction, in weight order, as short rows.
#[inline(always)]
fn neighbours(cur: &[u16], prev: &[Vec<u16>], i: usize, s: usize, mut visit: impl FnMut(usize, &[u16])) {
    visit(0, &cur[i - 2 * s - 2..i - 2 * s + 3]);
    visit(5, &cur[i - s - 2..i - s + 3]);
    visit(10, &cur[i - 2..i]);
    for (q, p) in prev.iter().enumerate() {
        for r in 0..5 {
            let at = i + r * s - 2 * s - 2;
            visit(SAME + PREV * q + 5 * r, &p[at..at + 5]);
        }
    }
}

// --- fitting the predictor (encoder only, so floating point is fine here)

const TOGETHER: usize = 8; // samples added at once, to load and store the sums less often

/// Sums for least squares, for one class: X'X (upper triangle) and X'y. The last column of X is the constant 1.
/// Whole numbers, so the order of the samples makes no difference.
#[derive(Clone)]
struct Sums {
    n: usize,
    xx: Vec<i64>,
    xy: Vec<i64>,
    /// Samples not added yet: each is a row of X followed by y.
    new: Vec<i32>,
}

impl Sums {
    fn new(m: usize) -> Sums {
        Sums { n: 0, xx: vec![0; m * m], xy: vec![0; m], new: Vec::with_capacity(TOGETHER * (m + 1)) }
    }
    fn add(&mut self, x: &[i32], y: i32) {
        self.n += 1;
        self.new.extend(x);
        self.new.push(y);
        if self.new.len() == TOGETHER * (x.len() + 1) {
            self.flush();
        }
    }
    fn flush(&mut self) {
        let m = self.xy.len();
        self.new.resize(TOGETHER * (m + 1), 0); // samples of zeros add nothing
        let rows: [&[i32]; TOGETHER] = std::array::from_fn(|r| &self.new[r * (m + 1)..][..m + 1]);
        for (a, (sums, xy)) in self.xx.chunks_exact_mut(m).zip(&mut self.xy).enumerate() {
            let sums = &mut sums[a..];
            let n = sums.len();
            let xa = rows.map(|r| r[a] as i64);
            let [r0, r1, r2, r3, r4, r5, r6, r7] = rows.map(|r| &r[a..][..n]);
            for i in 0..n {
                sums[i] += xa[0] * r0[i] as i64 + xa[1] * r1[i] as i64 + xa[2] * r2[i] as i64 + xa[3] * r3[i] as i64
                    + xa[4] * r4[i] as i64 + xa[5] * r5[i] as i64 + xa[6] * r6[i] as i64 + xa[7] * r7[i] as i64;
            }
            *xy += rows.iter().zip(xa).map(|(r, x)| x * r[m] as i64).sum::<i64>();
        }
        self.new.clear();
    }
    fn merge(&mut self, o: &Sums) {
        self.n += o.n;
        self.xx.iter_mut().zip(&o.xx).for_each(|(a, b)| *a += b);
        self.xy.iter_mut().zip(&o.xy).for_each(|(a, b)| *a += b);
    }
    /// Least squares pulled slightly towards `base`, which also keeps flat or clipped areas solvable (Cholesky).
    fn solve(&self, base: &[f64]) -> Option<Vec<f64>> {
        let m = base.len();
        let at = |a: usize, b: usize| self.xx[a.min(b) * m + a.max(b)] as f64;
        let mut x: Vec<f64> = (0..m).map(|a| self.xy[a] as f64 - (0..m).map(|b| at(a, b) * base[b]).sum::<f64>()).collect();
        let mut l = vec![0.0; m * m];
        for a in 0..m {
            for b in 0..=a {
                let dot: f64 = (0..b).map(|c| l[a * m + c] * l[b * m + c]).sum();
                if a == b {
                    let d = at(a, a) + 1000.0 - dot;
                    if d.is_nan() || d <= 0.0 {
                        return None;
                    }
                    l[a * m + a] = d.sqrt();
                } else {
                    l[a * m + b] = (at(a, b) - dot) / l[b * m + b];
                }
            }
        }
        for a in 0..m {
            let dot: f64 = (0..a).map(|c| l[a * m + c] * x[c]).sum();
            x[a] = (x[a] - dot) / l[a * m + a];
        }
        for a in (0..m).rev() {
            let dot: f64 = (a + 1..m).map(|c| l[c * m + a] * x[c]).sum();
            x[a] = (x[a] - dot) / l[a * m + a];
        }
        Some(x.iter().zip(base).map(|(d, b)| d + b).collect())
    }
}

/// Pseudo-random pixel positions, away from the strip's edges, in memory order because jumping around is slow.
fn samples(s: &Strip, seed: u64) -> Vec<u32> {
    let (h, w, stride, mut r) = (s.h as u64 - 4, s.width() as u64 - 4, s.stride, seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let mut at: Vec<u32> = (0..SAMPLES / STRIPS).map(|_| {
        r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let (y, x) = (((r >> 32) * h) >> 32, ((r & 0xFFFF_FFFF) * w) >> 32);
        ((PAD + 2 + y as usize) * stride + PAD + 2 + x as usize) as u32
    }).collect();
    at.sort_unstable();
    at
}

fn fit(strips: &[Strip], k: usize) -> Weights {
    let m = features(k) + 1;
    // per strip: position, brightness class and texture of each sample
    let picked: Vec<Vec<(u32, usize, i64)>> = strips
        .par_iter()
        .enumerate()
        .map(|(n, s)| {
            let class = |i: u32| class_at(&s.px[k], &s.px[..k], i as usize, s.stride, s.black);
            samples(s, n as u64 + 1).into_iter().map(|i| (i, class(i).0, class(i).1)).collect()
        })
        .collect();
    let mut textures: Vec<i64> = picked.iter().flatten().map(|p| p.2).collect();
    let limits: [i64; TEXTURE - 1] = std::array::from_fn(|i| {
        let at = textures.len() * (i + 1) / TEXTURE;
        *textures.select_nth_unstable(at).1
    });
    let sums = strips
        .par_iter()
        .zip(&picked)
        .map(|(s, picked)| {
            let mut sums = vec![Sums::new(m); BRIGHT * TEXTURE];
            let mut x = vec![1; m];
            for &(i, b, t) in picked {
                let i = i as usize;
                neighbours(&s.px[k], &s.px[..k], i, s.stride, |at, v| {
                    x[at..at + v.len()].iter_mut().zip(v).for_each(|(x, &v)| *x = v as i32 - s.black);
                });
                sums[b * TEXTURE + limits.iter().filter(|&&l| t >= l).count()].add(&x, s.px[k][i] as i32 - s.black);
            }
            sums.iter_mut().for_each(Sums::flush);
            sums
        })
        .reduce_with(|mut a, b| {
            a.iter_mut().zip(&b).for_each(|(a, b)| a.merge(b));
            a
        })
        .unwrap();
    let mut all = Sums::new(m);
    sums.iter().for_each(|s| all.merge(s));
    let mut left = vec![0.0; m];
    left[SAME - 1] = 1.0; // "same as the pixel to the left", if nothing better can be fitted
    let base = all.solve(&left).unwrap_or(left);
    let w = sums
        .par_iter()
        .flat_map_iter(|s| {
            let c = if s.n > 5 * m { s.solve(&base) } else { None }.unwrap_or_else(|| base.clone());
            c.into_iter().map(|v| (v * (1 << WSH) as f64).round() as i32)
        })
        .collect();
    Weights { limits, w }
}

// --- adaptive binary arithmetic coder

/// Chance that the next bit is 1 (16 bits), and how many bits it has seen.
#[derive(Clone, Copy)]
struct Bit {
    p: u16,
    n: u16,
}
const HALF: Bit = Bit { p: 1 << 15, n: 0 };
const LIMIT: usize = 384;
/// Learning rate after n bits: 1 / (n + 1.6), in 16-bit fixed point.
static RATE: [u32; LIMIT] = {
    let (mut t, mut n) = ([0; LIMIT], 0);
    while n < LIMIT {
        t[n] = (655360 / (10 * n + 16)) as u32;
        n += 1;
    }
    t
};

impl Bit {
    #[inline(always)]
    fn learn(&mut self, bit: bool) {
        let (p, r) = (self.p as u32, RATE[self.n as usize]);
        self.p = if bit { p + (((65535 - p) * r) >> 16) } else { p - ((p * r) >> 16) } as u16;
        self.n = (self.n + 1).min(LIMIT as u16 - 1);
    }
}

/// Two streams: decisions with a known chance, arithmetic coded, and plain bits.
struct Coder<'a> {
    lo: u32,
    hi: u32,
    x: u32,
    input: &'a [u8],
    pos: usize,
    out: Vec<u8>,
    bits: &'a [u8],
    bits_pos: usize,
    bits_out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl<'a> Coder<'a> {
    fn new(input: &'a [u8], bits: &'a [u8]) -> Self {
        let x = (0..4).fold(0, |x, i| x << 8 | input.get(i).copied().unwrap_or(0) as u32);
        Coder { lo: 0, hi: u32::MAX, x, input, pos: 4, out: Vec::new(), bits, bits_pos: 0, bits_out: Vec::new(), acc: 0, n: 0 }
    }
    /// The strip: size of the arithmetic coded part, that part, then the plain bits.
    fn finish(mut self) -> Vec<u8> {
        self.plain::<true>(0, 16);
        self.plain::<true>(0, 15); // push out the last, partly filled 32 bits
        self.out.extend(self.lo.to_be_bytes());
        [&(self.out.len() as u32).to_le_bytes()[..], &self.out, &self.bits_out].concat()
    }
    /// Write the lowest `n` bits of `v` as they are (ENC), or read `n` bits. At most 20.
    #[inline(always)]
    fn plain<const ENC: bool>(&mut self, v: u32, n: u32) -> u32 {
        if ENC {
            self.acc = self.acc << n | v as u64;
            self.n += n;
            if self.n >= 32 {
                self.n -= 32;
                self.bits_out.extend(((self.acc >> self.n) as u32).to_be_bytes());
            }
            v
        } else {
            if self.n < n {
                let next = self.bits.get(self.bits_pos..self.bits_pos + 4).map_or(0, |b| u32::from_be_bytes(b.try_into().unwrap()));
                self.acc = self.acc << 32 | next as u64;
                self.bits_pos += 4;
                self.n += 32;
            }
            self.n -= n;
            (self.acc >> self.n) as u32 & ((1 << n) - 1)
        }
    }
    /// Code one bit (ENC) or read one (`bit` is then ignored), given the chance `p` (16 bits) that it is 1.
    #[inline(always)]
    fn code<const ENC: bool>(&mut self, bit: bool, p: u32) -> bool {
        let mid = self.lo + (((self.hi - self.lo) as u64 * p.clamp(24, 65512) as u64) >> 16) as u32;
        let bit = if ENC { bit } else { self.x <= mid };
        if bit { self.hi = mid } else { self.lo = mid + 1 }
        while (self.lo ^ self.hi) >> 24 == 0 {
            if ENC {
                self.out.push((self.hi >> 24) as u8);
            } else {
                self.x = self.x << 8 | self.input.get(self.pos).copied().unwrap_or(0) as u32;
                self.pos += 1;
            }
            self.lo <<= 8;
            self.hi = self.hi << 8 | 255;
        }
        bit
    }
    /// Code one bit with the average of two models that look at the surroundings differently.
    #[inline(always)]
    fn two<const ENC: bool>(&mut self, bit: bool, a: &mut Bit, b: &mut Bit) -> bool {
        let bit = self.code::<ENC>(bit, (a.p as u32 + b.p as u32) >> 1);
        a.learn(bit);
        b.learn(bit);
        bit
    }
}

/// What has been learned in one context: the size of the error, and the two bits below its leading one.
#[derive(Clone)]
struct Model {
    len: [Bit; SYM],
    top: [[Bit; 4]; SYM],
}
const NEW: Model = Model { len: [HALF; SYM], top: [[HALF; 4]; SYM] };

/// One class of weights, arranged so that 8 pixels can be multiplied at once. Each row has 5 weights and 3 zeros.
struct Fast<const ROWS: usize> {
    rows: [[i32; 8]; ROWS],
    left: [i32; 2],
    bias: i32,
}

impl<const ROWS: usize> Fast<ROWS> {
    /// `w` is in the order of `neighbours`. Sums wrap around at 32 bits, which is the same for coding and decoding.
    fn new(w: &[i32], black: i32) -> Self {
        let (w, bias) = w.split_at(w.len() - 1);
        let total = w.iter().fold(0i32, |s, &w| s.wrapping_add(w));
        let mut rows = [[0; 8]; ROWS];
        for (r, row) in rows.iter_mut().enumerate() {
            let at = if r < 2 { 5 * r } else { SAME + 5 * (r - 2) };
            row[..5].copy_from_slice(&w[at..at + 5]);
        }
        let bias = bias[0].wrapping_add(1 << (WSH - 1)).wrapping_sub(total.wrapping_mul(black));
        Fast { rows, left: [w[SAME - 1], w[SAME - 2]], bias }
    }
    /// Weighted sum of the pixels around column `x`. `px` are the rows they're in, two pixels further left.
    #[inline(always)]
    fn sum(&self, px: &[&[u16]; ROWS], x: usize, left: [u16; 2]) -> i32 {
        let mut sums = [0i32; 8];
        for (w, row) in self.rows.iter().zip(px) {
            let v: &[u16; 8] = row[x..x + 8].try_into().unwrap();
            for i in 0..8 {
                sums[i] = sums[i].wrapping_add(w[i].wrapping_mul(v[i] as i32));
            }
        }
        let side = self.left[0].wrapping_mul(left[0] as i32).wrapping_add(self.left[1].wrapping_mul(left[1] as i32));
        sums.iter().fold(self.bias.wrapping_add(side), |s, &v| s.wrapping_add(v))
    }
}

/// Code (ENC) or decode one colour of a strip. `K` is its place in the coding order, `ROWS` = 2 + 5 * K.
fn code_plane<const ENC: bool, const K: usize, const ROWS: usize>(s: &mut Strip, wt: &Weights, c: &mut Coder) {
    let (h, w, stride, black, max) = (s.h, s.width(), s.stride, s.black, s.max);
    let (prev, cur) = s.px.split_at_mut(K);
    let cur = &mut cur[0][..];
    let (prev_err, err) = s.err.split_at_mut(K);
    let err = &mut err[0][..];
    let weights: Vec<Fast<ROWS>> = wt.w.chunks_exact(features(K) + 1).map(|w| Fast::new(w, black)).collect();

    let mut model1 = vec![NEW; ACT * LUMA];
    let mut model2 = vec![NEW; TEXTURE * LUMA * 16];
    let mut bias = vec![(0i64, 0i64); ACT * LUMA]; // per context: sum and count of recent errors

    // the two rows above, nearest first
    let mut up = [vec![black as u16; stride], vec![black as u16; stride]];
    // per pixel: texture and prediction errors in the earlier colours
    let (mut texture_before, mut errors_before) = (vec![0i32; w], vec![0i32; w]);

    for y in 0..h {
        let row = (PAD + y) * stride;
        let (above, rest) = cur.split_at_mut(row);
        let now = &mut rest[..stride];
        if y > 0 {
            up[0].copy_from_slice(&above[row - stride..]);
            up[1].copy_from_slice(&above[row - 2 * stride..row - stride]);
        }
        let (err_above, rest) = err.split_at_mut(row);
        let err_now = &mut rest[PAD..PAD + w];
        let err_up = &err_above[row - stride + PAD - 1..][..w + 2]; // starts one pixel to the left
        let err_up2 = &err_above[row - 2 * stride + PAD..][..w];

        texture_before.fill(0);
        errors_before.fill(0);
        for (p, e) in prev.iter().zip(prev_err.iter()) {
            let at = row + PAD;
            let (l, r, u, d) = (&p[at - 1..][..w], &p[at + 1..][..w], &p[at - stride..][..w], &p[at + stride..][..w]);
            for (x, q) in texture_before.iter_mut().enumerate() {
                *q += l[x].abs_diff(r[x]) as i32 + u[x].abs_diff(d[x]) as i32;
            }
            let (l, m, r, u, d) = (&e[at - 1..][..w], &e[at..][..w], &e[at + 1..][..w], &e[at - stride..][..w], &e[at + stride..][..w]);
            for (x, q) in errors_before.iter_mut().enumerate() {
                *q += 2 * m[x] as i32 + r[x] as i32 + d[x] as i32 + u[x] as i32 + l[x] as i32;
            }
        }

        // left margin: the first pixel of the row above
        let edge = if y > 0 { up[0][PAD] } else { black as u16 };
        now[..PAD].fill(edge);
        let mut left = [edge; 2];
        let mut err_left = [0i32; 2];
        for x in 0..w {
            let i = PAD + x;
            let around = &up[0][i - 1..i + 2];
            let (cb, texture) = class(left, [around[1], up[1][i]], [around[0], around[2]], texture_before[x], K, black);
            let ct = wt.limits.iter().filter(|&&l| texture >= l).count();
            let rows: [&[u16]; ROWS] = std::array::from_fn(|r| match r {
                0 => &up[1][PAD - 2..],
                1 => &up[0][PAD - 2..],
                _ => &prev[(r - 2) / 5][row + ((r - 2) % 5) * stride - 2 * stride + PAD - 2..],
            });
            let first = ((weights[cb * TEXTURE + ct].sum(&rows, x, left) >> WSH) + black).clamp(0, max);

            // how wrong were the predictions around here?
            let e3 = &err_up[x..x + 3];
            let mut a = 2 * (err_left[0] + e3[1] as i32) + e3[0] as i32 + e3[2] as i32 + err_left[1] + err_up2[x] as i32;
            if K > 0 {
                a += errors_before[x] * 4 / (3 * K as i32);
            }
            let al = bit_len(a as i64);
            let act = (4 * al + if al >= 3 { (a >> (al - 3)) as usize & 3 } else { 0 }).min(ACT - 1);
            let b = (first - black) as i64;
            let bl = bit_len(b);
            let luma = (2 * bl + if bl >= 2 { (b >> (bl - 2)) as usize & 1 } else { 0 }).min(LUMA - 1);
            let c1 = act * LUMA + luma;
            let (m1, m2) = (&mut model1[c1], &mut model2[(ct * LUMA + luma) * 16 + act / 4]);

            // correct the average error seen in this context, rounded to nearest
            let context = &mut bias[c1];
            let (bs, bn) = *context;
            let pred = first as i64 + if bn > 0 { bs.signum() * ((bs.abs() + bn / 2) / bn) } else { 0 };

            // How many bits does the error need? Start at the size that's usual here, then go up or down one at a time.
            let e = if ENC { now[i] as i64 - pred } else { 0 };
            let size = e.unsigned_abs() as u32;
            let len = (32 - size.leading_zeros()) as usize;
            let mut t = al.saturating_sub(if K > 0 { 4 } else { 3 }).min(SYM - 2);
            if c.two::<ENC>(len > t, &mut m1.len[t], &mut m2.len[t]) {
                t += 1;
                while t < SYM - 1 && c.two::<ENC>(len > t, &mut m1.len[t], &mut m2.len[t]) {
                    t += 1;
                }
            } else {
                while t > 0 && !c.two::<ENC>(len >= t, &mut m1.len[t - 1], &mut m2.len[t - 1]) {
                    t -= 1;
                }
            }
            // then the two bits below the leading one, and the rest with the sign, which are as good as random
            let mut mag = (t > 0) as u32;
            for pos in (t.saturating_sub(3)..t.saturating_sub(1)).rev() {
                let n = mag as usize;
                mag = mag << 1 | c.two::<ENC>(size >> pos & 1 == 1, &mut m1.top[t][n], &mut m2.top[t][n]) as u32;
            }
            let mut negative = false;
            if t > 0 {
                let rest = t.saturating_sub(3) as u32;
                let bits = c.plain::<ENC>((size & ((1 << rest) - 1)) << 1 | (e < 0) as u32, rest + 1);
                mag = mag << rest | bits >> 1;
                negative = bits & 1 == 1;
            }
            if !ENC {
                // the clamp only matters for damaged files, which the hash check then refuses
                now[i] = (pred + if negative { -(mag as i64) } else { mag as i64 }).clamp(0, max as i64) as u16;
            }
            let v = now[i];
            let mag = mag.min(u16::MAX as u32);
            err_now[x] = mag as u16;
            err_left = [mag as i32, err_left[0]];
            left = [v, left[0]];
            *context = (bs + v as i64 - first as i64, bn + 1);
            if context.1 >= 1024 {
                *context = (context.0 / 2, context.1 / 2);
            }
            if y == 0 {
                // nothing above the first row yet: pretend it looks like the pixel just coded
                up.iter_mut().for_each(|u| u[i + 1..=i + PAD - 1].fill(v));
            }
        }
        now[PAD + w..].fill(left[0]);
        if y == 0 {
            above[row - stride..].copy_from_slice(&up[0]);
            above[row - 2 * stride..row - stride].copy_from_slice(&up[1]);
        }
    }
    // repeat the edge rows, for the colours that look at this one later
    let n = stride;
    for y in 0..PAD {
        cur.copy_within(PAD * n..(PAD + 1) * n, y * n);
        cur.copy_within((PAD + h - 1) * n..(PAD + h) * n, (PAD + h + y) * n);
    }
}

/// Code (ENC) or decode all colours of a strip.
fn code_strip<const ENC: bool>(s: &mut Strip, weights: &[Weights], c: &mut Coder) {
    code_plane::<ENC, 0, 2>(s, &weights[0], c);
    code_plane::<ENC, 1, 7>(s, &weights[1], c);
    code_plane::<ENC, 2, 12>(s, &weights[2], c);
    code_plane::<ENC, 3, 17>(s, &weights[3], c);
}

/// Where each strip starts and ends, in rows of the half-height colour planes.
fn bounds(h: usize) -> Vec<(usize, usize)> {
    (0..STRIPS).map(|i| (h / 2 * i / STRIPS, h / 2 * (i + 1) / STRIPS)).collect()
}

/// Compress the pixels: predictor weights and one byte stream per strip.
pub fn encode(img: &[u16], h: usize, w: usize, black: i32, max: i32) -> (Vec<Weights>, Vec<Vec<u8>>) {
    let mut strips: Vec<Strip> = bounds(h)
        .into_par_iter()
        .map(|(y0, y1)| {
            let mut s = Strip::new(y1 - y0, w / 2, black, max);
            for (k, o) in ORDER.into_iter().enumerate() {
                for y in 0..y1 - y0 {
                    let src = &img[(2 * (y0 + y) + (o >> 1)) * w..][..w];
                    let dst = &mut s.px[k][(PAD + y) * s.stride + PAD..][..w / 2];
                    dst.iter_mut().zip(src.iter().skip(o & 1).step_by(2)).for_each(|(d, &v)| *d = v);
                }
            }
            s
        })
        .collect();
    let weights: Vec<Weights> = (0..4).map(|k| fit(&strips, k)).collect();
    let streams = strips
        .par_iter_mut()
        .map(|s| {
            let mut c = Coder::new(&[], &[]);
            code_strip::<true>(s, &weights, &mut c);
            c.finish()
        })
        .collect();
    (weights, streams)
}

/// Rebuild the pixels from `encode`'s output.
pub fn decode(h: usize, w: usize, black: i32, max: i32, weights: &[Weights], streams: &[&[u8]]) -> Res<Vec<u16>> {
    if weights.len() != 4 || streams.len() != STRIPS {
        return Err(Error::Corrupt("wrong number of strips"));
    }
    let mut img = vec![0u16; h * w];
    let mut rest = &mut img[..];
    let mut jobs = Vec::new();
    for ((y0, y1), &stream) in bounds(h).into_iter().zip(streams) {
        let (rows, tail) = rest.split_at_mut((y1 - y0) * 2 * w);
        rest = tail;
        jobs.push((y1 - y0, rows, stream));
    }
    jobs.into_par_iter().try_for_each(|(n, rows, stream)| {
        let mut s = Strip::new(n, w / 2, black, max);
        let (size, stream) = stream.split_at_checked(4).ok_or(Error::Corrupt("strip is cut short"))?;
        let (coded, bits) = stream.split_at_checked(u32_at(size, 0)?).ok_or(Error::Corrupt("strip is cut short"))?;
        let mut c = Coder::new(coded, bits);
        code_strip::<false>(&mut s, weights, &mut c);
        for (k, o) in ORDER.into_iter().enumerate() {
            for y in 0..n {
                let src = &s.px[k][(PAD + y) * s.stride + PAD..][..w / 2];
                let dst = &mut rows[(2 * y + (o >> 1)) * w..][..w];
                dst.iter_mut().skip(o & 1).step_by(2).zip(src).for_each(|(d, &v)| *d = v);
            }
        }
        Res::Ok(())
    })?;
    Ok(img)
}

impl Weights {
    pub fn write(&self, out: &mut Vec<u8>) {
        self.limits.iter().for_each(|l| out.extend(l.to_le_bytes()));
        self.w.iter().for_each(|w| out.extend(w.to_le_bytes()));
    }
    /// Read the weights of all four colours back.
    pub fn read_all(d: &[u8]) -> Res<Vec<Weights>> {
        let mut at = 0;
        let all = (0..4)
            .map(|k| {
                let (n, m) = (8 * (TEXTURE - 1), 4 * BRIGHT * TEXTURE * (features(k) + 1));
                let l = bytes(d, at, n)?;
                let w = bytes(d, at + n, m)?;
                at += n + m;
                Ok(Weights {
                    limits: std::array::from_fn(|i| i64::from_le_bytes(l[8 * i..8 * i + 8].try_into().unwrap())),
                    w: w.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect(),
                })
            })
            .collect::<Res<Vec<_>>>()?;
        if at != d.len() { Err(Error::Corrupt("unexpected weights")) } else { Ok(all) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(img: &[u16], h: usize, w: usize, max: i32) -> usize {
        let (wt, st) = encode(img, h, w, 1000, max);
        let mut raw = Vec::new();
        wt.iter().for_each(|w| w.write(&mut raw));
        let st: Vec<&[u8]> = st.iter().map(|s| &s[..]).collect();
        assert!(decode(h, w, 1000, max, &Weights::read_all(&raw).unwrap(), &st).unwrap() == img);
        st.iter().map(|s| s.len()).sum()
    }

    #[test]
    fn pixels_round_trip() {
        let (h, w) = (130, 70); // strips of uneven height
        let mut seed = 7u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 16
        };
        for max in [(1 << 14) - 1, (1 << 16) - 1] {
            let noise: Vec<u16> = (0..h * w).map(|_| (rnd() & max as u32) as u16).collect();
            let extremes: Vec<u16> = (0..h * w).map(|_| if rnd() & 1 == 0 { 0 } else { max as u16 }).collect();
            let smooth: Vec<u16> = (0..h * w).map(|i| (2000 + i / w * 20 + i % w * 9) as u16 + (rnd() & 15) as u16).collect();
            round_trip(&noise, h, w, max);
            round_trip(&extremes, h, w, max);
            assert!(round_trip(&smooth, h, w, max) < h * w);
            assert!(round_trip(&vec![max as u16; h * w], h, w, max) < h * w / 8);
            round_trip(&vec![0; 64 * 64], 64, 64, max);
        }
    }
}
