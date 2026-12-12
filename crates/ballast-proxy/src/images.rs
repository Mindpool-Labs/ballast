// SPDX-License-Identifier: Apache-2.0
use crate::chat::PlanRejection;
use base64::{engine::general_purpose::STANDARD, Engine as _};
use zeroize::Zeroizing;
const BAD: PlanRejection = PlanRejection::Invalid("invalid image");
#[derive(Default)]
pub(crate) struct Images {
    count: usize,
    total: usize,
    pub tokens: u64,
}
impl Images {
    pub fn uri(&mut self, url: &str, user: bool) -> Result<(), PlanRejection> {
        let (mime, data) = url
            .strip_prefix("data:")
            .and_then(|s| s.split_once(";base64,"))
            .ok_or(BAD)?;
        self.add(mime, data, user)
    }
    pub fn add(&mut self, mime: &str, data: &str, user: bool) -> Result<(), PlanRejection> {
        if !user || self.count >= 8 || data.len() > 5_592_408 {
            return Err(BAD);
        }
        let bytes = Zeroizing::new(STANDARD.decode(data).map_err(|_| BAD)?);
        self.total = self.total.saturating_add(bytes.len());
        if bytes.len() > 4_194_304 || self.total > 8_388_608 {
            return Err(BAD);
        }
        let (w, h) = dimensions(mime, &bytes).ok_or(BAD)?;
        let pixels = area(w, h).ok_or(BAD)?;
        self.tokens = self.tokens.saturating_add(u64::from(
            pixels.div_ceil(784).saturating_add(256).max(1024),
        ));
        self.count = self.count.saturating_add(1);
        Ok(())
    }
}
fn area(w: u32, h: u32) -> Option<u32> {
    if !(1..=4096).contains(&w) || !(1..=4096).contains(&h) {
        return None;
    }
    w.checked_mul(h).filter(|p| *p <= 4_194_304)
}
fn take<'a>(b: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
    let (a, rest) = b.split_at_checked(n)?;
    *b = rest;
    Some(a)
}
fn byte(b: &mut &[u8]) -> Option<u8> {
    take(b, 1)?.first().copied()
}
fn le(b: &mut &[u8]) -> Option<u32> {
    Some(u32::from(u16::from_le_bytes(take(b, 2)?.try_into().ok()?)))
}
fn be(b: &mut &[u8]) -> Option<u32> {
    Some(u32::from(u16::from_be_bytes(take(b, 2)?.try_into().ok()?)))
}
fn long(b: &mut &[u8]) -> Option<u32> {
    Some(u32::from_be_bytes(take(b, 4)?.try_into().ok()?))
}
fn dimensions(mime: &str, mut b: &[u8]) -> Option<(u32, u32)> {
    match mime {
        "image/png" => {
            b = b.strip_prefix(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR")?;
            let dims = (long(&mut b)?, long(&mut b)?);
            if b.windows(4).any(|s| s == b"acTL") {
                return None;
            }
            Some(dims)
        }
        "image/jpeg" => {
            b = b.strip_prefix(b"\xff\xd8")?;
            while byte(&mut b)? == 255 {
                let mut tag = byte(&mut b)?;
                while tag == 255 {
                    tag = byte(&mut b)?;
                }
                if matches!(tag, 0xda | 0xd9) {
                    return None;
                }
                let n = be(&mut b)?.checked_sub(2)?;
                let mut segment = take(&mut b, usize::try_from(n).ok()?)?;
                if matches!(tag,0xc0..=0xc3|0xc5..=0xc7|0xc9..=0xcb|0xcd..=0xcf) {
                    byte(&mut segment)?;
                    let h = be(&mut segment)?;
                    return Some((be(&mut segment)?, h));
                }
            }
            None
        }
        "image/gif" => gif(b),
        "image/webp" => webp(b),
        _ => None,
    }
}
fn table(b: &mut &[u8], flags: u8) -> Option<()> {
    if flags & 128 != 0 {
        take(b, 6usize.checked_shl(u32::from(flags & 7))?)?;
    }
    Some(())
}
fn gif(mut b: &[u8]) -> Option<(u32, u32)> {
    if !matches!(take(&mut b, 6)?, b"GIF87a" | b"GIF89a") {
        return None;
    }
    let (w, h) = (le(&mut b)?, le(&mut b)?);
    let flags = byte(&mut b)?;
    take(&mut b, 2)?;
    table(&mut b, flags)?;
    let mut seen = false;
    loop {
        match byte(&mut b)? {
            0x3b if seen && b.is_empty() => return Some((w, h)),
            0x21 => {
                byte(&mut b)?;
            }
            0x2c if !seen => {
                seen = true;
                let (left, top, fw, fh) = (le(&mut b)?, le(&mut b)?, le(&mut b)?, le(&mut b)?);
                area(fw, fh)?;
                if left.checked_add(fw)? > w || top.checked_add(fh)? > h {
                    return None;
                }
                let flags = byte(&mut b)?;
                table(&mut b, flags)?;
                byte(&mut b)?;
            }
            _ => return None,
        }
        loop {
            let n = byte(&mut b)?;
            if n == 0 {
                break;
            }
            take(&mut b, usize::from(n))?;
        }
    }
}
fn webp(mut b: &[u8]) -> Option<(u32, u32)> {
    b = b.strip_prefix(b"RIFF")?;
    take(&mut b, 4)?;
    b = b.strip_prefix(b"WEBP")?;
    let mut dims = None;
    let mut frame = false;
    while !b.is_empty() {
        let kind = take(&mut b, 4)?;
        let n = usize::try_from(long(&mut b)?.swap_bytes()).ok()?;
        let mut chunk = take(&mut b, n)?;
        if n % 2 != 0 {
            take(&mut b, 1)?;
        }
        let size = match kind {
            b"VP8X" if dims.is_none() => {
                if byte(&mut chunk)? & 2 != 0 {
                    return None;
                }
                take(&mut chunk, 3)?;
                let mut dim = || {
                    Some((le(&mut chunk)? | (u32::from(byte(&mut chunk)?) << 16)).saturating_add(1))
                };
                (dim()?, dim()?)
            }
            b"VP8L" if !frame => {
                frame = true;
                chunk = chunk.strip_prefix(&[47])?;
                let bits = long(&mut chunk)?.swap_bytes();
                (
                    (bits & 16383).saturating_add(1),
                    ((bits >> 14) & 16383).saturating_add(1),
                )
            }
            b"VP8 " if !frame => {
                frame = true;
                take(&mut chunk, 3)?;
                chunk = chunk.strip_prefix(b"\x9d\x01\x2a")?;
                (le(&mut chunk)? & 16383, le(&mut chunk)? & 16383)
            }
            b"ANIM" | b"ANMF" | b"VP8X" | b"VP8L" | b"VP8 " => return None,
            _ => continue,
        };
        if dims.is_some_and(|d| d != size) {
            return None;
        }
        dims = Some(size);
    }
    dims
}
#[test]
fn gif_frame_must_fit_screen() {
    let mut data = b"GIF89a\x40\0\x40\0\0\0\0\x2c\0\0\0\0\x41\0\x40\0\0\x02\x01\x2c\0\x3b".to_vec();
    assert!(gif(&data).is_none());
    if let Some(w) = data.get_mut(18) {
        *w = 64;
    }
    assert_eq!(gif(&data), Some((64, 64)));
}

#[test]
fn image_allowlist_and_bounds() -> Result<(), PlanRejection> {
    let mut images = Images::default();
    for url in [
        "https://invalid",
        "http://invalid",
        "file:///x",
        "ftp://invalid",
        "data:image/svg+xml;base64,WA==",
        "data:image/png;base64, YQ==",
        "data:image/gif;base64,YQ==",
    ] {
        assert!(images.uri(url, true).is_err());
    }
    let png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\x01\0\0\0\x01\0";
    assert!(dimensions("image/png", &[png.as_slice(), b"acTL"].concat()).is_none());
    assert!(area(4096, 1025).is_none());
    assert!(area(4097, 1).is_none());
    assert!(area(0, 1).is_none());
    assert_eq!(
        dimensions("image/jpeg", b"\xff\xd8\xff\xc0\0\x07\x08\0\x10\0\x20"),
        Some((32, 16))
    );
    assert_eq!(
        dimensions(
            "image/webp",
            b"RIFF\0\0\0\0WEBPVP8L\x05\0\0\0\x2f\0\0\0\0\0"
        ),
        Some((1, 1))
    );
    let data = STANDARD.encode(png);
    for _ in 0..8 {
        images.add("image/png", &data, true)?;
    }
    assert_eq!(images.tokens, 8192);
    assert!(images.add("image/png", &data, true).is_err());
    Ok(())
}
