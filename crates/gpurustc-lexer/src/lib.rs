//! Parallel 9-state DFA Monoid Lexer & Structural Brace-Depth Scanner for Rust.
//!
//! Algorithm (matches `cuda/gpurustc_kernels.cu` byte-for-byte):
//! 1. Each input byte maps independently to a 9-state transition function
//!    `T: [0..9) -> [0..9)` (`DfaTrans`).
//! 2. Function composition `(A ∘ B)(s) = B(A(s))` is associative, forming a
//!    finite transformation monoid.
//! 3. An inclusive parallel prefix scan resolves the exact lexical state after
//!    every byte in `O(log N)` depth with zero sequential dependencies.
//! 4. A second parallel pass computes structural brace depth (`{` = +1, `}` = -1)
//!    on non-string, non-comment bytes and extracts flat `Token` spans.

use gpurustc_ir::{Token, TokenKind};

pub const NUM_STATES: usize = 9;

/// 9 lexical states of the Rust DFA monoid.
pub const ST_NORMAL: u8 = 0;
pub const ST_IDENT: u8 = 1;
pub const ST_NUMBER: u8 = 2;
pub const ST_STRING: u8 = 3;
pub const ST_STRING_ESC: u8 = 4;
pub const ST_SLASH: u8 = 5;
pub const ST_LINE_COMMENT: u8 = 6;
pub const ST_BLOCK_COMMENT: u8 = 7;
pub const ST_BLOCK_COMMENT_STAR: u8 = 8;

/// Element of the 9-state finite transformation monoid (9 bytes, fits in 2x u32 + 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DfaTrans(pub [u8; NUM_STATES]);

impl DfaTrans {
    pub const IDENTITY: Self = Self([0, 1, 2, 3, 4, 5, 6, 7, 8]);

    /// Associative monoid composition: apply `self` first, then `rhs`.
    #[inline]
    pub const fn compose(self, rhs: Self) -> Self {
        Self([
            rhs.0[self.0[0] as usize],
            rhs.0[self.0[1] as usize],
            rhs.0[self.0[2] as usize],
            rhs.0[self.0[3] as usize],
            rhs.0[self.0[4] as usize],
            rhs.0[self.0[5] as usize],
            rhs.0[self.0[6] as usize],
            rhs.0[self.0[7] as usize],
            rhs.0[self.0[8] as usize],
        ])
    }

    /// Build the 9-state transition table for a single source byte `b`.
    #[inline]
    pub const fn for_byte(b: u8) -> Self {
        let is_alpha = (b >= b'a' && b <= b'z') || (b >= b'A' && b <= b'Z') || b == b'_';
        let is_digit = b >= b'0' && b <= b'9';

        let normal_next = if is_alpha {
            ST_IDENT
        } else if is_digit {
            ST_NUMBER
        } else if b == b'"' {
            ST_STRING
        } else if b == b'/' {
            ST_SLASH
        } else {
            ST_NORMAL
        };

        let ident_next = if is_alpha || is_digit { ST_IDENT } else { normal_next };
        let num_next = if is_digit || is_alpha { ST_NUMBER } else { normal_next };

        let str_next = if b == b'\\' {
            ST_STRING_ESC
        } else if b == b'"' {
            ST_NORMAL
        } else {
            ST_STRING
        };

        let slash_next = if b == b'/' {
            ST_LINE_COMMENT
        } else if b == b'*' {
            ST_BLOCK_COMMENT
        } else {
            normal_next
        };

        let line_cmt_next = if b == b'\n' { ST_NORMAL } else { ST_LINE_COMMENT };
        let blk_cmt_next = if b == b'*' { ST_BLOCK_COMMENT_STAR } else { ST_BLOCK_COMMENT };
        let blk_star_next = if b == b'/' {
            ST_NORMAL
        } else if b == b'*' {
            ST_BLOCK_COMMENT_STAR
        } else {
            ST_BLOCK_COMMENT
        };

        Self([
            normal_next,
            ident_next,
            num_next,
            str_next,
            ST_STRING, // ST_STRING_ESC always returns to ST_STRING
            slash_next,
            line_cmt_next,
            blk_cmt_next,
            blk_star_next,
        ])
    }
}

/// Resolve the exact DFA state after every byte using a 3-pass block-based
/// parallel-style monoid prefix scan over `DfaTrans` (CPU reference matching
/// the 1024-byte block structure of `cuda/gpurustc_kernels.cu` in O(N) time
/// and O(N) memory).
pub fn dfa_monoid_scan_states(src: &[u8]) -> Vec<u8> {
    const BLOCK: usize = 1024;
    let n = src.len();
    if n == 0 {
        return Vec::new();
    }

    let num_blocks = n.div_ceil(BLOCK);
    // Pass 1: reduce each block to a single DfaTrans via monoid composition.
    let mut block_totals = Vec::with_capacity(num_blocks);
    for chunk in src.chunks(BLOCK) {
        let mut acc = DfaTrans::IDENTITY;
        for &b in chunk {
            acc = acc.compose(DfaTrans::for_byte(b));
        }
        block_totals.push(acc);
    }

    // Pass 2: inclusive prefix scan over block_totals.
    for b in 1..num_blocks {
        block_totals[b] = block_totals[b - 1].compose(block_totals[b]);
    }

    // Pass 3: apply each block's exact entry state across its bytes.
    let mut out = vec![0u8; n];
    for (blk_idx, (src_chunk, out_chunk)) in src.chunks(BLOCK).zip(out.chunks_mut(BLOCK)).enumerate()
    {
        let mut st = if blk_idx == 0 {
            ST_NORMAL
        } else {
            block_totals[blk_idx - 1].0[ST_NORMAL as usize]
        };
        for (&b, dst) in src_chunk.iter().zip(out_chunk.iter_mut()) {
            st = DfaTrans::for_byte(b).0[st as usize];
            *dst = st;
        }
    }
    out
}

/// Fast DFA-state token & keyword counter matching `k_token_stats_gpu` bit-for-bit.
/// Returns `[total_tokens, fn_count, struct_count, impl_count]`.
pub fn dfa_token_stats(src: &[u8], states: &[u8]) -> [u64; 4] {
    let n = src.len().min(states.len());
    let mut tok = 0u64;
    let mut fn_c = 0u64;
    let mut struct_c = 0u64;
    let mut impl_c = 0u64;

    for idx in 0..n {
        let st = states[idx];
        let prev_st = if idx == 0 { ST_NORMAL } else { states[idx - 1] };
        let b = src[idx];

        if st == ST_IDENT {
            if prev_st != ST_IDENT {
                tok += 1;
                if b == b'f'
                    && idx + 2 <= n
                    && src[idx + 1] == b'n'
                    && (idx + 2 == n || states[idx + 2] != ST_IDENT)
                {
                    fn_c += 1;
                } else if b == b's'
                    && idx + 6 <= n
                    && &src[idx..idx + 6] == b"struct"
                    && (idx + 6 == n || states[idx + 6] != ST_IDENT)
                {
                    struct_c += 1;
                } else if b == b'i'
                    && idx + 4 <= n
                    && &src[idx..idx + 4] == b"impl"
                    && (idx + 4 == n || states[idx + 4] != ST_IDENT)
                {
                    impl_c += 1;
                }
            }
        } else if st == ST_NUMBER {
            if prev_st != ST_NUMBER {
                tok += 1;
            }
        } else if st == ST_STRING {
            if prev_st != ST_STRING && prev_st != ST_STRING_ESC {
                tok += 1;
            }
        } else if st == ST_SLASH {
            if idx + 1 >= n || (src[idx + 1] != b'/' && src[idx + 1] != b'*') {
                tok += 1;
            }
        } else if st == ST_NORMAL {
            let is_ws = matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0C);
            let is_str_close = b == b'"' && prev_st == ST_STRING;
            let is_blk_close = b == b'/' && prev_st == ST_BLOCK_COMMENT_STAR;
            if !is_ws && !is_str_close && !is_blk_close {
                tok += 1;
            }
        }
    }

    [tok, fn_c, struct_c, impl_c]
}

/// Compute brace nesting depth (`{` = +1, `}` = -1) on active code bytes.
pub fn structural_brace_depths(src: &[u8], states: &[u8]) -> Vec<i32> {
    let n = src.len().min(states.len());
    let mut depths = Vec::with_capacity(n);
    let mut d = 0i32;
    for i in 0..n {
        let b = src[i];
        let st = states[i];
        let active = st == ST_NORMAL;
        if active && b == b'{' {
            d += 1;
        } else if active && b == b'}' {
            d -= 1;
        }
        depths.push(d);
    }
    depths
}

fn classify_ident(s: &[u8]) -> TokenKind {
    match s {
        b"fn" => TokenKind::KwFn,
        b"let" => TokenKind::KwLet,
        b"mut" => TokenKind::KwMut,
        b"if" => TokenKind::KwIf,
        b"else" => TokenKind::KwElse,
        b"while" => TokenKind::KwWhile,
        b"return" => TokenKind::KwReturn,
        b"pub" => TokenKind::KwPub,
        b"struct" => TokenKind::KwStruct,
        b"impl" => TokenKind::KwImpl,
        b"true" => TokenKind::KwTrue,
        b"false" => TokenKind::KwFalse,
        b"loop" => TokenKind::KwLoop,
        b"break" => TokenKind::KwBreak,
        b"continue" => TokenKind::KwContinue,
        b"i64" => TokenKind::KwI64,
        b"u64" => TokenKind::KwU64,
        b"i32" => TokenKind::KwI32,
        b"bool" => TokenKind::KwBool,
        _ => TokenKind::Ident,
    }
}

#[inline]
fn utf8_char_len(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if (first & 0xE0) == 0xC0 {
        2
    } else if (first & 0xF0) == 0xE0 {
        3
    } else if (first & 0xF8) == 0xF0 {
        4
    } else {
        1
    }
}

/// Detect a Rust raw string prefix (`r"..."`, `r#"..."#`, `br#"..."#`, `cr#"..."#`)
/// starting at `i`. Returns `Some((content_start, hash_count))`.
#[inline]
fn raw_string_start(src: &[u8], i: usize, n: usize) -> Option<(usize, usize)> {
    let prefix_len = if src[i] == b'r' {
        1
    } else if (src[i] == b'b' || src[i] == b'c') && i + 1 < n && src[i + 1] == b'r' {
        2
    } else {
        return None;
    };
    let mut j = i + prefix_len;
    let mut hashes = 0usize;
    while j < n && src[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j < n && src[j] == b'"' {
        Some((j + 1, hashes))
    } else {
        None
    }
}

/// Scan from the first byte after the opening `"` of a raw string until the
/// matching `"` followed by `hashes` `#` bytes (or `n` if unterminated).
#[inline]
fn scan_raw_string_end(src: &[u8], content_start: usize, hashes: usize, n: usize) -> usize {
    let mut j = content_start;
    while j < n {
        if src[j] == b'"' {
            let mut k = 0usize;
            while k < hashes && j + 1 + k < n && src[j + 1 + k] == b'#' {
                k += 1;
            }
            if k == hashes {
                return j + 1 + hashes;
            }
        }
        j += 1;
    }
    n
}

/// Scan a possibly nested Rust block comment `/* ... /* ... */ ... */` starting
/// at `i` (where `src[i..i+2] == b"/*"`). Returns `(end_idx, was_nested)`.
#[inline]
fn scan_block_comment_end(src: &[u8], i: usize, n: usize) -> (usize, bool) {
    let mut j = i + 2;
    let mut depth = 1usize;
    let mut nested = false;
    while j < n && depth > 0 {
        if j + 1 < n && src[j] == b'/' && src[j + 1] == b'*' {
            depth += 1;
            nested = true;
            j += 2;
        } else if j + 1 < n && src[j] == b'*' && src[j + 1] == b'/' {
            depth -= 1;
            j += 2;
        } else {
            j += 1;
        }
    }
    (j, nested)
}

/// Try to scan a Rust char literal starting at `src[i] == b'\''`.
/// Returns `Some(end_idx)` for char literals (`'a'`, `'"'`, `'\''`, `'\n'`,
/// `'\x7f'`, `'\u{1F600}'`, `'🦀'`), and `None` for lifetimes (`'a`, `'static`).
#[inline]
fn try_scan_char_literal(src: &[u8], i: usize, n: usize) -> Option<usize> {
    if i + 1 >= n {
        return None;
    }
    let b1 = src[i + 1];
    if b1 == b'\\' {
        // Escaped char literal: skip `\` and the escaped byte, then search for closing `'`.
        let mut j = i + 2;
        if j >= n {
            return None;
        }
        j += 1;
        let limit = (i + 16).min(n);
        while j < limit {
            if src[j] == b'\'' {
                return Some(j + 1);
            }
            if src[j] == b'\n' || src[j] == b'\r' {
                return None;
            }
            j += 1;
        }
        None
    } else if b1 != b'\'' && b1 != b'\n' && b1 != b'\r' {
        let ch_len = utf8_char_len(b1);
        let end_ch = i + 1 + ch_len;
        if end_ch < n && src[end_ch] == b'\'' {
            Some(end_ch + 1)
        } else {
            None
        }
    } else {
        None
    }
}

#[inline]
fn match_two_char_op(b: u8, next_b: u8) -> Option<TokenKind> {
    match (b, next_b) {
        (b'-', b'>') => Some(TokenKind::Arrow),
        (b'=', b'=') => Some(TokenKind::EqEq),
        (b'!', b'=') => Some(TokenKind::Ne),
        (b'<', b'=') => Some(TokenKind::Le),
        (b'>', b'=') => Some(TokenKind::Ge),
        (b'<', b'<') => Some(TokenKind::Shl),
        (b'>', b'>') => Some(TokenKind::Shr),
        (b'+', b'=') => Some(TokenKind::PlusEq),
        (b'-', b'=') => Some(TokenKind::MinusEq),
        _ => None,
    }
}

#[inline]
fn match_one_char_tok(b: u8) -> TokenKind {
    match b {
        b'(' => TokenKind::LParen,
        b')' => TokenKind::RParen,
        b'{' => TokenKind::LBrace,
        b'}' => TokenKind::RBrace,
        b'[' => TokenKind::LBracket,
        b']' => TokenKind::RBracket,
        b',' => TokenKind::Comma,
        b':' => TokenKind::Colon,
        b';' => TokenKind::Semi,
        b'+' => TokenKind::Plus,
        b'-' => TokenKind::Minus,
        b'*' => TokenKind::Star,
        b'/' => TokenKind::Slash,
        b'%' => TokenKind::Percent,
        b'&' => TokenKind::Amp,
        b'|' => TokenKind::Pipe,
        b'^' => TokenKind::Caret,
        b'=' => TokenKind::Eq,
        b'<' => TokenKind::Lt,
        b'>' => TokenKind::Gt,
        b'!' => TokenKind::Bang,
        _ => TokenKind::Unknown,
    }
}

/// Extract flat `Token` stream from source bytes + precomputed DFA states
/// (states can come from either the CUDA GPU kernel or `dfa_monoid_scan_states`).
///
/// Hardened for real production Rust: safely handles char literals (`'"'`, `'\''`),
/// lifetimes (`'a`), raw strings (`r#"..."#`, `br#"..."#`), nested block comments
/// (`/* /* */ */`), UTF-8 bytes, CRLF, and unterminated literals without panicking
/// or hanging.
pub fn tokens_from_states(src: &[u8], states: &[u8]) -> Vec<Token> {
    let n = src.len().min(states.len());
    let mut out = Vec::with_capacity(n / 4 + 16);
    let mut i = 0usize;
    let mut dfa_desynced = false;

    while i < n {
        let b = src[i];

        if dfa_desynced {
            // Direct scan fallback after a construct (`'"'`, odd-quote raw string,
            // or nested block comment containing `"`) that desynchronized the
            // 9-state byte DFA.
            if b.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            if b == b'/' && i + 1 < n {
                if src[i + 1] == b'/' {
                    i += 2;
                    while i < n && src[i] != b'\n' {
                        i += 1;
                    }
                    continue;
                }
                if src[i + 1] == b'*' {
                    let (end, _) = scan_block_comment_end(src, i, n);
                    i = end;
                    continue;
                }
            }
            if (b == b'r' || b == b'b' || b == b'c')
                && raw_string_start(src, i, n).is_some()
            {
                let (content_start, hashes) = raw_string_start(src, i, n).unwrap();
                let end = scan_raw_string_end(src, content_start, hashes, n);
                out.push(Token {
                    kind: TokenKind::StrLit as u16,
                    flags: 0,
                    start: i as u32,
                    len: (end - i) as u32,
                });
                i = end;
                continue;
            }
            if b == b'"' {
                let start = i;
                i += 1;
                while i < n {
                    if src[i] == b'\\' {
                        i = (i + 2).min(n);
                    } else if src[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
                out.push(Token {
                    kind: TokenKind::StrLit as u16,
                    flags: 0,
                    start: start as u32,
                    len: (i - start) as u32,
                });
                continue;
            }
            if b == b'\'' {
                if let Some(end) = try_scan_char_literal(src, i, n) {
                    out.push(Token {
                        kind: TokenKind::Unknown as u16,
                        flags: 0,
                        start: i as u32,
                        len: (end - i) as u32,
                    });
                    i = end;
                    continue;
                }
            }
            if b.is_ascii_alphabetic() || b == b'_' {
                let start = i;
                i += 1;
                while i < n && (src[i].is_ascii_alphanumeric() || src[i] == b'_') {
                    i += 1;
                }
                let kind = classify_ident(&src[start..i]);
                out.push(Token {
                    kind: kind as u16,
                    flags: 0,
                    start: start as u32,
                    len: (i - start) as u32,
                });
                continue;
            }
            if b.is_ascii_digit() {
                let start = i;
                i += 1;
                while i < n && (src[i].is_ascii_alphanumeric() || src[i] == b'_') {
                    i += 1;
                }
                out.push(Token {
                    kind: TokenKind::IntLit as u16,
                    flags: 0,
                    start: start as u32,
                    len: (i - start) as u32,
                });
                continue;
            }
            let next_b = if i + 1 < n { src[i + 1] } else { 0 };
            if let Some(k) = match_two_char_op(b, next_b) {
                out.push(Token { kind: k as u16, flags: 0, start: i as u32, len: 2 });
                i += 2;
                continue;
            }
            let step = if b >= 0x80 { utf8_char_len(b).min(n - i) } else { 1 };
            out.push(Token {
                kind: match_one_char_tok(b) as u16,
                flags: 0,
                start: i as u32,
                len: step as u32,
            });
            i += step;
            continue;
        }

        let st = states[i];
        if st == ST_LINE_COMMENT || st == ST_BLOCK_COMMENT || st == ST_BLOCK_COMMENT_STAR {
            i += 1;
            continue;
        }
        // Check comment openers/closers
        if st == ST_SLASH && i + 1 < n {
            if src[i + 1] == b'/' {
                i += 2;
                continue;
            }
            if src[i + 1] == b'*' {
                let (end, nested) = scan_block_comment_end(src, i, n);
                i = end;
                if nested && i > 0 && states[i - 1] != ST_NORMAL {
                    dfa_desynced = true;
                }
                continue;
            }
        }
        if st == ST_NORMAL && b == b'/' && i > 0 && states[i - 1] == ST_BLOCK_COMMENT_STAR {
            i += 1;
            continue;
        }
        if st == ST_IDENT {
            if b == b'r' || b == b'b' || b == b'c' {
                if let Some((content_start, hashes)) = raw_string_start(src, i, n) {
                    let end = scan_raw_string_end(src, content_start, hashes, n);
                    out.push(Token {
                        kind: TokenKind::StrLit as u16,
                        flags: 0,
                        start: i as u32,
                        len: (end - i) as u32,
                    });
                    i = end;
                    if i > 0 && states[i - 1] != ST_NORMAL {
                        dfa_desynced = true;
                    }
                    continue;
                }
            }
            let start = i;
            while i < n && states[i] == ST_IDENT {
                i += 1;
            }
            let kind = classify_ident(&src[start..i]);
            out.push(Token { kind: kind as u16, flags: 0, start: start as u32, len: (i - start) as u32 });
            continue;
        }
        if st == ST_NUMBER {
            let start = i;
            while i < n && states[i] == ST_NUMBER {
                i += 1;
            }
            out.push(Token { kind: TokenKind::IntLit as u16, flags: 0, start: start as u32, len: (i - start) as u32 });
            continue;
        }
        if st == ST_STRING || st == ST_STRING_ESC {
            let start = i;
            i += 1;
            while i < n && (states[i] == ST_STRING || states[i] == ST_STRING_ESC) {
                i += 1;
            }
            if i < n && src[i] == b'"' {
                i += 1;
            }
            out.push(Token { kind: TokenKind::StrLit as u16, flags: 0, start: start as u32, len: (i - start) as u32 });
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'\'' {
            if let Some(end) = try_scan_char_literal(src, i, n) {
                out.push(Token {
                    kind: TokenKind::Unknown as u16,
                    flags: 0,
                    start: i as u32,
                    len: (end - i) as u32,
                });
                i = end;
                if i > 0 && states[i - 1] != ST_NORMAL {
                    dfa_desynced = true;
                }
                continue;
            }
        }
        // Two-char operators
        let next_b = if i + 1 < n { src[i + 1] } else { 0 };
        if let Some(k) = match_two_char_op(b, next_b) {
            out.push(Token { kind: k as u16, flags: 0, start: i as u32, len: 2 });
            i += 2;
            continue;
        }
        let step = if b >= 0x80 { utf8_char_len(b).min(n - i) } else { 1 };
        let one = match_one_char_tok(b);
        out.push(Token { kind: one as u16, flags: 0, start: i as u32, len: step as u32 });
        i += step;
    }
    out.push(Token { kind: TokenKind::Eof as u16, flags: 0, start: n as u32, len: 0 });
    out
}

/// Count `fn`, `struct`, and `impl` keywords in a token stream for real-corpus telemetry.
pub fn scan_fn_count_from_tokens(toks: &[Token]) -> (usize, usize, usize) {
    let mut fn_count = 0usize;
    let mut struct_count = 0usize;
    let mut impl_count = 0usize;
    for t in toks {
        match t.kind {
            k if k == TokenKind::KwFn as u16 => fn_count += 1,
            k if k == TokenKind::KwStruct as u16 => struct_count += 1,
            k if k == TokenKind::KwImpl as u16 => impl_count += 1,
            _ => {}
        }
    }
    (fn_count, struct_count, impl_count)
}

/// Full CPU lexing entry point (parallel monoid scan + token extraction).
pub fn lex_rust(src: &[u8]) -> (Vec<u8>, Vec<Token>) {
    let states = dfa_monoid_scan_states(src);
    let toks = tokens_from_states(src, &states);
    (states, toks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_monoid_matches_sequential_dfa_byte_for_byte() {
        let code = br#"
            // line comment with "fake string" and { }
            /* block comment * / still comment */
            pub fn add_mul(a: i64, b: i64) -> i64 {
                let s = "hello \"world\" // not comment";
                let mut x = a + b * 42;
                if x >= 10 { return x - 1; } else { return x << 1; }
            }
        "#;
        let par = dfa_monoid_scan_states(code);
        let mut seq = Vec::with_capacity(code.len());
        let mut st = ST_NORMAL;
        for &b in code {
            st = DfaTrans::for_byte(b).0[st as usize];
            seq.push(st);
        }
        assert_eq!(par, seq);

        let toks = tokens_from_states(code, &par);
        let kinds: Vec<u16> = toks.iter().map(|t| t.kind).collect();
        assert!(kinds.contains(&(TokenKind::KwFn as u16)));
        assert!(kinds.contains(&(TokenKind::Arrow as u16)));
        assert!(kinds.contains(&(TokenKind::StrLit as u16)));
        assert!(kinds.contains(&(TokenKind::Ge as u16)));
        assert!(kinds.contains(&(TokenKind::Shl as u16)));

        let depths = structural_brace_depths(code, &par);
        assert_eq!(*depths.last().unwrap(), 0);
    }

    #[test]
    fn handles_real_rust_constructs_without_panics() {
        let code = concat!(
            "#![allow(unused)]\r\n",
            "// UTF-8 comment: Привет мир 🦀 日本語\r\n",
            "/* outer /* nested \"quote\" */ still outer comment */\r\n",
            "#[derive(Debug, Clone)]\r\n",
            "pub struct Parser<'a, T: 'static> {\r\n",
            "    data: &'a [T],\r\n",
            "}\r\n",
            "impl<'a, T: 'static> Parser<'a, T> {\r\n",
            "    pub fn quote_and_raw(&'a self) -> &'static str {\r\n",
            "        let q = '\"';\r\n",
            "        let esc = '\\'';\r\n",
            "        let uni = '🦀';\r\n",
            "        let raw1 = r\"C:\\Users\\test\\\";\r\n",
            "        let raw2 = r##\"odd \" quote inside raw #\" string\"##;\r\n",
            "        let braw = br#\"byte raw \" string\"#;\r\n",
            "        let _ = (q, esc, uni, raw1, raw2, braw);\r\n",
            "        \"done\"\r\n",
            "    }\r\n",
            "    fn second_fn() {}\r\n",
            "}\r\n",
        )
        .as_bytes();

        let (states, toks) = lex_rust(code);
        assert_eq!(states.len(), code.len());
        assert_eq!(toks.last().unwrap().kind, TokenKind::Eof as u16);

        // Even after `'"'`, odd-quote raw strings, and nested block comments,
        // all 2 fns, 1 struct, and 1 impl must be accurately detected.
        let (fns, structs, impls) = scan_fn_count_from_tokens(&toks);
        assert_eq!((fns, structs, impls), (2, 1, 1));

        // Edge cases: empty, unterminated string/raw/comment, truncated states.
        for edge in [
            &b""[..],
            &b"\"unterminated"[..],
            &b"r##\"unterminated raw"[..],
            &b"/* unterminated /* nested"[..],
            &b"'a 'static '\\"[..],
            &[0xFF, 0xFE, b'f', b'n', b' ', b'x', b'(', b')', b'{', b'}'][..],
        ] {
            let (st, tk) = lex_rust(edge);
            assert_eq!(st.len(), edge.len());
            assert_eq!(tk.last().unwrap().kind, TokenKind::Eof as u16);
        }

        // Truncated states slice must never panic.
        let short = tokens_from_states(code, &states[..10]);
        assert_eq!(short.last().unwrap().kind, TokenKind::Eof as u16);
    }

    #[test]
    #[ignore]
    fn lex_real_corpus_zero_panics() {
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.is_dir() {
                        walk(&p, out);
                    } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
                        out.push(p);
                    }
                }
            }
        }
        let root = std::path::Path::new(r"G:\gpurustc-test-corpus");
        if !root.exists() {
            return;
        }
        let mut files = Vec::new();
        walk(root, &mut files);
        let t0 = std::time::Instant::now();
        let mut total_bytes = 0usize;
        let mut total_toks = 0usize;
        let mut total_fns = 0usize;
        let mut total_structs = 0usize;
        let mut total_impls = 0usize;
        for f in &files {
            let data = std::fs::read(f).expect("read failed");
            total_bytes += data.len();
            let (states, toks) = lex_rust(&data);
            assert_eq!(states.len(), data.len());
            assert_eq!(toks.last().unwrap().kind, TokenKind::Eof as u16);
            total_toks += toks.len();
            let (fc, sc, ic) = scan_fn_count_from_tokens(&toks);
            total_fns += fc;
            total_structs += sc;
            total_impls += ic;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "Real corpus: {} .rs files, {:.2} MB, {} tokens, fn={} struct={} impl={} in {:.2} ms",
            files.len(),
            total_bytes as f64 / (1024.0 * 1024.0),
            total_toks,
            total_fns,
            total_structs,
            total_impls,
            elapsed_ms
        );
    }
}
