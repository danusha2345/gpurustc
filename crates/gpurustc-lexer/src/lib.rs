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

/// Resolve the exact DFA state after every byte using an inclusive Hillis-Steele
/// parallel-style prefix scan over `DfaTrans` (CPU reference matching GPU kernel).
pub fn dfa_monoid_scan_states(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    if n == 0 {
        return Vec::new();
    }
    let mut cur: Vec<DfaTrans> = src.iter().map(|&b| DfaTrans::for_byte(b)).collect();
    let mut next = cur.clone();
    let mut step = 1usize;
    while step < n {
        for i in 0..n {
            next[i] = if i >= step {
                cur[i - step].compose(cur[i])
            } else {
                cur[i]
            };
        }
        core::mem::swap(&mut cur, &mut next);
        step <<= 1;
    }
    cur.into_iter().map(|t| t.0[ST_NORMAL as usize]).collect()
}

/// Compute brace nesting depth (`{` = +1, `}` = -1) on active code bytes.
pub fn structural_brace_depths(src: &[u8], states: &[u8]) -> Vec<i32> {
    let mut depths = Vec::with_capacity(src.len());
    let mut d = 0i32;
    for (i, &b) in src.iter().enumerate() {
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

/// Extract flat `Token` stream from source bytes + precomputed DFA states
/// (states can come from either the CUDA GPU kernel or `dfa_monoid_scan_states`).
pub fn tokens_from_states(src: &[u8], states: &[u8]) -> Vec<Token> {
    let n = src.len();
    let mut out = Vec::with_capacity(n / 4 + 16);
    let mut i = 0usize;
    while i < n {
        let st = states[i];
        let b = src[i];
        if st == ST_LINE_COMMENT || st == ST_BLOCK_COMMENT || st == ST_BLOCK_COMMENT_STAR {
            i += 1;
            continue;
        }
        // Check comment openers/closers
        if st == ST_SLASH && i + 1 < n && (src[i + 1] == b'/' || src[i + 1] == b'*') {
            i += 2;
            continue;
        }
        if st == ST_NORMAL && b == b'/' && i > 0 && states[i - 1] == ST_BLOCK_COMMENT_STAR {
            i += 1;
            continue;
        }
        if st == ST_IDENT {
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
        // Two-char operators
        let next_b = if i + 1 < n { src[i + 1] } else { 0 };
        let two = match (b, next_b) {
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
        };
        if let Some(k) = two {
            out.push(Token { kind: k as u16, flags: 0, start: i as u32, len: 2 });
            i += 2;
            continue;
        }
        let one = match b {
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
        };
        out.push(Token { kind: one as u16, flags: 0, start: i as u32, len: 1 });
        i += 1;
    }
    out.push(Token { kind: TokenKind::Eof as u16, flags: 0, start: n as u32, len: 0 });
    out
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
}
