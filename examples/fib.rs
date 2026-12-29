// Example Rust program compiled directly by gpurustc to native x86-64 machine code!

pub fn fib(n: i64) -> i64 {
    let mut a = 0;
    let mut b = 1;
    let mut i = 0;
    while i < n {
        let t = a + b;
        a = b;
        b = t;
        i += 1;
    }
    return a;
}

pub fn sum_squares(n: i64) -> i64 {
    let mut acc = 0;
    let mut i = 1;
    while i <= n {
        acc += i * i;
        i += 1;
    }
    return acc;
}
