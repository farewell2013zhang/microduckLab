# lk_bench (design 042 speed)

Pyramidal Lucas-Kanade in plain Rust (no dependencies), as OpenCV's `calcOpticalFlowPyrLK` (15x15, 2 levels, Scharr,
30 iterations / 0.01 px, min eigenvalue 1e-4), each frame's pyramid built once. Two versions: f32 (`main.rs`) and
16-bit fixed point as OpenCV (`fixed.rs`).

    python export_frames.py ../../data/netBb4b_real/room_wood_ball_s310.npz OUTDIR 60   # frames, points, OpenCV results
    cargo run --release -- OUTDIR 3                                                    # agreement + time (both versions)
    python time_opencv.py OUTDIR 1                                                     # OpenCV, one thread
    taskpolicy -c background ...                                                       # on the M1's efficiency cores

Robot build (static aarch64 Linux binary, tuned for Cortex-A55; `.cargo/config.toml`):

    rustup target add aarch64-unknown-linux-musl
    cargo build --release --target aarch64-unknown-linux-musl
    # -> target/aarch64-unknown-linux-musl/release/lk_bench ; copy with OUTDIR to the robot, run: ./lk_bench OUTDIR 3
