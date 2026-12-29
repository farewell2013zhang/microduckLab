#!/usr/bin/env python3
"""Geometry with known answers, no renderer: python test_ego.py"""

import cv2
import numpy as np

from ego_motion import (
    EgoMotion,
    classify,
    epipolar_distance,
    floor_homography,
    floor_range,
    fundamental,
    triangulate_depth,
)
from gaze import GazeScheduler, Phase
from scene_belief import SceneBelief
from tracker import MotionTracker, combined, likeness, look_of

K = np.array([[533.0, 0, 320], [0, 533.0, 180], [0, 0, 1.0]])
R = cv2.Rodrigues(np.array([0.01, -0.03, 0.02]))[0]
t = np.array([0.02, 0.003, -0.01])


def project(X):
    p = (K @ X.T).T
    return p[:, :2] / p[:, 2:]


def test_static_points_stay_on_their_lines_at_any_depth():
    X = np.array([[-0.3, 0.1, 0.5], [0.2, -0.2, 1.5], [0.5, 0.3, 6.0]])
    error = epipolar_distance(fundamental(K, R, t), project(X), project((R @ X.T).T + t))
    assert error.max() < 1e-6, error


def test_triangulation_finds_the_depth():
    X = np.array([[-0.2, 0.1, 0.6], [0.1, -0.1, 1.2]])
    new = (R @ X.T).T + t
    assert np.allclose(triangulate_depth(K, R, t, project(X), project(new)), new[:, 2], atol=1e-6)


def test_a_point_off_its_line_is_moving_whatever_its_depth():
    X = np.array([[0.1, 0.05, 1.0]])
    new = (R @ X.T).T + t + np.array([0.0, 0.06, 0.0])
    off = epipolar_distance(fundamental(K, R, t), project(X), project(new))[0]
    assert off > 2
    assert classify(off, 1.0, np.linalg.norm(t)).reason == "left_epipolar_line"


def test_the_blind_spot_needs_a_range():
    """Same picture from two worlds: a near static ball and a far ball sliding along the line."""
    t_side = np.array([0.03, 0.0, 0.0])
    near = np.array([[0.05, 0.0, 0.6]])
    picture_old, picture_new = project(near), project(near + t_side)
    far = near * 2.0  # same pixel, twice as far, and it moves
    far_new = far + 2.0 * t_side
    assert np.allclose(project(far), picture_old)
    assert np.allclose(project(far_new), picture_new)
    F = fundamental(K, np.eye(3), t_side)
    off = epipolar_distance(F, picture_old, picture_new)[0]
    depth = triangulate_depth(K, np.eye(3), t_side, picture_old, picture_new)[0]
    assert off < 1e-6
    assert classify(off, depth, 0.03).moving is None
    assert classify(off, depth, 0.03, measured_depth=1.2).reason == "depth_disagrees"
    assert classify(off, depth, 0.03, measured_depth=0.6).moving is False


def test_no_baseline_says_nothing():
    assert classify(50.0, 1.0, 0.0).moving is None


def test_floor_points_follow_the_floor_homography():
    normal = np.array([0.0, 1.0, 0.0])
    height = 0.25
    X = np.array([[0.2, height, 1.0], [-0.3, height, 2.0]])
    H = floor_homography(K, R, t, normal, height)
    old = project(X)
    mapped = (H @ np.c_[old, np.ones(2)].T).T
    assert np.allclose(mapped[:, :2] / mapped[:, 2:], project((R @ X.T).T + t), atol=1e-6)
    u, v = old[1]
    assert abs(floor_range(K, u, v, normal, height) - 2.0) < 1e-6
    assert floor_range(K, 320, 100, normal, height) is None


def test_ego_motion_sees_a_moving_patch_and_passes_the_rest():
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur((rng.random((360, 640)) * 255).astype(np.uint8), (0, 0), 2)
    ego = EgoMotion(K, baseline_frames=4)
    no_turn, step = np.eye(3), np.array([0.008, 0.0, 0.0])  # everything at 1 m: 4.3 px per frame
    shift = 533 * 0.008 / 1.0
    patch = base[150:190, 300:340].copy()
    for frame in range(4):
        moved = cv2.warpAffine(base, np.float32([[1, 0, shift * frame], [0, 1, 0]]), (640, 360), borderMode=cv2.BORDER_REFLECT)
        x = 300 + round(shift * frame)
        moved[150 + 8 * frame : 190 + 8 * frame, x : x + 40] = patch  # slides down, across the line
        ego.update(moved, no_turn, step if frame else np.zeros(3))
    x = 320 + round(shift * 3)
    assert ego.verdict_at(x, 194, 22, None).moving is True, ego.verdict_at(x, 194, 22, None)
    assert ego.verdict_at(100, 300, 40, 1.0).moving is False, ego.verdict_at(100, 300, 40, 1.0)


def test_gaze_searches_in_fixations_and_verifies_a_track():
    gaze = GazeScheduler(fps=15)
    seen, offsets = [], set()
    for _ in range(40):
        seen.append(gaze.step(False, True))
        offsets.add(tuple(gaze.offset))
    assert {Phase.MOVE, Phase.SETTLE, Phase.OBSERVE} <= set(seen)
    assert len(offsets) > 1
    assert not GazeScheduler(fps=15).detect
    tracking = [gaze.step(True, True) for _ in range(40)]
    assert Phase.TRACK in tracking and Phase.VERIFY in tracking


def test_the_object_is_kept_out_of_the_camera_estimate():
    rng = np.random.default_rng(2)
    base = cv2.GaussianBlur((rng.random((360, 640)) * 255).astype(np.uint8), (0, 0), 2)
    ego = EgoMotion(K)
    ego.update(base, np.eye(3), np.zeros(3))
    moved = base.copy()
    moved[60:300, 120:520] = np.roll(base, 12, axis=1)[60:300, 120:520]  # a huge moving object
    ego.update(moved, np.eye(3), np.zeros(3), exclude=(320, 180, 215))
    assert abs(ego.H_step[0, 2]) < 2, ego.H_step


def test_what_merely_touches_the_object_is_cut_off():
    mask = np.zeros((120, 200), np.uint8)
    cv2.circle(mask, (120, 60), 30, 1, -1)
    mask[50:66, 20:100] = 1  # a floor tile, thinner than the ball, against its side
    body = MotionTracker._main_body(mask)
    assert body[60, 120] and not body[58, 40]
    stick = np.zeros((120, 200), np.uint8)
    stick[50:70, 20:180] = 1
    assert MotionTracker._main_body(stick)[60, 25]  # a long thing is all body


def disc_picture(colour, background=(40, 60, 90), size=40, rectangle=None):
    picture = np.full((80, 80, 3), background, np.uint8)
    mask = np.zeros((80, 80), np.uint8)
    if rectangle:
        cv2.rectangle(mask, (10, 30), (10 + rectangle[0], 30 + rectangle[1]), 1, -1)
    else:
        cv2.circle(mask, (40, 40), size // 2, 1, -1)
    picture[mask > 0] = colour
    return look_of(picture, mask)


def clue_total(seen, known):
    return combined(*likeness(seen, known), 1.0)  # right where it was expected


def test_a_floor_tile_is_unlike_a_ball_even_when_it_is_in_the_right_place():
    ball = disc_picture((200, 40, 30))
    tile = disc_picture((40, 60, 90), background=(200, 200, 200), rectangle=(40, 40))
    assert clue_total(tile, ball) < 0.55


def test_a_square_and_a_disc_of_one_colour_differ_in_shape():
    disc = disc_picture((200, 40, 30))
    square = disc_picture((200, 40, 30), rectangle=(36, 36))
    assert likeness(square, disc)[1] < likeness(disc, disc)[1] - 0.15


def test_the_same_ball_in_shade_is_still_the_ball():
    ball = disc_picture((200, 40, 30))
    shaded = disc_picture((120, 24, 18))
    assert clue_total(shaded, ball) > 0.55


def test_a_changing_outline_alone_loses_no_target():
    person = disc_picture((200, 40, 30), rectangle=(20, 44))
    arms_out = disc_picture((200, 40, 30), rectangle=(34, 40))
    assert clue_total(arms_out, person) > 0.55


def test_a_lost_object_is_found_again_by_its_looks():
    frame = np.full((360, 640, 3), (40, 60, 90), np.uint8)
    cv2.circle(frame, (200, 150), 20, (200, 40, 30), -1)
    tracker = MotionTracker(K)
    tracker.update(frame, np.eye(3))
    assert tracker._start(frame, 200, 150, np.zeros(2)).state == "track" or tracker.motion_marks is None
    tracker.template = None
    tracker._remember()
    moved = np.full((360, 640, 3), (40, 60, 90), np.uint8)
    cv2.circle(moved, (480, 240), 20, (200, 40, 30), -1)
    found = tracker._find_lost(moved)
    assert found.state == "track" and abs(found.u - 480) < 3, found


def seen(frames, *clues):
    belief = SceneBelief()
    for _ in range(frames):
        belief.step()
        for name, value in clues:
            belief.observe(name, value, 0.5)
    return belief


def test_a_ball_rolling_on_the_floor_stays_an_object():
    belief = seen(20, ("reading_on_floor", True), ("lines_run_through", False), ("darker_copy_of_surroundings", False))
    assert belief.likeliest == "object", belief.odds


def test_a_reflection_is_explained_away():
    belief = seen(20, ("reading_on_floor", True), ("lines_run_through", True), ("something_above_moves_with_it", True))
    assert belief.likeliest == "reflection" and belief.object_probability < 0.15, belief.odds


def test_a_shadow_is_explained_away():
    belief = seen(20, ("reading_on_floor", True), ("darker_copy_of_surroundings", True), ("something_above_moves_with_it", True))
    assert belief.likeliest == "shadow" and belief.object_probability < 0.15, belief.odds


def test_one_bad_frame_decides_nothing():
    belief = SceneBelief()
    belief.step()
    for name in ("reading_on_floor", "lines_run_through"):
        belief.observe(name, True, 0.5)  # the strength these clues are used at
    assert belief.object_probability > 0.15, belief.odds


def test_a_restart_forgets_the_old_points():
    rng = np.random.default_rng(3)
    base = cv2.GaussianBlur((rng.random((360, 640)) * 255).astype(np.uint8), (0, 0), 2)
    ego = EgoMotion(K)
    ego.update(base, np.eye(3), np.zeros(3))
    ego.update(base, np.eye(3), np.array([0.01, 0, 0]))
    ego.now = ego.now[:4]  # too few left, as when the picture has gone blank
    ego.start = ego.start[:4]
    ego.update(base, np.eye(3), np.zeros(3))
    assert ego.verdict_at(320, 180, 300, None).moving is None


def test_a_lost_target_is_looked_for_where_it_went():
    gaze = GazeScheduler(fps=15)
    gaze.lost(np.array([0.1, 0.8]))
    assert gaze.detect and np.allclose(gaze.offset, [0.1, 0.8])
    for _ in range(15):
        gaze.step(False, True)
    assert gaze.anchor is None and gaze.phase is Phase.MOVE
    assert gaze.view[gaze.index] == (0.0, 0.9)


def test_a_turn_the_gyro_missed_is_corrected_from_the_background():
    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur((rng.random((360, 640)) * 255).astype(np.uint8), (0, 0), 2)
    ego = EgoMotion(K)
    ego.update(base, np.eye(3), np.zeros(3))
    shifted = cv2.warpAffine(base, np.float32([[1, 0, 5], [0, 1, 0]]), (640, 360), borderMode=cv2.BORDER_REFLECT)
    ego.update(shifted, np.eye(3), np.zeros(3))
    assert abs(ego.H_step[0, 2] / ego.H_step[2, 2] - 5) < 0.5, ego.H_step


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for test in tests:
        try:
            test()
            print("ok  ", test.__name__)
        except AssertionError as e:
            failed += 1
            print("FAIL", test.__name__, str(e)[:160])
    raise SystemExit(failed)
