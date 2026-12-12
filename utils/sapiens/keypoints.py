"""Sapiens Goliath keypoints: the 308 names, the body keypoints and skeleton this project uses, and left-right
mirroring of pose sequences."""
import numpy as np

# Goliath keypoint names, in model output order (from facebookresearch/sapiens lite/demo/classes_and_palettes.py)
GOLIATH_KEYPOINTS = ['nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear', 'left_shoulder', 'right_shoulder',
 'left_elbow', 'right_elbow', 'left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_ankle',
 'right_ankle', 'left_big_toe', 'left_small_toe', 'left_heel', 'right_big_toe', 'right_small_toe',
 'right_heel', 'right_thumb4', 'right_thumb3', 'right_thumb2', 'right_thumb_third_joint',
 'right_forefinger4', 'right_forefinger3', 'right_forefinger2', 'right_forefinger_third_joint',
 'right_middle_finger4', 'right_middle_finger3', 'right_middle_finger2',
 'right_middle_finger_third_joint', 'right_ring_finger4', 'right_ring_finger3',
 'right_ring_finger2', 'right_ring_finger_third_joint', 'right_pinky_finger4',
 'right_pinky_finger3', 'right_pinky_finger2', 'right_pinky_finger_third_joint', 'right_wrist',
 'left_thumb4', 'left_thumb3', 'left_thumb2', 'left_thumb_third_joint', 'left_forefinger4',
 'left_forefinger3', 'left_forefinger2', 'left_forefinger_third_joint', 'left_middle_finger4',
 'left_middle_finger3', 'left_middle_finger2', 'left_middle_finger_third_joint',
 'left_ring_finger4', 'left_ring_finger3', 'left_ring_finger2', 'left_ring_finger_third_joint',
 'left_pinky_finger4', 'left_pinky_finger3', 'left_pinky_finger2', 'left_pinky_finger_third_joint',
 'left_wrist', 'left_olecranon', 'right_olecranon', 'left_cubital_fossa', 'right_cubital_fossa',
 'left_acromion', 'right_acromion', 'neck', 'center_of_glabella', 'center_of_nose_root',
 'tip_of_nose_bridge', 'midpoint_1_of_nose_bridge', 'midpoint_2_of_nose_bridge',
 'midpoint_3_of_nose_bridge', 'center_of_labiomental_groove', 'tip_of_chin',
 'upper_startpoint_of_r_eyebrow', 'lower_startpoint_of_r_eyebrow', 'end_of_r_eyebrow',
 'upper_midpoint_1_of_r_eyebrow', 'lower_midpoint_1_of_r_eyebrow', 'upper_midpoint_2_of_r_eyebrow',
 'upper_midpoint_3_of_r_eyebrow', 'lower_midpoint_2_of_r_eyebrow', 'lower_midpoint_3_of_r_eyebrow',
 'upper_startpoint_of_l_eyebrow', 'lower_startpoint_of_l_eyebrow', 'end_of_l_eyebrow',
 'upper_midpoint_1_of_l_eyebrow', 'lower_midpoint_1_of_l_eyebrow', 'upper_midpoint_2_of_l_eyebrow',
 'upper_midpoint_3_of_l_eyebrow', 'lower_midpoint_2_of_l_eyebrow', 'lower_midpoint_3_of_l_eyebrow',
 'l_inner_end_of_upper_lash_line', 'l_outer_end_of_upper_lash_line',
 'l_centerpoint_of_upper_lash_line', 'l_midpoint_2_of_upper_lash_line',
 'l_midpoint_1_of_upper_lash_line', 'l_midpoint_6_of_upper_lash_line',
 'l_midpoint_5_of_upper_lash_line', 'l_midpoint_4_of_upper_lash_line',
 'l_midpoint_3_of_upper_lash_line', 'l_outer_end_of_upper_eyelid_line',
 'l_midpoint_6_of_upper_eyelid_line', 'l_midpoint_2_of_upper_eyelid_line',
 'l_midpoint_5_of_upper_eyelid_line', 'l_centerpoint_of_upper_eyelid_line',
 'l_midpoint_4_of_upper_eyelid_line', 'l_midpoint_1_of_upper_eyelid_line',
 'l_midpoint_3_of_upper_eyelid_line', 'l_midpoint_6_of_upper_crease_line',
 'l_midpoint_2_of_upper_crease_line', 'l_midpoint_5_of_upper_crease_line',
 'l_centerpoint_of_upper_crease_line', 'l_midpoint_4_of_upper_crease_line',
 'l_midpoint_1_of_upper_crease_line', 'l_midpoint_3_of_upper_crease_line',
 'r_inner_end_of_upper_lash_line', 'r_outer_end_of_upper_lash_line',
 'r_centerpoint_of_upper_lash_line', 'r_midpoint_1_of_upper_lash_line',
 'r_midpoint_2_of_upper_lash_line', 'r_midpoint_3_of_upper_lash_line',
 'r_midpoint_4_of_upper_lash_line', 'r_midpoint_5_of_upper_lash_line',
 'r_midpoint_6_of_upper_lash_line', 'r_outer_end_of_upper_eyelid_line',
 'r_midpoint_3_of_upper_eyelid_line', 'r_midpoint_1_of_upper_eyelid_line',
 'r_midpoint_4_of_upper_eyelid_line', 'r_centerpoint_of_upper_eyelid_line',
 'r_midpoint_5_of_upper_eyelid_line', 'r_midpoint_2_of_upper_eyelid_line',
 'r_midpoint_6_of_upper_eyelid_line', 'r_midpoint_3_of_upper_crease_line',
 'r_midpoint_1_of_upper_crease_line', 'r_midpoint_4_of_upper_crease_line',
 'r_centerpoint_of_upper_crease_line', 'r_midpoint_5_of_upper_crease_line',
 'r_midpoint_2_of_upper_crease_line', 'r_midpoint_6_of_upper_crease_line',
 'l_inner_end_of_lower_lash_line', 'l_outer_end_of_lower_lash_line',
 'l_centerpoint_of_lower_lash_line', 'l_midpoint_2_of_lower_lash_line',
 'l_midpoint_1_of_lower_lash_line', 'l_midpoint_6_of_lower_lash_line',
 'l_midpoint_5_of_lower_lash_line', 'l_midpoint_4_of_lower_lash_line',
 'l_midpoint_3_of_lower_lash_line', 'l_outer_end_of_lower_eyelid_line',
 'l_midpoint_6_of_lower_eyelid_line', 'l_midpoint_2_of_lower_eyelid_line',
 'l_midpoint_5_of_lower_eyelid_line', 'l_centerpoint_of_lower_eyelid_line',
 'l_midpoint_4_of_lower_eyelid_line', 'l_midpoint_1_of_lower_eyelid_line',
 'l_midpoint_3_of_lower_eyelid_line', 'r_inner_end_of_lower_lash_line',
 'r_outer_end_of_lower_lash_line', 'r_centerpoint_of_lower_lash_line',
 'r_midpoint_1_of_lower_lash_line', 'r_midpoint_2_of_lower_lash_line',
 'r_midpoint_3_of_lower_lash_line', 'r_midpoint_4_of_lower_lash_line',
 'r_midpoint_5_of_lower_lash_line', 'r_midpoint_6_of_lower_lash_line',
 'r_outer_end_of_lower_eyelid_line', 'r_midpoint_3_of_lower_eyelid_line',
 'r_midpoint_1_of_lower_eyelid_line', 'r_midpoint_4_of_lower_eyelid_line',
 'r_centerpoint_of_lower_eyelid_line', 'r_midpoint_5_of_lower_eyelid_line',
 'r_midpoint_2_of_lower_eyelid_line', 'r_midpoint_6_of_lower_eyelid_line', 'tip_of_nose',
 'bottom_center_of_nose', 'r_outer_corner_of_nose', 'l_outer_corner_of_nose',
 'inner_corner_of_r_nostril', 'outer_corner_of_r_nostril', 'upper_corner_of_r_nostril',
 'inner_corner_of_l_nostril', 'outer_corner_of_l_nostril', 'upper_corner_of_l_nostril',
 'r_outer_corner_of_mouth', 'l_outer_corner_of_mouth', 'center_of_cupid_bow',
 'center_of_lower_outer_lip', 'midpoint_1_of_upper_outer_lip', 'midpoint_2_of_upper_outer_lip',
 'midpoint_1_of_lower_outer_lip', 'midpoint_2_of_lower_outer_lip', 'midpoint_3_of_upper_outer_lip',
 'midpoint_4_of_upper_outer_lip', 'midpoint_5_of_upper_outer_lip', 'midpoint_6_of_upper_outer_lip',
 'midpoint_3_of_lower_outer_lip', 'midpoint_4_of_lower_outer_lip', 'midpoint_5_of_lower_outer_lip',
 'midpoint_6_of_lower_outer_lip', 'r_inner_corner_of_mouth', 'l_inner_corner_of_mouth',
 'center_of_upper_inner_lip', 'center_of_lower_inner_lip', 'midpoint_1_of_upper_inner_lip',
 'midpoint_2_of_upper_inner_lip', 'midpoint_1_of_lower_inner_lip', 'midpoint_2_of_lower_inner_lip',
 'midpoint_3_of_upper_inner_lip', 'midpoint_4_of_upper_inner_lip', 'midpoint_5_of_upper_inner_lip',
 'midpoint_6_of_upper_inner_lip', 'midpoint_3_of_lower_inner_lip', 'midpoint_4_of_lower_inner_lip',
 'midpoint_5_of_lower_inner_lip', 'midpoint_6_of_lower_inner_lip', 'l_top_end_of_inferior_crus',
 'l_top_end_of_superior_crus', 'l_start_of_antihelix', 'l_end_of_antihelix',
 'l_midpoint_1_of_antihelix', 'l_midpoint_1_of_inferior_crus', 'l_midpoint_2_of_antihelix',
 'l_midpoint_3_of_antihelix', 'l_point_1_of_inner_helix', 'l_point_2_of_inner_helix',
 'l_point_3_of_inner_helix', 'l_point_4_of_inner_helix', 'l_point_5_of_inner_helix',
 'l_point_6_of_inner_helix', 'l_point_7_of_inner_helix', 'l_highest_point_of_antitragus',
 'l_bottom_point_of_tragus', 'l_protruding_point_of_tragus', 'l_top_point_of_tragus',
 'l_start_point_of_crus_of_helix', 'l_deepest_point_of_concha', 'l_tip_of_ear_lobe',
 'l_midpoint_between_22_15', 'l_bottom_connecting_point_of_ear_lobe',
 'l_top_connecting_point_of_helix', 'l_point_8_of_inner_helix', 'r_top_end_of_inferior_crus',
 'r_top_end_of_superior_crus', 'r_start_of_antihelix', 'r_end_of_antihelix',
 'r_midpoint_1_of_antihelix', 'r_midpoint_1_of_inferior_crus', 'r_midpoint_2_of_antihelix',
 'r_midpoint_3_of_antihelix', 'r_point_1_of_inner_helix', 'r_point_8_of_inner_helix',
 'r_point_3_of_inner_helix', 'r_point_4_of_inner_helix', 'r_point_5_of_inner_helix',
 'r_point_6_of_inner_helix', 'r_point_7_of_inner_helix', 'r_highest_point_of_antitragus',
 'r_bottom_point_of_tragus', 'r_protruding_point_of_tragus', 'r_top_point_of_tragus',
 'r_start_point_of_crus_of_helix', 'r_deepest_point_of_concha', 'r_tip_of_ear_lobe',
 'r_midpoint_between_22_15', 'r_bottom_connecting_point_of_ear_lobe',
 'r_top_connecting_point_of_helix', 'r_point_2_of_inner_helix', 'l_center_of_iris',
 'l_border_of_iris_3', 'l_border_of_iris_midpoint_1', 'l_border_of_iris_12',
 'l_border_of_iris_midpoint_4', 'l_border_of_iris_9', 'l_border_of_iris_midpoint_3',
 'l_border_of_iris_6', 'l_border_of_iris_midpoint_2', 'r_center_of_iris', 'r_border_of_iris_3',
 'r_border_of_iris_midpoint_1', 'r_border_of_iris_12', 'r_border_of_iris_midpoint_4',
 'r_border_of_iris_9', 'r_border_of_iris_midpoint_3', 'r_border_of_iris_6',
 'r_border_of_iris_midpoint_2', 'l_center_of_pupil', 'l_border_of_pupil_3',
 'l_border_of_pupil_midpoint_1', 'l_border_of_pupil_12', 'l_border_of_pupil_midpoint_4',
 'l_border_of_pupil_9', 'l_border_of_pupil_midpoint_3', 'l_border_of_pupil_6',
 'l_border_of_pupil_midpoint_2', 'r_center_of_pupil', 'r_border_of_pupil_3',
 'r_border_of_pupil_midpoint_1', 'r_border_of_pupil_12', 'r_border_of_pupil_midpoint_4',
 'r_border_of_pupil_9', 'r_border_of_pupil_midpoint_3', 'r_border_of_pupil_6',
 'r_border_of_pupil_midpoint_2']

# ---- Goliath keypoint indices used by this project ----
GOLIATH_BODY = {
    "nose": 0, "left_eye": 1, "right_eye": 2, "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6, "left_elbow": 7, "right_elbow": 8,
    "left_hip": 9, "right_hip": 10, "left_knee": 11, "right_knee": 12,
    "left_ankle": 13, "right_ankle": 14,
    "left_big_toe": 15, "left_small_toe": 16, "left_heel": 17,
    "right_big_toe": 18, "right_small_toe": 19, "right_heel": 20,
    "right_wrist": 41, "left_wrist": 62,
    "left_olecranon": 63, "right_olecranon": 64,
    "left_cubital_fossa": 65, "right_cubital_fossa": 66,
    "left_acromion": 67, "right_acromion": 68, "neck": 69,
}
MATCH_IDS = np.array(sorted(GOLIATH_BODY.values()))  # keypoints used for matching and segmentation coverage
SKELETON_NAMES = [
    ("left_eye", "nose"), ("right_eye", "nose"), ("left_ear", "left_eye"), ("right_ear", "right_eye"),
    ("nose", "neck"), ("neck", "left_acromion"), ("neck", "right_acromion"),
    ("left_acromion", "left_shoulder"), ("right_acromion", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"), ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_ankle", "left_heel"), ("left_ankle", "left_big_toe"), ("left_big_toe", "left_small_toe"),
    ("right_ankle", "right_heel"), ("right_ankle", "right_big_toe"), ("right_big_toe", "right_small_toe"),
]
SKELETON_IDX = [(GOLIATH_BODY[a], GOLIATH_BODY[b]) for a, b in SKELETON_NAMES]


def _mirror_permutation():
    """Index of each Goliath keypoint's left/right counterpart (itself for centre points): body and hands are
    named left_* / right_*, face points l_* / r_* or *_of_l_* / *_of_r_*."""
    swap = {"left": "right", "right": "left", "l": "r", "r": "l"}
    index = {n: i for i, n in enumerate(GOLIATH_KEYPOINTS)}
    return np.array([index["_".join(swap.get(t, t) for t in n.split("_"))] for n in GOLIATH_KEYPOINTS])


GOLIATH_MIRROR = _mirror_permutation()


def mirror_pose(pose, width):
    """The pose sequence of the horizontally flipped video: x -> width - 1 - x, left and right swapped."""
    kps = pose["keypoints"][:, GOLIATH_MIRROR].copy()
    kps[..., 0] = (width - 1) - kps[..., 0]
    return dict(pose, keypoints=kps, scores=pose["scores"][:, GOLIATH_MIRROR])


def swap_arms(pose):
    """The pose sequence with the left and right arms (shoulders to fingertips) exchanged, for morphing a raised left
    arm into a raised right one. utils.mls.handles.segment_frames exchanges the arm labels of such a pose as well."""
    other = {"eye", "ear", "hip", "knee", "ankle", "toe", "heel"}
    perm = np.arange(len(GOLIATH_KEYPOINTS))
    for i, n in enumerate(GOLIATH_KEYPOINTS):
        t = n.split("_")
        if t[0] in ("left", "right") and not other & set(t):
            perm[i] = GOLIATH_MIRROR[i]
    return dict(pose, keypoints=pose["keypoints"][:, perm], scores=pose["scores"][:, perm],
                arms_swapped=not pose.get("arms_swapped", False))
