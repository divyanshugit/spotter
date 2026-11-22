"""Defaults (SPEC → Config defaults).
"""



LENGTH = 60.0


FORMAT = "vertical"


FPS = 30


SCENE_THRESHOLD = 27.0          # PySceneDetect ContentDetector: hard cuts inside a source video
SAMPLE_FPS = 10


ANALYSIS_WIDTH = 640


MIN_VISIBILITY = 0.6


MIN_SHARPNESS_PCT = 30          # auto threshold: 30th percentile per video


SLOWMO_COUNT = 2


SAME_SOURCE_GAP_S = 10.0


# Emotion first (Murch): effort outranks raw movement; framing catches tiny / edge-cropped subjects.
WEIGHTS = dict(effort=0.25, activity=0.15, rep_clarity=0.10, visibility=0.10, framing=0.20,
               sharpness=0.12, stability=0.08)


MIN_SUBJECT_H = 0.30            # effective (after rescue zoom) person height below this scores 0 framing


RESCUE_ZOOM = 1.6               # max auto punch-in to rescue wide shots (1080p source stays sharp enough)


RESCUE_TARGET_H = 0.42          # rescue zoom aims for the person at ~42% of frame height


MIN_RAW_H = 0.22                # raw person height below this is unrecoverable


SIZE_BANDS = (0.45, 0.75)       # person height share: < wide < medium < close


EDGE_S = 3.0                    # ignore first/last 3 s of each file


CAND_HALF_S = 1.5               # candidate scoring window = rep peak ± this


SET_SWITCH = 1.5               # cost of changing name between windows (in units of a class limit)
REST_JOINT_DEG = 20.0          # no joint travels more than this in a 4 s window → rest
RECOGNIZE_LIMIT = 0.6          # nearest labelled example further than this → "unknown" (calibrated on labels)


TOP_CANDIDATES = 60


MAX_CLUSTERS = 6


MIN_CLIPS, MAX_CLIPS = 20, 30


INTRO_S = 8.0


PEAK_BEATS = 16


STABILIZE_BELOW = 0.5           # stability score below this → vidstab


DIM_LUMA = 70                   # mean luma below this → hqdn3d


# Softer contrast/saturation than before protects skin; calm_background desaturates greens/cyans/blues.
GRADE = dict(contrast=1.06, saturation=1.08, calm_background=True, background_desat=0.35, lut=None, look="film")


PUNCH_IN = 1.3                  # zoom used to fake a tighter shot when neighbours share an angle


SKIP_BACK = True                # never use sets where the athlete faces away from the camera


CUT_OFFSET = 0                  # frames; try -1 / -2 for cuts that feel tighter


SIZES = dict(vertical=(1080, 1920), horizontal=(1920, 1080))


PREVIEW_ENC = ["-c:v", "h264_videotoolbox", "-b:v", "8M", "-pix_fmt", "yuv420p"]


FINAL_ENC = ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p"]


CACHE = ".cache"


INPUT = "input"


OUTPUT = "output"


POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_full/float16/latest/pose_landmarker_full.task")


# Hero / final shots should be big compound lifts, not isolation work (a curl never closes a film)
COMPOUND = ("deadlift", "squat", "bench", "clean", "snatch", "jerk", "press", "row", "thruster", "carry")


ISOLATION = ("curl", "raise", "extension", "fly", "kickback", "shrug")
