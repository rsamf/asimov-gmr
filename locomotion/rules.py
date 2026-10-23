"""Name-based locomotion taxonomy for AMASS clips.

A clip's class and tags are derived from its TITLE alone (the part of
``<DATASET>__<subject>__<clip>`` after the second ``__``), so the same rules
run over the retargeted corpus and over a raw AMASS tree. Nothing here reads
motion data — the root trajectory is used only as a QA cross-check in
``classify_locomotion.py --qa``.

Classes (one per clip, see ``CLASSES``): walk_fwd, walk_back, strafe, turn
(in place), walk_turn (walking turns / circles), idle, run, other, unknown.

Tags (zero or more) explain why a locomotion-class clip is NOT selectable:
props, perturbations, uneven terrain, stylized gaits, airborne moves,
combat footwork, crouching, dance, carrying, gestures, and ``in_place``
for collections captured stepping on the spot. A clip with any tag is never
selected, whatever its class.

Datasets whose titles are subject/trial codes (CMU, BMLmovi, ...) classify
as ``unknown`` without consulting the rules; a descriptive title that matches
no locomotion rule is ``other``.

Bump ``RULES_VERSION`` whenever the tables below change — it is written into
every output so a frozen subset records which rules produced it.
"""
import re

RULES_VERSION = "2026-10-22.2"

CLASSES = ("walk_fwd", "walk_back", "strafe", "turn", "walk_turn", "idle",
           "run", "other", "unknown")
SELECTABLE = frozenset({"walk_fwd", "walk_back", "strafe", "turn", "walk_turn", "idle"})

# When a title hits several classes (Transitions_mocap "walksideways_walkbackwards",
# ACCAD "walk backwards turn forwards"), the rarest gait wins so the subset's
# distribution counts it where it helps most.
PRIORITY = ("strafe", "walk_back", "turn", "walk_turn", "walk_fwd", "idle")

# Titles in these collections are codes, not descriptions; their clips are
# classified kinematically instead (classify_locomotion.py reads the root
# trajectory from clip_pose.json). EKUT and HUMAN4D were listed here until
# 2026-10-22: EKUT titles are trial codes with a readable prefix and HUMAN4D
# titles are plain action names, so both go through the rules now.
NONDESCRIPTIVE_DATASETS = frozenset({"CMU", "BMLmovi", "MPI_HDM05"})

# ---- tag rules (any match blocks selection) --------------------------------
# Order does not matter; every matching tag is recorded.
TAG_RULES = [
    ("run", r"\brun|running|jog|trot|sprint|nordic"),
    ("prop", r"\bbox\b|\bbag|baggage|backpack|handbag|table|support|handrail|"
             r"\bcane\b|\bpull\b|cup\b|bowl|dog\b|stool|chair"),
    ("perturb", r"push|recovery|displace|recoverystepping|perturb"),
    ("uneven", r"gap\b|stones|slope|beam|stair|seesaw|ramp|obstacle|bench|"
               r"\bstep over|parkour|vault"),
    ("stylized", r"moonwalk|catwalk|drank|drunk|one ?leg|sneak|shuffle|tiptoe|"
                 r"exhausted|tired|listless|egyptian|zombee|zombie|funny|limp|"
                 r"damage|injur|accident|spasm|dizzy"),
    ("airborne", r"\bhop|leap|jump|skip|bounce|bouncen|matrix"),
    ("combat", r"kick|punch|jab|hook|cross\b|uppercut|backfist|block|dodge|duck|"
               r"cresent|crescent|roundhouse|spin|"
               r"ready|stance|taunt|advance|retreat|karate|boxing|kendo|wushu|"
               r"capoera|fight|sword|throw|toss|catch|handball|tennis|soccer|golf"),
    ("crouch", r"crouch|kneel|squat|crawl|lie\b|lying|laying|sitting|\bsit\b|bending"),
    ("dance", r"dance|waltz|chacha|devish|twistdance|xinjiang"),
    ("carry", r"carry|with box|lift|pick ?up|put down|pizzadelivery|castbox"),
    ("gesture", r"wave|wipe|wash|shower|dry|stir|pour|mix|drink|guitar|violin|"
                r"drum|point|highfive|conversation|salut|bow\b|greeting|gesture|"
                r"pose\b|pray|swing|sway|look for|lookfor|thinking|"
                # Eyes_Japan "turn-01-call", "walk-29-look down", "audience-02-
                # standing set": phone to the ear, head turned, arms waving —
                # seen on render 2026-10-22 (they also trip the pose gates)
                r"look (at|around|up|down)|audience|\bcall\b|talking|whisper"),
]

# BioMotionLab_NTroje captured its walks stepping IN PLACE: measured from the
# AMASS source (2026-09-10, 495 *walk* clips) the root's max excursion from
# its start is 0.05 m (median) over 0.43 m of path in 3.1 s. The exception
# is its "circle_walk" clips, which really travel (2.7 m excursion, 17 m of
# path). Tagged `in_place` at dataset level, circle walks exempted.
# (Transitions_mocap was suspected too — tiny net displacement — but its
# walks loop 1.3-1.9 m out and back, so they are genuine locomotion.)
# TCD_handMocap's two Walking02 clips step in place as well: 0.02 / 0.05 m net
# displacement with 85-94 % of the travel lateral sway (trajectory QA,
# 2026-10-22).
IN_PLACE_DATASETS = frozenset({"BioMotionLab_NTroje", "TCD_handMocap"})

# ---- class rules ------------------------------------------------------------
# Each entry: (class, regex). A title can hit several; PRIORITY resolves.
# Guards below the table remove false positives before matching.
CLASS_RULES = [
    ("walk_back", r"backward|walk ?back\b|walkback|walkingstraightbackwards|"
                  r"straight ?backwards"),
    ("strafe", r"side ?step|sidestep|sideways|strafe|walkside"),
    # a turn with no walking word = turning in place (KIT turn_left, LeftTurn,
    # ACCAD "Turn around left", Transitions turntwist, KIT "drehung" = turn)
    ("turn", r"\bturn|turntwist|leftturn|rightturn|drehung"),
    ("walk_turn", r"circle|walk.*turn|turn.*walk|change direction|dreischritte"),
    ("walk_fwd", r"walk|walking|dreischritte|\bgait\b|stroll|march"),
    ("idle", r"\bstand\b|\bstatic\b|standing"),
]

# Datasets whose titles are two actions joined by "_" (Transitions_mocap):
# both halves must be locomotion or standing, else the clip is a transition
# into something else and is `other`.
TRANSITIONS_LOCO = frozenset({"walk", "walkbackwards", "walksideways", "turntwist", "stand"})


def normalize_title(title):
    t = title.lower().replace("_", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _dataset_guards(dataset, title):
    """Per-dataset corrections applied BEFORE the generic rules.

    Returns (title_for_rules, forced_class or None, extra_tags).
    """
    t = title
    tags = []
    if dataset == "BMLhandball":
        # "Trial_upper_left_005": left/right are throw directions
        return "", "other", ["combat"]
    if dataset == "ACCAD":
        # C-series titles are the running set even when the title says
        # "side step"; "Run C24 - ..." is the same series re-exported
        if re.match(r"^(run )?c\d+\b", t):
            tags.append("run")
        # E-series martial-arts footwork: side steps and turns in fighting
        # stance are fine locomotion; strikes/blocks are caught by TAG_RULES
    if dataset == "Transitions_mocap":
        halves = [h for h in re.split(r"[_ ]", title.lower()) if h]
        halves = [re.sub(r"\d+$", "", h) for h in halves]
        if not all(h in TRANSITIONS_LOCO for h in halves):
            return t, "other", tags
    if dataset == "KIT":
        # "wash_back", "bend_left", "push_recovery_back", "dry_back": the word
        # is a body part / direction, not a gait
        if re.search(r"wash|dry|wipe|bend|shower|push", t):
            tags.append("gesture" if not re.search(r"push", t) else "perturb")
            return "", "other", tags
        # "walking_run" is the running variant of the walking series
        if "walking run" in t:
            tags.append("run")
        # KIT "turn_left/right" and "LeftTurn/RightTurn" are WALKING turns,
        # not turns in place — measured on v8 (2026-09-10): turn_* walks ~1 m
        # out, U-turns and walks back (path 2.0 m, net yaw 180 deg, net
        # displacement 0.2 m); *Turn walks a 90 deg corner (1.8 m path,
        # 1.5 m displacement). Rename for the rules so they land in walk_turn.
        if re.match(r"^(turn (left|right)|(left|right)turn)", t):
            t = "walk " + t
    if dataset == "EKUT":
        # Trial codes with a readable prefix (349 clips): WSTR = walking
        # straight (verified on render 2026-10-22); Push* = push-recovery
        # perturbation trials — they look like walking on render, which is
        # exactly why the name must decide; WSU*/WSD* (stairs up/down),
        # SLP* (slope), BEAM, SS*D* are the terrain series. MTR is unknown.
        if re.match(r"^wstr", t):
            return "walk straight", None, tags
        if re.match(r"^push", t):
            tags.append("perturb")
            return "", "other", tags
        if re.match(r"^(ws[ud]|slp|beam|ss\d)", t):
            tags.append("uneven")
        return "", "other", tags
    if dataset == "Eyes_Japan_Dataset":
        # "walk-05-backward-aita": strip the leading category and trailing
        # subject so the rules see "backward"; the category itself still
        # matters (turn-XX-look at = turning in place, jump-XX-rope backward)
        m = re.match(r"^(\w+?)[- ]\d+[- ](.*?)(?:[- ]\w+)?$", t)
        if m:
            cat, rest = m.group(1), m.group(2)
            if cat == "turn" and not re.search(r"cartwheel|dodge", rest):
                return "turn " + rest, None, tags
            if cat == "walk":
                return "walk " + rest, None, tags
            if cat == "jump":
                tags.append("airborne")
            return rest, None, tags
    return t, None, tags


def classify_title(dataset, title):
    """(class, [tags]) for one clip. Pure; no I/O."""
    if dataset in NONDESCRIPTIVE_DATASETS:
        return "unknown", []
    t = normalize_title(title)
    t, forced, tags = _dataset_guards(dataset, t)
    tags = set(tags)
    if dataset in IN_PLACE_DATASETS and "circle" not in t:
        tags.add("in_place")
    for tag, pat in TAG_RULES:
        if re.search(pat, t):
            tags.add(tag)
    if forced is not None:
        return forced, sorted(tags)
    hits = {cls for cls, pat in CLASS_RULES if re.search(pat, t)}
    # a walking turn is walk + turn; turn-in-place is turn without walk
    if "turn" in hits and ("walk_fwd" in hits or "walk_turn" in hits):
        hits.discard("turn")
        hits.add("walk_turn")
    if "walk_turn" in hits and "walk_back" not in hits and "strafe" not in hits:
        hits.discard("walk_fwd")
    if "idle" in hits and len(hits) > 1:
        hits.discard("idle")
    if "run" in tags:
        return "run", sorted(tags)
    for cls in PRIORITY:
        if cls in hits:
            return cls, sorted(tags)
    return "other", sorted(tags)


def split_clip_name(clip_name):
    """'KIT__3__walking_slow01' -> ('KIT', 'walking_slow01')."""
    parts = clip_name.split("__", 2)
    if len(parts) != 3:
        raise ValueError(f"expected '<dataset>__<subject>__<clip>', got {clip_name!r}")
    return parts[0], parts[2]


def classify_clip_name(clip_name):
    ds, title = split_clip_name(clip_name)
    return classify_title(ds, title)
