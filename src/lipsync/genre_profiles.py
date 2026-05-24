"""
Genre motion profiles — defines how mouth, head, and body move for each
supported song type.  These drive the prompt engineering layer.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# --------------------------------------------------------------------------- #
# Type alias — every public surface uses this literal union
# --------------------------------------------------------------------------- #
SongType = Literal[
    "trap_rap",
    "boom_bap_rap",
    "uptempo_club_rap",
    "double_time_rap",
    "motivational_rap",
    "rage_rap",
    "rnb_male",
    "rnb_female",
    "blues_male",
    "blues_female",
]

SONG_TYPE_LABELS: dict[str, str] = {
    "trap_rap":           "Trap Rap",
    "boom_bap_rap":       "Boom Bap Rap",
    "uptempo_club_rap":   "Uptempo Club Rap",
    "double_time_rap":    "Double Time Rap",
    "motivational_rap":   "Motivational Rap",
    "rage_rap":           "Rage Rap",
    "rnb_male":           "R&B Singer (Male)",
    "rnb_female":         "R&B Singer (Female)",
    "blues_male":         "Blues Singer (Male)",
    "blues_female":       "Blues Singer (Female)",
}


@dataclass
class GenreProfile:
    """
    All parameters that describe how an artist moves for a given genre.

    Attributes
    ----------
    name              Human-readable label.
    bpm_typical       (min, max) typical BPM range for the genre.
    mouth_speed_mult  Mouth movement speed relative to BPM.
                      1.0 = one mouth-open per beat; 2.0 = double-time.
    mouth_openness    0.0 (barely parts) – 1.0 (wide open).
    motion_intensity  Overall body/head energy (0-1).
    head_motion       Verbal descriptor of head movement style.
    expression        Face expression descriptor.
    delivery_style    How the vocal delivery sounds / looks.
    peak_behavior     Extra mouth/body behavior on drops/peaks.
    base_prompt_words Core prompt keywords always included.
    peak_prompt_words Added when segment contains a dynamic peak.
    singer_not_rapper Whether the artist sings (sustained notes) vs raps.
    """

    name: str
    bpm_typical: tuple[int, int]
    mouth_speed_mult: float
    mouth_openness: float
    motion_intensity: float
    head_motion: str
    expression: str
    delivery_style: str
    peak_behavior: str
    base_prompt_words: list[str] = field(default_factory=list)
    peak_prompt_words: list[str] = field(default_factory=list)
    singer_not_rapper: bool = False

    # ---------- helpers ----------

    def mouth_beats_per_second(self, bpm: float) -> float:
        """Effective mouth-move events per second given actual BPM."""
        return (bpm / 60.0) * self.mouth_speed_mult

    def intensity_label(self) -> str:
        if self.motion_intensity >= 0.85:
            return "extreme"
        if self.motion_intensity >= 0.70:
            return "high"
        if self.motion_intensity >= 0.50:
            return "moderate"
        return "subtle"


# --------------------------------------------------------------------------- #
# Profile definitions
# --------------------------------------------------------------------------- #
GENRE_PROFILES: dict[str, GenreProfile] = {

    # ------------------------------------------------------------------ TRAP
    "trap_rap": GenreProfile(
        name="Trap Rap",
        bpm_typical=(70, 130),
        mouth_speed_mult=0.75,
        mouth_openness=0.45,
        motion_intensity=0.55,
        head_motion="slow lean-back, minimal nod, occasional tilt",
        expression="intense, unflinching, half-lidded eyes",
        delivery_style=(
            "slow deliberate trap delivery — mouth barely parts between syllables, "
            "lazy drawl on vowels, explosive wide-open mouth on key words"
        ),
        peak_behavior="mouth bursts fully open, head snaps forward on drops",
        base_prompt_words=[
            "trap rapper delivering slow deliberate lyrics",
            "mouth barely parting between syllables",
            "half-lidded intense eyes",
            "lean-back relaxed posture",
            "lazy drawl vocal style",
            "occasional head tilt",
        ],
        peak_prompt_words=[
            "mouth explosively open on bass drop",
            "head snaps forward with intensity",
            "sudden burst of energy",
        ],
    ),

    # ------------------------------------------------------------ BOOM BAP
    "boom_bap_rap": GenreProfile(
        name="Boom Bap Rap",
        bpm_typical=(85, 98),
        mouth_speed_mult=1.0,
        mouth_openness=0.70,
        motion_intensity=0.70,
        head_motion="steady rhythmic head nod on every beat",
        expression="confident, lyrical, focused",
        delivery_style=(
            "classic boom-bap hip-hop cadence — clear rhythmic syllable articulation, "
            "full mouth movement, confident enunciation on every beat"
        ),
        peak_behavior="mouth opens widest on punchline, emphatic head push forward",
        base_prompt_words=[
            "rapper delivering classic boom-bap hip-hop",
            "clear rhythmic mouth movements on every beat",
            "confident commanding expression",
            "steady head nod with the rhythm",
            "full syllable articulation",
            "lyrical focused delivery",
        ],
        peak_prompt_words=[
            "mouth wide open on punchline",
            "emphatic head push forward",
            "fist or hand gesture emphasis",
        ],
    ),

    # ------------------------------------------------------- UPTEMPO CLUB
    "uptempo_club_rap": GenreProfile(
        name="Uptempo Club Rap",
        bpm_typical=(120, 145),
        mouth_speed_mult=1.2,
        mouth_openness=0.80,
        motion_intensity=0.85,
        head_motion="active constant motion, side-to-side bounce",
        expression="hyped, energetic, crowd-engaging smile",
        delivery_style=(
            "fast uptempo club rap — rapid continuous mouth movements, "
            "high-energy expressive delivery, body moving to the beat"
        ),
        peak_behavior="full body hype, mouth wide, arms animated, peak energy",
        base_prompt_words=[
            "rapper delivering fast uptempo club rap",
            "rapid continuous mouth movements",
            "high-energy hyped expression",
            "body bouncing to the beat",
            "crowd-engaging animated delivery",
            "side-to-side head movement",
        ],
        peak_prompt_words=[
            "maximum hype energy",
            "arms raised or gestured outward",
            "mouth fully open wide",
            "full body reaction",
        ],
    ),

    # --------------------------------------------------------- DOUBLE TIME
    "double_time_rap": GenreProfile(
        name="Double Time Rap",
        bpm_typical=(80, 130),
        mouth_speed_mult=2.0,
        mouth_openness=0.60,
        motion_intensity=0.75,
        head_motion="minimal — artist focused on technical delivery",
        expression="intensely focused, technical, slight brow furrow",
        delivery_style=(
            "double-time rap — mouth moves at 2x speed relative to the beat, "
            "extremely rapid syllable articulation, technical precision delivery"
        ),
        peak_behavior="brief pause then explosive double-time burst resumes",
        base_prompt_words=[
            "rapper delivering double-time rap at twice the normal speed",
            "extremely rapid mouth movements",
            "continuous fast syllable articulation",
            "intensely focused technical expression",
            "minimal head movement to maintain precision",
            "brow slightly furrowed in concentration",
        ],
        peak_prompt_words=[
            "brief dramatic pause then eruption of rapid delivery",
            "eyes widen momentarily",
            "speed intensifies further",
        ],
    ),

    # ----------------------------------------------------- MOTIVATIONAL RAP
    "motivational_rap": GenreProfile(
        name="Motivational Rap",
        bpm_typical=(78, 105),
        mouth_speed_mult=0.9,
        mouth_openness=0.75,
        motion_intensity=0.65,
        head_motion="deliberate affirmative nods, forward lean",
        expression="powerful, uplifting, eyes wide and direct",
        delivery_style=(
            "motivational rap — clear deliberate enunciation, wide open mouth on "
            "emphatic words, building intensity, direct eye contact with camera"
        ),
        peak_behavior="leans into camera, mouth wide, arm or finger pointing outward",
        base_prompt_words=[
            "rapper delivering powerful motivational rap",
            "clear deliberate wide-open enunciation",
            "uplifting confident expression",
            "direct intense eye contact",
            "affirmative head nods",
            "forward lean into delivery",
        ],
        peak_prompt_words=[
            "leans dramatically toward camera",
            "pointing or gesturing outward at audience",
            "mouth fully open on empowering climax word",
            "raised fist or open hand",
        ],
    ),

    # -------------------------------------------------------------- RAGE RAP
    "rage_rap": GenreProfile(
        name="Rage Rap",
        bpm_typical=(140, 175),
        mouth_speed_mult=1.4,
        mouth_openness=0.95,
        motion_intensity=0.97,
        head_motion="aggressive forward push, violent head nods",
        expression="furious, raw, vein-popping intensity",
        delivery_style=(
            "rage rap — aggressive wide-open mouth, screaming intensity, "
            "neck veins visible, relentless fast-attack delivery"
        ),
        peak_behavior="full explosive scream-rap mode, neck forward, mouth at maximum",
        base_prompt_words=[
            "rapper delivering extreme rage rap",
            "aggressively wide-open mouth on every word",
            "furious intense expression",
            "neck and jaw muscles tense",
            "violent head nods forward",
            "relentless explosive delivery",
            "raw emotional aggression",
        ],
        peak_prompt_words=[
            "maximum rage scream delivery",
            "head lurches aggressively forward",
            "mouth at absolute maximum open",
            "body lurching with force",
        ],
    ),

    # -------------------------------------------------------------- R&B MALE
    "rnb_male": GenreProfile(
        name="R&B Singer (Male)",
        bpm_typical=(60, 100),
        mouth_speed_mult=0.6,
        mouth_openness=0.65,
        motion_intensity=0.50,
        head_motion="smooth side tilts, gentle sways with the melody",
        expression="soulful, romantic, emotionally open",
        delivery_style=(
            "male R&B singer — smooth melodic delivery, mouth holds open on sustained "
            "notes then closes smoothly, runs and melisma shown as rapid jaw flutters"
        ),
        peak_behavior="head tilts back, eyes close, mouth opens wide on high note",
        base_prompt_words=[
            "male R&B singer with smooth melodic delivery",
            "mouth holds open on sustained notes",
            "gentle head sway with the melody",
            "emotionally expressive soulful face",
            "smooth jaw movements on runs",
            "romantic soft expression",
        ],
        peak_prompt_words=[
            "head tilts back with passion",
            "eyes close during high sustained note",
            "mouth wide open holding long note",
            "visible emotion on face",
        ],
        singer_not_rapper=True,
    ),

    # ------------------------------------------------------------ R&B FEMALE
    "rnb_female": GenreProfile(
        name="R&B Singer (Female)",
        bpm_typical=(60, 100),
        mouth_speed_mult=0.6,
        mouth_openness=0.70,
        motion_intensity=0.55,
        head_motion="graceful head tilts and sways, hair movement",
        expression="deeply expressive, confident, emotionally rich",
        delivery_style=(
            "female R&B singer — rich melodic delivery, wide mouth on sustained notes, "
            "expressive jaw flutter on vocal runs, graceful physical presence"
        ),
        peak_behavior="eyes close, head sweeps back, mouth open on powerful held note",
        base_prompt_words=[
            "female R&B singer with rich melodic delivery",
            "mouth wide on sustained notes",
            "graceful head tilts and sways",
            "deeply expressive emotive face",
            "vocal runs shown as rapid mouth flutter",
            "soft to powerful dynamic delivery",
        ],
        peak_prompt_words=[
            "head sweeps back with power",
            "eyes closed feeling the high note",
            "mouth fully extended on sustained climax note",
            "visible goosebump moment",
        ],
        singer_not_rapper=True,
    ),

    # ------------------------------------------------------------ BLUES MALE
    "blues_male": GenreProfile(
        name="Blues Singer (Male)",
        bpm_typical=(50, 80),
        mouth_speed_mult=0.5,
        mouth_openness=0.80,
        motion_intensity=0.45,
        head_motion="slow deliberate tilts, deep forward leans, eyes sometimes closed",
        expression="deep pain, raw soul, weathered authenticity",
        delivery_style=(
            "male blues singer — slow deep soulful delivery, mouth opens wide and holds "
            "on every drawn-out note, gravelly raw vocal style visible in jaw tension"
        ),
        peak_behavior="head bows then raises with explosive release, deep guttural note",
        base_prompt_words=[
            "male blues singer with slow soulful delivery",
            "mouth wide open holding long drawn-out notes",
            "deep raw authentic expression of pain",
            "slow deliberate head movements",
            "eyes sometimes closed in emotion",
            "gravelly intense jaw tension",
        ],
        peak_prompt_words=[
            "head bows then raises dramatically",
            "explosive emotional release in the voice",
            "mouth at maximum for guttural climax note",
            "visible anguish and release",
        ],
        singer_not_rapper=True,
    ),

    # ---------------------------------------------------------- BLUES FEMALE
    "blues_female": GenreProfile(
        name="Blues Singer (Female)",
        bpm_typical=(50, 80),
        mouth_speed_mult=0.5,
        mouth_openness=0.85,
        motion_intensity=0.50,
        head_motion="slow sweeping head movements, occasional hands near face",
        expression="powerful vulnerability, raw emotion, commanding presence",
        delivery_style=(
            "female blues singer — powerful soulful delivery, wide sustained mouth shapes "
            "on held notes, deep emotional expression, commanding yet vulnerable presence"
        ),
        peak_behavior="throws head back, mouth fully open, one hand raised or over heart",
        base_prompt_words=[
            "female blues singer with powerful soulful delivery",
            "mouth wide open on long sustained notes",
            "deeply emotional raw expressive face",
            "slow sweeping head movements",
            "commanding yet vulnerable presence",
            "hand gestures adding to emotional storytelling",
        ],
        peak_prompt_words=[
            "head thrown back with release",
            "mouth at full open on powerful sustained climax note",
            "one hand raised or over heart",
            "visible tears or transcendent emotion",
        ],
        singer_not_rapper=True,
    ),
}
