"""Platform-agnostic core models and normalization helpers."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_NON_ALNUM_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_JP_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_PAREN_NOISE_RE = re.compile(
    r"\s*[\(\[\{（【](?:official\s*(?:music\s*)?(?:video|audio|lyric\s*video|visualizer)|"
    r"hd|hq|4k|lyrics?|audio|mv|music\s*video|remaster(?:ed)?(?:\s*\d{4})?)[\)\]\}）】]",
    re.IGNORECASE,
)
_FURIGANA_PAREN_RE = re.compile(r"[\(（][\u3040-\u30ffー・\s]{1,20}[\)）]")
_JP_ROMANIZED_SUBTITLE_RE = re.compile(r"\s*[-–—/|]\s*[A-Za-z0-9'\"!?.,&\s]{2,}$")

# Canonical JP <-> EN artist alias table to prevent bilingual duplicate/known-history leaks
_ARTIST_ALIAS_MAP: dict[str, str] = {
    "サザンオールスターズ": "southern all stars",
    "southern all stars": "southern all stars",
    "桑田佳祐": "keisuke kuwata",
    "桑田 佳祐": "keisuke kuwata",
    "keisuke kuwata": "keisuke kuwata",
    "山下達郎": "tatsuro yamashita",
    "山下 達郎": "tatsuro yamashita",
    "tatsuro yamashita": "tatsuro yamashita",
    "藤井風": "fujii kaze",
    "藤井 風": "fujii kaze",
    "fujii kaze": "fujii kaze",
    "星野源": "hoshino gen",
    "星野 源": "hoshino gen",
    "hoshino gen": "hoshino gen",
    "gen hoshino": "hoshino gen",
    "宇多田ヒカル": "hikaru utada",
    "宇多田 ヒカル": "hikaru utada",
    "hikaru utada": "hikaru utada",
    "utada hikaru": "hikaru utada",
    "米津玄師": "kenshi yonezu",
    "米津 玄師": "kenshi yonezu",
    "kenshi yonezu": "kenshi yonezu",
    "official髭男dism": "official higedandism",
    "official higedandism": "official higedandism",
    "椎名林檎": "sheena ringo",
    "sheena ringo": "sheena ringo",
    "竹内まりや": "mariya takeuchi",
    "mariya takeuchi": "mariya takeuchi",
    "松任谷由実": "yumi matsutoya",
    "yumi matsutoya": "yumi matsutoya",
    "松原みき": "miki matsubara",
    "miki matsubara": "miki matsubara",
    "角松敏生": "toshiki kadomatsu",
    "toshiki kadomatsu": "toshiki kadomatsu",
    "サカナクション": "sakanaction",
    "sakanaction": "sakanaction",
    "ちゃんみな": "chanmina",
    "chanmina": "chanmina",
    "千葉雄喜": "kohh",
    "yuki chiba": "kohh",
    "kohh": "kohh",
}

# Known Japanese artists using Romanized/English stage names (for western_only hard gate)
_JAPANESE_ENGLISH_ARTISTS: frozenset[str] = frozenset(
    {
        "southern all stars",
        "keisuke kuwata",
        "tatsuro yamashita",
        "fujii kaze",
        "imase",
        "vaundy",
        "suchmos",
        "king gnu",
        "hoshino gen",
        "gen hoshino",
        "hikaru utada",
        "utada hikaru",
        "bad hop",
        "yzerr",
        "t pablow",
        "zorn",
        "awich",
        "creepy nuts",
        "official higedandism",
        "kenshi yonezu",
        "yoasobi",
        "ado",
        "mrs green apple",
        "back number",
        "radwimps",
        "bump of chicken",
        "spitz",
        "mr children",
        "perfume",
        "sakanaction",
        "sheena ringo",
        "tokyo incidents",
        "yumi matsutoya",
        "mariya takeuchi",
        "miki matsubara",
        "toshiki kadomatsu",
        "anri",
        "taeko onuki",
        "meiko nakahara",
        "junko ohashi",
        "takako mamiya",
        "casiopea",
        "omega tribe",
        "kroi",
        "nulbarich",
        "sirup",
        "lucky kilimanjaro",
        "stuts",
        "punpee",
        "kid fresino",
        "jjj",
        "keiju",
        "kandytown",
        "yellow bucks",
        "chanmina",
        "lex",
        "tohji",
        "jp the wavy",
        "kohh",
        "yuki chiba",
        "aimyon",
        "yuuri",
        "natori",
        "tani yuuki",
        "one ok rock",
        "asian kung fu generation",
        "rip slyme",
        "m flo",
        "teriyaki boyz",
        "daoko",
        "iri",
        "atarashii gakko",
        "ak 69",
        "anarchy",
        "norikiyo",
        "salu",
        "5lack",
        "bim",
        "kzm",
        "ralph",
        "watson",
        "ozworld",
        "jin dogg",
        "guca owl",
        "eyden",
        "bonbero",
        "kohjiya",
        "chotokkyu",
        "bullet train",
        "more star",
    }
)

_JA_CHAR_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")


def has_japanese_metadata(
    *,
    title: str | None = None,
    artist: str | None = None,
    channel: str | None = None,
    channel_title: str | None = None,
    raw_title: str | None = None,
    description: str | None = None,
    album: str | None = None,
    extra_texts: list[str] | None = None,
) -> bool:
    """Return True if any metadata field contains Japanese script (Hiragana, Katakana, or Kanji)."""
    fields = [
        title,
        artist,
        channel,
        channel_title,
        raw_title,
        description,
        album,
        *(extra_texts or []),
    ]
    return any(bool(val and _JA_CHAR_RE.search(str(val))) for val in fields)


def normalize_text(value: str) -> str:
    """Normalize text for platform-agnostic deduplication."""
    cleaned = _PAREN_NOISE_RE.sub("", value or "")
    cleaned = cleaned.lower().strip()
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_artist(artist: str) -> str:
    """Normalize artist name with JP/EN canonical alias folding."""
    base = normalize_text(artist)
    if not base:
        return ""
    if base in _ARTIST_ALIAS_MAP:
        return _ARTIST_ALIAS_MAP[base]
    compact = base.replace(" ", "")
    if compact in _ARTIST_ALIAS_MAP:
        return _ARTIST_ALIAS_MAP[compact]
    return base


def normalize_title_for_key(title: str) -> str:
    """Normalize track title removing furigana parentheticals and romanized English subtitles on JP titles."""
    text = str(title or "").strip()
    if not text:
        return ""
    text = _PAREN_NOISE_RE.sub("", text)
    text = _FURIGANA_PAREN_RE.sub("", text)
    if _JP_SCRIPT_RE.search(text):
        stripped = _JP_ROMANIZED_SUBTITLE_RE.sub("", text).strip()
        if stripped and _JP_SCRIPT_RE.search(stripped):
            text = stripped
    return normalize_text(text)


def normalize_track_key(artist: str, title: str) -> str:
    """Create canonical platform-agnostic key from normalized (artist, title)."""
    return f"{normalize_artist(artist)}::{normalize_title_for_key(title)}"


_ARTIST_CREDIT_SPLIT_RE = re.compile(
    r"\s*(?:\b(?:feat|ft|vs)\.?(?=\s|$)|\b(?:featuring|with)\b|&|,|\+|/|\s+x\s+|×)\s*",
    re.IGNORECASE,
)


def split_artist_credits(artist: str) -> list[str]:
    """Split combined artist credits (e.g. 'Chrystal & NOTION', 'A feat. B', 'A x B') into normalized tokens."""
    raw = str(artist or "").strip()
    if not raw:
        return []
    tokens: list[str] = []
    seen: set[str] = set()
    for part in _ARTIST_CREDIT_SPLIT_RE.split(raw):
        cleaned = part.strip(" ()[]")
        norm = normalize_artist(cleaned)
        if norm and norm not in seen:
            seen.add(norm)
            tokens.append(norm)
    if not tokens:
        fallback = normalize_artist(raw)
        if fallback:
            tokens.append(fallback)
    return tokens


def is_japanese_music_entity(artist: str, title: str = "") -> bool:
    """Return True if artist or title is Japanese (Japanese script or known Romanized JP artist)."""
    if _JP_SCRIPT_RE.search(artist or "") or _JP_SCRIPT_RE.search(title or ""):
        return True
    a_norm = normalize_artist(artist)
    if not a_norm:
        return False
    if a_norm in _JAPANESE_ENGLISH_ARTISTS:
        return True
    # Also check individual tokens in collab strings (e.g. "imase & Punpee")
    for p_norm in split_artist_credits(artist):
        if p_norm in _JAPANESE_ENGLISH_ARTISTS:
            return True
    return False


# Real-device BAD noise categories: fitness/personal-lyric/gaming/nightcore/breakcore,
# vocaloid/vtuber/idol-game, and out-of-target idol/K-POP groups.
_HARD_NOISE_META_RE = re.compile(
    r"(?:\b(?:cardio|fitness|dance\s+workout|workout\s+mix|amazing\s+gaming\s+music|"
    r"gaming\s+music|nightcore|breakcore|"
    r"vocaloid|gumi|hatsune\s+miku|vtuber|v-?tuber|himehina|hatsuboshi\s+gakuen|"
    r"hololive|nijisanji|"
    r"illit|boynextdoor|sixtones|chotokkyu|more\s+star)\b|"
    r"(?:歌詞付き|歌詞付|初星学園|にじさんじ|ホロライブ|ボカロ|超特急))",
    re.IGNORECASE,
)


def is_blocked_noise_metadata(
    *,
    title: str = "",
    raw_title: str = "",
    artist: str = "",
    channel: str = "",
    channel_title: str = "",
    description: str = "",
    album: str = "",
    extra_texts: list[str] | None = None,
) -> bool:
    """Return True if any metadata field matches real-device BAD hard-excluded noise categories."""
    fields = [
        title,
        raw_title,
        artist,
        channel,
        channel_title,
        description,
        album,
        *(extra_texts or []),
    ]
    for raw in fields:
        if not raw:
            continue
        norm = unicodedata.normalize("NFKC", str(raw))
        if _HARD_NOISE_META_RE.search(norm):
            return True
    return False


def _normalize_mc_text(raw: str) -> str:
    """Normalize NFKC and curly apostrophes to ASCII apostrophe for modern-country matching."""
    norm = unicodedata.normalize("NFKC", str(raw or ""))
    return norm.replace("\u2019", "'").replace("\u2018", "'").replace("\u02bc", "'").replace("`", "'")


_MODERN_COUNTRY_NATIVE_ARTISTS_RE = re.compile(
    r"\b(?:shaboozey|blanco\s+brown|morgan\s+wallen|kane\s+brown|dasha|breland|"
    r"florida\s+georgia\s+line|walker\s+hayes|sam\s+hunt|bailey\s+zimmerman|"
    r"luke\s+combs|luke\s+bryan|thomas\s+rhett|jordan\s+davis|koe\s+wetzel|"
    r"mitchell\s+tenpenny|dustin\s+lynch|jelly\s+roll|billy\s+ray\s+cyrus|"
    r"zach\s+bryan|lainey\s+wilson|dan\s*(?:\+|&|and)\s*shay|old\s+dominion|"
    r"russell\s+dickerson|thomas\s+wesley|"
    r"kelsea\s+ballerini|megan\s+moroney|nate\s+smith|jason\s+aldean|"
    r"keith\s+urban|chris\s+stapleton|upchurch|yelawolf|bigxthaplug)\b",
    re.IGNORECASE,
)
_MODERN_COUNTRY_EXACT_CREDIT_ARTISTS: frozenset[str] = frozenset({"hardy", "ernest"})
_MIDLAND_COUNTRY_TITLE_RE = re.compile(
    r"\b(?:drinkin'?\s+problem|burn\s+out|mr\.?\s+lonely|cheatin'?\s+songs|"
    r"fourteen\s+gears|adios\s+cowboy|make\s+a\s+little|longneck\s+way\s+to\s+go)\b",
    re.IGNORECASE,
)
_TITLE_FEAT_STRICT_RE = re.compile(
    r"\b(?:feat\.?|ft\.?|featuring)\s+([^\)\]\|\-–—]+)|[\(\[]\s*with\s+([^\)\]]+)",
    re.IGNORECASE,
)
_TITLE_WITH_RE = re.compile(r"\bwith\s+([^\)\]\|\-–—]+)", re.IGNORECASE)
_MODERN_COUNTRY_ARTIST_TITLE_PAIRS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    # Core 6 priority tracks (artist + title strictly required)
    (re.compile(r"\b(?:pitbull|kesha|ke\$ha)\b", re.IGNORECASE), re.compile(r"\btimber\b", re.IGNORECASE)),
    (re.compile(r"\bavicii\b", re.IGNORECASE), re.compile(r"\b(?:wake\s+me\s+up|hey\s+brother)\b", re.IGNORECASE)),
    (re.compile(r"\b(?:lil\s+nas\s+x|billy\s+ray\s+cyrus)\b", re.IGNORECASE), re.compile(r"\bold\s+town\s+road\b", re.IGNORECASE)),
    (re.compile(r"\bvigiland\b", re.IGNORECASE), re.compile(r"\bfriday\s+night\b", re.IGNORECASE)),
    (re.compile(r"\bblanco\s+brown\b", re.IGNORECASE), re.compile(r"\bthe\s+git\s+up\b", re.IGNORECASE)),
    # Explicit crossover collaborations / country albums only
    (
        re.compile(r"\bpost\s+malone\b", re.IGNORECASE),
        re.compile(
            r"\b(?:i\s+had\s+some\s+help|pour\s+me\s+a\s+drink|guy\s+for\s+that|"
            r"f-?1\s+trillion|wrong\s+ones|finer\s+things|what\s+don'?t\s+belong\s+to\s+me|"
            r"goes\s+without\s+saying|losers|california\s+sober|nosedive|hide\s+my\s+gun|"
            r"right\s+about\s+you|m-?e-?x-?i-?c-?o|yours|have\s+the\s+heart|"
            r"never\s+love\s+you\s+again|missin'?\s+you\s+like\s+this)\b",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(r"\bdiplo\b", re.IGNORECASE),
        re.compile(
            r"\b(?:heartless|lonely|dance\s+with\s+me|thomas\s+wesley|so\s+long|"
            r"do\s+si\s+do|on\s+mine|hometown|wasted|use\s+me|sad\s+in\s+the\s+summer|without\s+you)\b",
            re.IGNORECASE,
        ),
    ),
    (
        re.compile(r"\bmarshmello\b", re.IGNORECASE),
        re.compile(r"\b(?:miles\s+on\s+it|one\s+thing\s+right)\b", re.IGNORECASE),
    ),
)
_MODERN_COUNTRY_ANCHOR_KW_RE = re.compile(
    r"\b(?:nashville|banjo|"
    r"modern\s+country|contemporary\s+country|new\s+country|outlaw\s+country|"
    r"country\s*edm|country\s*trap|country\s*rap|country\s*pop|country\s*rock|"
    r"country\s*crossover|country\s*fusion|country\s*remix|country\s*dance|"
    r"bro-?\s*country|hick-?\s*hop|trailer\s*trap|thomas\s+wesley|f-?1\s+trillion)\b",
    re.IGNORECASE,
)
_MODERN_COUNTRY_TAG_KW_RE = re.compile(r"\bcountry\b", re.IGNORECASE)
_PURE_EDM_DRIFT_ARTISTS_RE = re.compile(
    r"\b(?:martin\s+garrix|alan\s+walker|calvin\s+harris|david\s+guetta|tiesto|tiësto|"
    r"hardwell|armin\s+van\s+buuren|kygo|zedd|skrillex|steve\s+aoki|r3hab|alok|"
    r"swedish\s+house\s+mafia|alesso|afrojack|nicky\s+romero|don\s+diablo|oliver\s+heldens|"
    r"galantis|dimitri\s+vegas|like\s+mike|kshmr|timmy\s+trumpet|robin\s+schulz|"
    r"lost\s+frequencies|jonas\s+blue|sigala|clean\s+bandit|jax\s+jones|fisher|"
    r"chris\s+lake|dom\s+dolla|john\s+summit|meduza|illenium|chainsmokers|"
    r"avicii|pitbull|vigiland|marshmello|diplo|major\s+lazer|dj\s+snake|flo\s+rida|lmfao)\b",
    re.IGNORECASE,
)
_PURE_EDM_DRIFT_GENRE_RE = re.compile(
    r"\b(?:big\s+room|future\s+house|deep\s+house|slap\s+house|dubstep|hardstyle|"
    r"trance|techno|electro\s+house|club\s+mix|festival\s+edm|progressive\s+house|"
    r"tech\s+house|bass\s+house|melodic\s+techno|riddim|psytrance|eurodance|"
    r"club\s+edit|festival\s+mix)\b",
    re.IGNORECASE,
)


def has_modern_country_anchor(
    *,
    title: str = "",
    artist: str = "",
    channel: str = "",
    tags: list[str] | tuple[str, ...] | None = None,
    extra_texts: list[str] | tuple[str, ...] | None = None,
) -> bool:
    """Return True strictly if track metadata carries verified modern-country fusion evidence."""
    norm_title = _normalize_mc_text(title)
    norm_artist = _normalize_mc_text(artist)
    norm_channel = _normalize_mc_text(channel)
    if _MODERN_COUNTRY_NATIVE_ARTISTS_RE.search(norm_artist) or _MODERN_COUNTRY_NATIVE_ARTISTS_RE.search(norm_channel):
        return True
    artist_credits = set(split_artist_credits(norm_artist))
    if artist_credits & _MODERN_COUNTRY_EXACT_CREDIT_ARTISTS:
        return True
    if "midland" in artist_credits and norm_title and _MIDLAND_COUNTRY_TITLE_RE.search(norm_title):
        return True
    if norm_title:
        for match in _TITLE_FEAT_STRICT_RE.finditer(norm_title):
            seg = (match.group(1) or match.group(2) or "").strip()
            if not seg:
                continue
            if _MODERN_COUNTRY_NATIVE_ARTISTS_RE.search(seg):
                return True
            seg_credits = set(split_artist_credits(seg))
            if seg_credits & _MODERN_COUNTRY_EXACT_CREDIT_ARTISTS:
                return True
        for match in _TITLE_WITH_RE.finditer(norm_title):
            seg = (match.group(1) or "").strip()
            if seg and _MODERN_COUNTRY_NATIVE_ARTISTS_RE.search(seg):
                return True
    artist_channel = f"{norm_artist} {norm_channel}".strip()
    if artist_channel and norm_title:
        for art_re, title_re in _MODERN_COUNTRY_ARTIST_TITLE_PAIRS:
            if art_re.search(artist_channel) and title_re.search(norm_title):
                return True
    for raw_tag in tags or ():
        if not raw_tag:
            continue
        norm_tag = _normalize_mc_text(str(raw_tag)).strip()
        if _MODERN_COUNTRY_TAG_KW_RE.search(norm_tag) or _MODERN_COUNTRY_ANCHOR_KW_RE.search(norm_tag):
            return True
    for raw in [norm_title, norm_channel, *(extra_texts or ())]:
        if not raw:
            continue
        norm = _normalize_mc_text(str(raw))
        if _MODERN_COUNTRY_ANCHOR_KW_RE.search(norm):
            return True
    return False


def is_pure_edm_drift(
    *,
    title: str = "",
    artist: str = "",
    channel: str = "",
    tags: list[str] | tuple[str, ...] | None = None,
    extra_texts: list[str] | tuple[str, ...] | None = None,
) -> bool:
    """Return True if track is pure-EDM/club-pop drift lacking any modern-country fusion anchor."""
    if has_modern_country_anchor(
        title=title,
        artist=artist,
        channel=channel,
        tags=tags,
        extra_texts=extra_texts,
    ):
        return False
    norm_title = unicodedata.normalize("NFKC", str(title or ""))
    norm_artist = unicodedata.normalize("NFKC", str(artist or ""))
    norm_channel = unicodedata.normalize("NFKC", str(channel or ""))
    if _PURE_EDM_DRIFT_ARTISTS_RE.search(norm_artist) or _PURE_EDM_DRIFT_ARTISTS_RE.search(norm_channel):
        return True
    all_fields = [norm_title, norm_artist, norm_channel, *(tags or ()), *(extra_texts or ())]
    for raw in all_fields:
        if not raw:
            continue
        norm = unicodedata.normalize("NFKC", str(raw))
        if _PURE_EDM_DRIFT_GENRE_RE.search(norm):
            return True
    return False


def make_track_id(
    artist: str,
    title: str,
    isrc: str | None = None,
    mbid: str | None = None,
) -> str:
    """Deterministic platform-agnostic track ID preferring ISRC > MBID > normalized key."""
    if isrc:
        seed = f"isrc:{isrc.strip().upper()}"
    elif mbid:
        seed = f"mbid:{mbid.strip().lower()}"
    else:
        seed = f"key:{normalize_track_key(artist, title)}"
    digest = hashlib.sha1(seed.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]
    return f"trk_{digest}"


LEGACY_STATION_ID_MAP: dict[str, str] = {
    "indie_groove_hooks": "pes_passion_groove",
    "indie_groove_cult": "pes_passion_groove",
}


def normalize_station_id(station_id: str) -> str:
    """Map deprecated station IDs (e.g. indie_groove_hooks / indie_groove_cult) to their canonical successor."""
    clean = str(station_id or "").strip()
    return LEGACY_STATION_ID_MAP.get(clean, clean)


@dataclass(slots=True)
class StationConfig:
    """Configuration for a single radio station."""

    station_id: str
    name: str
    seed_tags: list[str]
    seed_artists: list[str]
    max_popularity_views: int = 500_000_000
    exploration_rate: float = 1.0
    vibe: str = ""
    region_policy: str = "any"  # "western_only" | "japanese_only" | "mixed" | "any"
    target_theory_vector: dict[str, float] = field(default_factory=dict)
    bpm_zones: list[str] = field(default_factory=list)
    theory_archetypes: list[str] = field(default_factory=list)
    spotify_anchor_seeds: list[str] = field(default_factory=list)
    pes_anchors: list[str] = field(default_factory=list)
    emily_anchors: list[str] = field(default_factory=list)
    discovery_queries: list[str] = field(default_factory=list)
    weighted_seeds: list[dict[str, Any]] = field(default_factory=list)
    negative_style_keywords: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "station_id": self.station_id,
            "name": self.name,
            "seed_tags": list(self.seed_tags),
            "seed_artists": list(self.seed_artists),
            "max_popularity_views": int(self.max_popularity_views),
            "exploration_rate": float(self.exploration_rate),
        }
        if self.vibe:
            payload["vibe"] = self.vibe
        if self.region_policy and self.region_policy != "any":
            payload["region_policy"] = self.region_policy
        if self.target_theory_vector:
            payload["target_theory_vector"] = {
                str(k): round(float(v), 4) for k, v in self.target_theory_vector.items()
            }
        if self.bpm_zones:
            payload["bpm_zones"] = list(self.bpm_zones)
        if self.theory_archetypes:
            payload["theory_archetypes"] = list(self.theory_archetypes)
        if self.spotify_anchor_seeds:
            payload["spotify_anchor_seeds"] = list(self.spotify_anchor_seeds)
        if self.pes_anchors:
            payload["pes_anchors"] = list(self.pes_anchors)
        if self.emily_anchors:
            payload["emily_anchors"] = list(self.emily_anchors)
        if self.discovery_queries:
            payload["discovery_queries"] = list(self.discovery_queries)
        if self.weighted_seeds:
            payload["weighted_seeds"] = list(self.weighted_seeds)
        if self.negative_style_keywords:
            payload["negative_style_keywords"] = list(self.negative_style_keywords)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StationConfig:
        raw_id = str(data["station_id"]).strip()
        station_id = normalize_station_id(raw_id)
        is_legacy = raw_id in LEGACY_STATION_ID_MAP
        raw_target = data.get("target_theory_vector") or {}
        target_vec = (
            {str(k).upper(): float(v) for k, v in raw_target.items()}
            if isinstance(raw_target, dict)
            else {}
        )
        max_views = int(data.get("max_popularity_views", 500_000_000))
        if is_legacy and max_views == 500_000:
            max_views = 500_000_000
        return cls(
            station_id=station_id,
            name=str(data["name"]).strip(),
            seed_tags=[str(t).strip().lower() for t in data.get("seed_tags", []) if str(t).strip()],
            seed_artists=[str(a).strip() for a in data.get("seed_artists", []) if str(a).strip()],
            max_popularity_views=max_views,
            exploration_rate=float(data.get("exploration_rate", 1.0)),
            vibe=str(data.get("vibe") or "").strip(),
            region_policy=str(data.get("region_policy") or "any").strip().lower(),
            target_theory_vector=target_vec,
            bpm_zones=[str(z).strip() for z in data.get("bpm_zones", []) if str(z).strip()],
            theory_archetypes=[str(a).strip() for a in data.get("theory_archetypes", []) if str(a).strip()],
            spotify_anchor_seeds=[str(s).strip() for s in data.get("spotify_anchor_seeds", []) if str(s).strip()],
            pes_anchors=[str(s).strip() for s in data.get("pes_anchors", []) if str(s).strip()],
            emily_anchors=[str(s).strip() for s in data.get("emily_anchors", []) if str(s).strip()],
            discovery_queries=[str(q).strip() for q in data.get("discovery_queries", []) if str(q).strip()],
            weighted_seeds=[dict(item) for item in data.get("weighted_seeds", []) if isinstance(item, dict)],
            negative_style_keywords=[
                str(k).strip().lower() for k in data.get("negative_style_keywords", []) if str(k).strip()
            ],
        )


@dataclass(slots=True)
class TrackEntity:
    """Platform-agnostic song entity keyed by ISRC, MBID, and normalized (artist, title)."""

    track_id: str
    canonical_key: str
    artist: str
    title: str
    tags: list[str] = field(default_factory=list)
    isrc: str | None = None
    mbid: str | None = None
    release_year: int | None = None
    view_count: int | None = None
    duration_seconds: int | None = None
    video_id: str | None = None
    unplayable: bool = False
    source: str = "unknown"
    seed_artist: str | None = None
    seed_archetype: str | None = None
    cooccurrence_count: int = 1
    discovery_sources: list[str] = field(default_factory=list)
    discovery_route: str | None = None
    deezer_id: int | None = None
    deezer_bpm: float | None = None
    deezer_gain: float | None = None
    deezer_rank: int | None = None
    mir_vector: list[float] | None = None

    @classmethod
    def build(
        cls,
        artist: str,
        title: str,
        tags: list[str] | None = None,
        isrc: str | None = None,
        mbid: str | None = None,
        release_year: int | None = None,
        view_count: int | None = None,
        duration_seconds: int | None = None,
        video_id: str | None = None,
        source: str = "unknown",
        seed_artist: str | None = None,
        seed_archetype: str | None = None,
        cooccurrence_count: int = 1,
        discovery_sources: list[str] | None = None,
        discovery_route: str | None = None,
        deezer_id: int | None = None,
        deezer_bpm: float | None = None,
        deezer_gain: float | None = None,
        deezer_rank: int | None = None,
        mir_vector: list[float] | None = None,
    ) -> TrackEntity:
        clean_artist = (artist or "Unknown Artist").strip()
        clean_title = (title or "Untitled").strip()
        canonical_key = normalize_track_key(clean_artist, clean_title)
        track_id = make_track_id(clean_artist, clean_title, isrc=isrc, mbid=mbid)
        norm_tags = sorted({t.strip().lower() for t in (tags or []) if t and t.strip()})
        sources = list(dict.fromkeys(str(s).strip() for s in (discovery_sources or []) if str(s).strip()))
        return cls(
            track_id=track_id,
            canonical_key=canonical_key,
            artist=clean_artist,
            title=clean_title,
            tags=norm_tags,
            isrc=isrc.strip().upper() if isrc else None,
            mbid=mbid.strip().lower() if mbid else None,
            release_year=release_year,
            view_count=view_count,
            duration_seconds=duration_seconds,
            video_id=video_id,
            unplayable=False,
            source=source,
            seed_artist=seed_artist.strip() if seed_artist else None,
            seed_archetype=seed_archetype.strip() if seed_archetype else None,
            cooccurrence_count=max(1, int(cooccurrence_count)),
            discovery_sources=sources,
            discovery_route=discovery_route.strip() if discovery_route else None,
            deezer_id=deezer_id,
            deezer_bpm=float(deezer_bpm) if deezer_bpm is not None else None,
            deezer_gain=float(deezer_gain) if deezer_gain is not None else None,
            deezer_rank=int(deezer_rank) if deezer_rank is not None else None,
            mir_vector=[float(v) for v in mir_vector] if mir_vector is not None else None,
        )


@dataclass(slots=True)
class PlaybackResolution:
    """Platform-specific playback mapping returned by an adapter."""

    platform: str
    platform_track_id: str
    title: str
    artist: str
    view_count: int | None = None
    duration_seconds: int | None = None
    release_year: int | None = None
    artist_browse_id: str | None = None


@dataclass(slots=True)
class RankedCandidate:
    """Track paired with its MIR/Bandit score, discovery route, 4-layer match, and summary."""

    track: TrackEntity
    score: float
    exploit_score: float
    explore_bonus: float
    mode: str  # "活用" or "探索"
    hidden_level: str
    matched_tags: list[str]
    theory_vector: list[float] | None = None
    theory_explanation: dict[str, Any] | None = None
    mir_vector: list[float] | None = None
    mir_layers: dict[str, Any] | None = None
    measured_bpm: float | None = None
    sweetspot_score: float | None = None

    def to_queue_dict(self) -> dict[str, Any]:
        views_label = (
            f"{self.track.view_count:,} views" if self.track.view_count is not None else "views不明"
        )
        route_str = self.track.discovery_route or (
            f"シード関連: {self.track.seed_artist}" if self.track.seed_artist else "協調グラフ発掘"
        )
        tags_str = ", ".join(self.matched_tags[:3]) if self.matched_tags else route_str
        summary = f"{self.mode} | 隠れ度:{self.hidden_level} ({views_label}) | {tags_str}"
        payload: dict[str, Any] = {
            "track_id": self.track.track_id,
            "video_id": self.track.video_id,
            "artist": self.track.artist,
            "title": self.track.title,
            "tags": self.track.tags,
            "isrc": self.track.isrc,
            "mbid": self.track.mbid,
            "release_year": self.track.release_year,
            "view_count": self.track.view_count,
            "duration_seconds": self.track.duration_seconds,
            "source": self.track.source,
            "seed_artist": self.track.seed_artist,
            "seed_archetype": self.track.seed_archetype,
            "cooccurrence_count": self.track.cooccurrence_count,
            "discovery_sources": list(self.track.discovery_sources),
            "discovery_route": route_str,
            "measured_bpm": round(float(self.measured_bpm), 1) if self.measured_bpm else None,
            "sweetspot_score": round(float(self.sweetspot_score), 3) if self.sweetspot_score is not None else None,
            "score": round(float(self.score), 4),
            "reason": {
                "mode": self.mode,
                "exploit_score": round(float(self.exploit_score), 4),
                "explore_bonus": round(float(self.explore_bonus), 4),
                "hidden_level": self.hidden_level,
                "matched_tags": self.matched_tags[:3],
                "discovery_route": route_str,
                "summary": summary,
            },
        }
        if self.theory_vector is not None:
            payload["theory_vector"] = [round(float(v), 4) for v in self.theory_vector]
        if self.theory_explanation is not None:
            payload["theory_explanation"] = self.theory_explanation
        if self.mir_vector is not None:
            payload["mir_vector"] = [round(float(v), 4) for v in self.mir_vector]
        if self.mir_layers is not None:
            payload["mir_layers"] = self.mir_layers
        return payload


def load_stations_yaml(path: Path) -> list[StationConfig]:
    """Load StationConfig list from YAML file."""
    if not path.exists():
        return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    entries = raw.get("stations", []) if isinstance(raw, dict) else []
    return [StationConfig.from_dict(item) for item in entries if isinstance(item, dict)]


def load_history_index(path: Path) -> tuple[set[str], set[str]]:
    """Load known_video_ids and known_track_keys from stations.yaml history_index section."""
    if not path.exists():
        return set(), set()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        return set(), set()
    idx = raw.get("history_index") or {}
    if not isinstance(idx, dict):
        return set(), set()
    vids = {str(v).strip() for v in idx.get("known_video_ids", []) if str(v).strip()}
    keys = {str(k).strip() for k in idx.get("known_track_keys", []) if str(k).strip()}
    return vids, keys


def load_known_familiar_artists(path: Path) -> set[str]:
    """Load normalized known_familiar_artists (including split collab credits) from stations.yaml."""
    if not path.exists():
        return set()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        return set()
    idx = raw.get("history_index") or {}
    if not isinstance(idx, dict):
        return set()
    familiar: set[str] = set()
    for a in idx.get("known_familiar_artists", []):
        text = str(a).strip()
        if not text:
            continue
        full_norm = normalize_artist(text)
        if full_norm:
            familiar.add(full_norm)
        for token in split_artist_credits(text):
            familiar.add(token)
    return familiar


def save_stations_yaml(
    path: Path,
    stations: list[StationConfig],
    meta: dict[str, Any] | None = None,
    history_index: dict[str, Any] | None = None,
) -> None:
    """Write StationConfig list (plus optional meta and history_index) to YAML cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    if meta:
        payload["meta"] = meta
    if history_index:
        payload["history_index"] = history_index
    payload["stations"] = [s.to_dict() for s in stations]
    text = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True, default_flow_style=False)
    path.write_text(text, encoding="utf-8")
