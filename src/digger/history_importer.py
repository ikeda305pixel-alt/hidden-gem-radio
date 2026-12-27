"""Auto-generate config/stations.yaml from YouTube / YouTube Music watch history & likes.

Supported sources:
1. ytmusicapi browser/oauth auth (`data/browser.json`, `data/oauth.json`, `config/browser.json`)
   -> get_history() & get_liked_songs()
2. Google Takeout `watch-history.json` (`data/watch-history.json`)
   -> music video extractor with recency x frequency weighting:
      weight = math.log1p(play_count) * math.exp(-days_ago / 120.0)

Routes history entries into the 5 Deep Music Theory DNA stations, attaches normalized
`weighted_seeds` (0.0-1.0) per station, and records `known_video_ids` / `known_track_keys`
so heavy-rotation tracks themselves are skipped while their hidden-gem neighborhoods are dug first.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from ytmusicapi import YTMusic

from src.adapters.youtube import resolve_youtube_auth_file
from src.digger.listenbrainz import ListenBrainzClient
from src.models import (
    StationConfig,
    normalize_artist,
    normalize_track_key,
    save_stations_yaml,
    split_artist_credits,
)
from src.recommender.theory_features import (
    DEFAULT_THEORY_PROFILE_PATH,
    load_music_theory_profile,
)

logger = logging.getLogger(__name__)

# Noise / overly generic tags to avoid using as station clustering anchors
_GENERIC_TAGS = {
    "seen live",
    "favorites",
    "favourite",
    "english",
    "british",
    "american",
    "swedish",
    "japanese",
    "uk",
    "usa",
    "music",
    "male vocalists",
    "female vocalists",
    "2000s",
    "2010s",
    "2020s",
}

_TAKEOUT_PREFIX_EN = re.compile(r"^Watched\s+", re.IGNORECASE)
_TAKEOUT_SUFFIX_JP = re.compile(r"\s*を視聴しました\s*$")
_NON_MUSIC_TITLE_RE = re.compile(
    r"\b(?:tutorial|full course|news|podcast|gameplay|walkthrough|review|unboxing|"
    r"vlog|reaction|trailer|episode\s*\d+|lecture|interview|highlights|shorts|recipe|cooking)\b|"
    r"(?:ニュース|速報|解説|講座|入門|第\d+回|実況|レビュー|開封|切り抜き|まとめ|生配信|雑談|料理|レシピ)",
    re.IGNORECASE,
)
_NON_MUSIC_CHANNEL_RE = re.compile(
    r"(?:\b(?:tech|tips|gaming|gamer|podcast|news|channel|tv|clips|studio|academy|"
    r"coding|programming|cooking|kitchen|vlog|review)\b|"
    r"(?:実況|解説|ニュース|切り抜き|チャンネル|教室|料理|講座|速報))",
    re.IGNORECASE,
)
_EPISODE_OR_NUMBERED_RE = re.compile(
    r"(?:#\d+|\b(?:ep\.?|part|vol\.?)\s*\d+\b|第\d+回)",
    re.IGNORECASE,
)
_COLLAB_SPLIT_RE = re.compile(
    r"\s*(?:\b(?:feat|ft|vs)\.?(?=\s|$)|\b(?:featuring|with)\b|&|,|\s+x\s+|×)\s*",
    re.IGNORECASE,
)
_MUSIC_SIGNAL_TITLE_RE = re.compile(
    r"(?:\b(?:official\s*(?:(?:hd|4k|music|lyric|audio|visuali[sz]er)\s*)*(?:video|audio|mv|m/v|lyric|visuali[sz]er)|"
    r"music\s*video|lyric\s*video|feat\.?|ft\.?|remix|acoustic|mv|full\s*song|topic|a\s+colors\s+show|boiler\s*room)\b|"
    r"\bM/V\b|"
    r"[\(\[\{]\s*(?:official\s*)?(?:audio|lyrics?|original\s+mix|remix|extended\s+mix|live\s+(?:on|at)\s+[^\)\]\}]*)\s*[\)\]\}])",
    re.IGNORECASE,
)
_MUSIC_CHANNEL_RE = re.compile(
    r"(?:\s*-\s*(?:topic|トピック)$|vevo$|records?$|music$|official\s*(?:music|artist)|"
    r"sounds?$|recordings?$|^\s*(?:kexp|boiler\s*room|ninja\s*tune|colors|colorsxstudios|sub\s*pop|"
    r"warp\s*records|xl\s*recordings|domino\s*recording\s*co\.?|4ad|matador\s*records|spinnin'\s*records|"
    r"armada\s*music|anjunadeep|anjunabeats|ultra\s*records|monstercat|ghostly\s*international)\s*$)",
    re.IGNORECASE,
)
_CHANNEL_CLEAN_RE = re.compile(
    r"(?:\s*-\s*(?:topic|トピック)$|\s*official\s*vevo$|\s*vevo$|\s*official\s*(?:music|artist|channel)$|\s*official$)",
    re.IGNORECASE,
)
_JP_BRACKET_TITLE_RE = re.compile(r"^[「『](.+?)[」』]$")
_AD_DETAIL_RE = re.compile(r"(?:google\s*ads|広告)", re.IGNORECASE)
_JP_SCRIPT_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")

# 5-station classification lexicons
_JP_HIPHOP_ARTISTS = {
    "bad hop", "yzerr", "t pablow", "ak 69", "zorn", "creepy nuts", "awich",
    "jp the wavy", "lex", "ralph", "jjj", "kid fresino", "bim", "kzm", "tohji",
    "watson", "lana", "chanmina", "ちゃんみな", "梅田サイファー", "舐達麻", "般若",
    "kohh", "千葉雄喜", "yellow bucks", "eyden", "bonbero", "c o s a", "5lack",
    "punpee", "stuts", "仙人掌", "kandytown", "keiju", "io", "ozworld", "red eye",
    "jin dogg", "guca owl", "rykeydaddydirty", "anarchy", "norikiyo",
    "salu", "kohjiya", "dahlia", "mari", "百足", "韻マン", "mcニガリ", "r指定",
    "daichi yamamoto", "kvi baba", "hideyoshi", "gottz", "mud", "vava",
    "elle teresa", "candee", "campanella", "issugi", "seeda", "nujabes", "shing02",
}
_JP_HIPHOP_KW_RE = re.compile(
    r"(?:ラップ|ヒップホップ|フリースタイル|サイファー|ストリート|ビーフ|ラップスタア|"
    r"\b(?:j-?rap|japanese\s*hip\s*hop|cypher|freestyle|hood|drill|trap|mc\s*battle|03-?\s*performance)\b)",
    re.IGNORECASE,
)
_US_HIPHOP_ARTISTS = {
    "bbno", "migos", "j cole", "lil durk", "kyle", "macklemore", "lupe fiasco",
    "drake", "eminem", "kendrick lamar", "travis scott", "future", "21 savage",
    "metro boomin", "tyler the creator", "jid", "denzel curry", "a ap rocky",
    "asap rocky", "playboi carti", "gunna", "lil baby", "baby keem", "amine",
    "yung gravy", "snoop dogg", "kanye west", "pusha t", "joey bada", "jack harlow",
    "da baby", "dababy", "kodak black", "roddy ricch", "lil wayne", "50 cent",
    "outkast", "anderson paak", "mac miller", "logic", "big sean",
    "lil yachty", "social house", "dj shadow", "run the jewels", "cardi b",
    "iggy azalea", "paul russell", "kent jones", "tha supreme",
    "connor price", "nic d", "shotgun willy",
}
_US_HIPHOP_KW_RE = re.compile(
    r"\b(?:hip\s*hop|rap|trap|drill|808|bouncy\s*rap|boom\s*bap|freestyle|cypher|gangsta)\b",
    re.IGNORECASE,
)
_UKG_BASS_ARTISTS = {
    "chrystal", "notion", "sammy virji", "interplanetary criminal", "conducta",
    "oppidan", "disclosure", "mph", "bicep", "fred again", "barry can t swim",
    "eliza rose", "joy anonymous", "p rallel", "salute", "overmono", "nia archives",
    "higgo", "badger", "dj ez", "mj cole", "todd edwards", "craig david",
    "silva bumpa", "main phase", "bklava", "soul mass transit system",
    "piri tommy", "piri", "tommy villiers", "dj q", "bakey", "breaka",
    "flava d", "royal t", "wookie", "zed bias", "artful dodger", "my nu leng",
    "dr dubplate", "bullet tooth", "prozak", "o flynn", "el b",
}
_UKG_BASS_KW_RE = re.compile(
    r"\b(?:ukg|uk\s*garage|2-?step|speed\s*garage|bassline|bass\s*house|future\s*garage|garage\s*house|notion\s+remix)\b",
    re.IGNORECASE,
)
_EDM_ARTISTS = {
    "avicii", "david guetta", "calvin harris", "saint jhn",
    "imanbek", "tiesto", "tiësto", "major lazer", "jax jones", "black eyed peas",
    "madism", "katy perry", "kygo", "zedd", "martin garrix", "alesso",
    "four tet", "skrillex", "daft punk", "swedish house mafia",
    "marshmello", "fisher", "peggy gou", "kaytranada", "sub focus", "chase status",
    "bonobo", "caribou", "flume", "odesza", "illenium", "porter robinson", "madeon",
    "galantis", "alan walker", "david guetta avicii", "diplo", "dom dolla", "john summit",
    "gryffin", "showtek", "eric prydz", "deadmau5", "kaskade", "lane 8", "rufus du sol",
    "above beyond", "hardwell", "afrojack", "nicky romero", "oliver heldens", "meduza",
    "bakermat", "la roux", "gamper dadoni", "snakehips", "dj snake",
    "flo rida", "ellie goulding", "dua lipa", "justin bieber", "mike perry",
    "sam smith", "kim petras", "chris brown", "rihanna", "elite force", "data",
    "chris lake", "riton", "justice",
}
_EDM_KW_RE = re.compile(
    r"\b(?:remix|edm|house|techno|trance|dnb|drum\s*and\s*bass|"
    r"dubstep|club\s*mix|original\s*mix|extended\s*mix|boiler\s*room|dj\s*set|dance\s*pop|progressive\s*house|festival\s*dance)\b",
    re.IGNORECASE,
)
_MELODIC_RAP_ALT_ARTISTS = {
    "lil peep", "juice wrld", "post malone", "the kid laroi", "24kgoldn", "blackbear",
    "iann dior", "mgk", "machine gun kelly", "jeremy zucker", "lil uzi vert",
    "xxxtentacion", "trippie redd", "nf", "lauv", "bazzi", "joji", "oliver tree",
    "d4vd", "powfu", "yungblud", "glaive", "brakence", "lil tecca", "polo g",
    "kid cudi", "chase atlantic", "billie eilish", "conan gray", "chelsea cutler",
    "alec benjamin", "tate mcrae", "jvke", "g eazy", "lil nas x", "elyotto",
    "twenty one pilots", "shaed", "sub urban", "halsey", "imagine dragons",
    "ari hicks", "margo", "margø", "papithbk",
}
_MELODIC_RAP_ALT_KW_RE = re.compile(
    r"\b(?:emo\s*rap|melodic\s*rap|alt-?pop|pop\s*punk|sad\s*trap|emo|heartbreak|soundcloud\s*rap)\b",
    re.IGNORECASE,
)
_PES_PASSION_ARTISTS = {
    "royel otis", "oberhofer", "foster the people", "fitz and the tantrums", "hozier",
    "earth wind fire", "surfaces", "dominic fike", "dope lemon", "phoenix",
    "bastille", "walk the moon", "tame impala", "vulfpeck", "khruangbin",
    "two door cinema club", "vampire weekend", "mgmt", "jungle",
    "bruno mars", "silk sonic", "mac demarco", "men i trust", "clairo",
    "rex orange county", "still woozy", "glass animals", "the 1975",
    "arctic monkeys", "cage the elephant", "the strokes", "the shins",
    "phoebe bridgers", "dice", "rancid eddie", "the rare occasions", "borns", "børns",
    "architecture in helsinki", "the royal concept", "milky chance", "nicky youre",
    "eagles of death metal", "tally hall", "george ezra", "tai verdes", "mkto",
    "toploader", "the weeknd", "robin thicke", "miley cyrus", "charlie puth",
    "toto", "fall out boy", "benson boone", "journey", "the temper trap",
    "passion pit", "crystal castles", "fever ray", "keane", "azymuth",
    "balkan beat box", "black blood", "nina zilli", "babasonicos", "babasónicos",
}
_PARISIAN_CHIC_ARTISTS = {
    "l imperatrice", "kid francescoli", "french 79", "charlie faron", "ali danel",
    "dopamoon", "engelwood", "bon entendeur", "vendredi sur mer", "therapie taxi",
    "ashley park", "black lodge collective", "yael naim", "parcels", "metronomy",
    "polo pan", "claire laffut", "angele", "stromae", "m83", "air", "sebastien tellier",
    "feist", "caravan palace", "paradis", "lewis ofman",
}
_PARISIAN_CHIC_KW_RE = re.compile(
    r"\b(?:french\s*pop|french\s*house|nu-?disco|parisian|emily\s*in\s*paris|chanson)\b",
    re.IGNORECASE,
)
_JPOP_CITYPOP_ARTISTS = {
    "southern all stars", "keisuke kuwata", "tatsuro yamashita", "imase",
    "fujii kaze", "vaundy", "official higedandism", "hoshino gen", "suchmos",
    "nulbarich", "kroi", "lucky kilimanjaro", "sirup", "king gnu", "hikaru utada",
    "kenshi yonezu", "yoasobi", "ado", "sakanaction", "sheena ringo",
    "mariya takeuchi", "yumi matsutoya", "miki matsubara", "toshiki kadomatsu",
    "anri", "taeko onuki", "spitz", "mr children", "mrs green apple", "back number",
    "aimyon", "iri", "daoko", "natori", "perfume", "radwimps", "bump of chicken",
    "yorushika", "zutomayo", "aimer", "eve", "lisa", "casiopea", "t square",
    "one ok rock", "asian kung fu generation", "sekai no owari", "milet", "yama",
    "yuuri", "tani yuuki", "meiko nakahara", "junko ohashi", "takako mamiya",
    "omega tribe", "masayoshi takanaka", "ryuichi sakamoto", "mondo grosso", "lamp",
    "hybs",
}
_OLD_SCHOOL_HIPHOP_ARTISTS = {
    "the pharcyde", "pharcyde", "mobb deep", "2pac", "tupac", "a tribe called quest",
    "souls of mischief", "gang starr", "pete rock", "pete rock cl smooth", "cl smooth",
    "nas", "de la soul", "digable planets", "wu tang clan", "slum village",
    "common", "mos def", "talib kweli", "black star", "notorious b i g", "biggie",
    "big l", "mf doom", "madvillain", "hieroglyphics", "cypress hill",
    "del the funky homosapien", "camp lo", "eric b rakim", "rakim", "public enemy",
    "nwa", "ice cube", "dr dre", "warren g", "method man", "raekwon",
    "ghostface killah", "gza", "big pun", "az", "fugees", "lauryn hill",
    "pharoahe monch",
}
_OLD_SCHOOL_HIPHOP_KW_RE = re.compile(
    r"\b(?:boom\s*bap|jazz\s*rap|90s\s*hip\s*hop|old\s*school\s*hip\s*hop|"
    r"golden\s*age\s*hip\s*hop|east\s*coast\s*hip\s*hop|g-?funk)\b",
    re.IGNORECASE,
)
_LOFI_JAZZ_SAMPLING_ARTISTS = {
    "nujabes", "uyama hiroto", "j dilla", "haruka nakamura", "green assassin dollar",
    "elisa", "freestyle", "mac ayres", "pinkpantheress", "fat jon", "nomak",
    "dj okawari", "bop alloy", "substantial", "shing02", "cise starr",
    "kenichiro nishihara", "re plus", "michita", "tsutchie", "force of nature",
    "dj krush", "knxwledge", "madlib", "flying lotus", "tom misch", "masego",
    "fkj", "loyle carner", "alfa mist", "robert glasper", "erykah badu",
    "d angelo", "sade", "saib", "saib.",
}
_LOFI_JAZZ_SAMPLING_KW_RE = re.compile(
    r"(?:\b(?:lo-?fi|lofi|jazz\s*hop|jazzy\s*beats?|jazzy\s*hip\s*hop|chillhop|"
    r"chill\s*beats?|instrumental\s*hip\s*hop|mellow\s*soul|soul\s*sampling|sampling\s*source)\b|"
    r"(?:元ネタ|サンプリング元|ジャジービーツ|ローファイ))",
    re.IGNORECASE,
)
_FAST_FURIOUS_PRIORITY_TRACKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("g eazy", re.compile(r"\bgood\s+life\b", re.IGNORECASE)),
    ("kehlani", re.compile(r"\bgood\s+life\b", re.IGNORECASE)),
    ("teriyaki boyz", re.compile(r"\btokyo\s+drift\b", re.IGNORECASE)),
    ("black eyed peas", re.compile(r"\bmamacita\b", re.IGNORECASE)),
    ("ozuna", re.compile(r"\bmamacita\b", re.IGNORECASE)),
    ("j rey soul", re.compile(r"\bmamacita\b", re.IGNORECASE)),
    ("j balvin", re.compile(r"\bay\s+vamos\b", re.IGNORECASE)),
    ("pitbull", re.compile(r"\b(?:oye|hey\s+ma)\b", re.IGNORECASE)),
    ("grits", re.compile(r"\b(?:my\s+life\s+be\s+like|ooh\s+aah)\b", re.IGNORECASE)),
)
_FAST_FURIOUS_PRIORITY_ARTISTS: frozenset[str] = frozenset(
    {"teriyaki boyz", "j balvin", "pitbull", "grits", "ozuna", "j rey soul"}
)
_FAST_FURIOUS_DRIVE_ARTISTS: frozenset[str] = frozenset(
    {
        "teriyaki boyz", "j balvin", "pitbull", "grits", "don omar", "daddy yankee",
        "ozuna", "maluma", "bad bunny", "nicky jam", "sean paul", "ludacris",
        "wiz khalifa", "j rey soul", "farruko", "anuel aa", "myke towers",
        "rauw alejandro", "karol g", "becky g", "tego calderon", "wisin",
        "yandel", "wisin yandel", "plan b", "el alfa", "arcangel", "feid",
        "jhay cortez", "jhayco", "manuel turizo", "sech", "zion lennox",
        "2 chainz", "tyga", "lil jon", "fat joe", "delinquent habits",
    }
)
_FAST_FURIOUS_DRIVE_KW_RE = re.compile(
    r"(?:\b(?:reggaeton|dembow|latin\s*(?:hip\s*hop|rap|trap|urban|drive)|"
    r"fast\s*(?:&|and)\s*furious|tokyo\s*drift|street\s*drive|perreo|urbano\s*latino)\b|"
    r"(?:ワイスピ|ワイルドスピード|レゲトン|高速ドライブ))",
    re.IGNORECASE,
)


def is_fast_furious_priority_entry(artist: str, title: str = "") -> bool:
    """Return True if (artist, title) matches one of the 6 priority Fast & Furious Drive tracks."""
    candidate_norms: set[str] = set()
    for token in _split_artist_tokens(artist):
        candidate_norms.update(_artist_lookup_variants(token))
    text_title = str(title or "")
    for art_key, title_re in _FAST_FURIOUS_PRIORITY_TRACKS:
        if art_key in candidate_norms and title_re.search(text_title):
            return True
    return False


def fast_furious_priority_multiplier(artist: str, title: str = "") -> float:
    """Return seed/calibration weight multiplier emphasizing the 6 core Fast & Furious Drive tracks."""
    if is_fast_furious_priority_entry(artist, title):
        return 2.5
    candidate_norms: set[str] = set()
    for token in _split_artist_tokens(artist):
        candidate_norms.update(_artist_lookup_variants(token))
    if candidate_norms & _FAST_FURIOUS_PRIORITY_ARTISTS:
        return 1.35
    return 1.0


_MODERN_COUNTRY_PRIORITY_TRACKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("pitbull", re.compile(r"\btimber\b", re.IGNORECASE)),
    ("kesha", re.compile(r"\btimber\b", re.IGNORECASE)),
    ("ke ha", re.compile(r"\btimber\b", re.IGNORECASE)),
    ("avicii", re.compile(r"\b(?:wake\s+me\s+up|hey\s+brother)\b", re.IGNORECASE)),
    ("lil nas x", re.compile(r"\bold\s+town\s+road\b", re.IGNORECASE)),
    ("billy ray cyrus", re.compile(r"\bold\s+town\s+road\b", re.IGNORECASE)),
    ("vigiland", re.compile(r"\bfriday\s+night\b", re.IGNORECASE)),
    ("blanco brown", re.compile(r"\bthe\s+git\s+up\b", re.IGNORECASE)),
)
_MODERN_COUNTRY_CROSSOVER_TRACKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("post malone", re.compile(r"\b(?:i\s+had\s+some\s+help|pour\s+me\s+a\s+drink|guy\s+for\s+that|f-?1\s+trillion)\b", re.IGNORECASE)),
    ("morgan wallen", re.compile(r"\bi\s+had\s+some\s+help\b", re.IGNORECASE)),
    ("marshmello", re.compile(r"\b(?:miles\s+on\s+it|one\s+thing\s+right)\b", re.IGNORECASE)),
    ("kane brown", re.compile(r"\b(?:miles\s+on\s+it|one\s+thing\s+right)\b", re.IGNORECASE)),
    ("shaboozey", re.compile(r"\b(?:a\s+bar\s+song|tipsy)\b", re.IGNORECASE)),
    ("dasha", re.compile(r"\baustin\b", re.IGNORECASE)),
    ("bebe rexha", re.compile(r"\bmeant\s+to\s+be\b", re.IGNORECASE)),
    ("florida georgia line", re.compile(r"\b(?:meant\s+to\s+be|cruise)\b", re.IGNORECASE)),
    ("nelly", re.compile(r"\bcruise\b", re.IGNORECASE)),
    ("diplo", re.compile(r"\b(?:heartless|thomas\s+wesley|lonely|dance\s+with\s+me)\b", re.IGNORECASE)),
    ("breland", re.compile(r"\bmy\s+truck\b", re.IGNORECASE)),
)
_MODERN_COUNTRY_PRIORITY_ARTISTS: frozenset[str] = frozenset(
    {
        "vigiland", "blanco brown", "shaboozey", "morgan wallen", "kane brown",
        "dasha", "florida georgia line", "breland", "billy ray cyrus",
    }
)
_MODERN_COUNTRY_CROSSOVER_ARTISTS: frozenset[str] = _MODERN_COUNTRY_PRIORITY_ARTISTS | frozenset(
    {
        "luke combs", "luke bryan", "zach bryan", "jelly roll", "bailey zimmerman", "lainey wilson",
        "jordan davis", "walker hayes", "sam hunt", "thomas rhett", "dan shay",
        "old dominion", "mitchell tenpenny", "hardy", "ernest", "russell dickerson",
        "dustin lynch", "midland", "thomas wesley", "kelsea ballerini", "megan moroney",
        "nate smith", "jason aldean", "keith urban", "chris stapleton", "koe wetzel",
        "upchurch", "yelawolf", "bigxthaplug",
    }
)
_MODERN_COUNTRY_CROSSOVER_KW_RE = re.compile(
    r"(?:\b(?:country\s*edm|country\s*trap|trailer\s*trap|country\s*pop|country\s*crossover|"
    r"modern\s*country|folktronica|stomp\s*(?:&|and)?\s*clap|banjo\s*(?:trap|edm|beat|remix)|"
    r"hick\s*hop|bro\s*country)\b|"
    r"(?:モダンカントリー|カントリーedm|カントリートラップ))",
    re.IGNORECASE,
)


def is_modern_country_priority_entry(artist: str, title: str = "") -> bool:
    """Return True if (artist, title) matches one of the 6 core Modern Country Crossover tracks."""
    candidate_norms: set[str] = set()
    for token in _split_artist_tokens(artist):
        candidate_norms.update(_artist_lookup_variants(token))
    text_title = str(title or "")
    for art_key, title_re in _MODERN_COUNTRY_PRIORITY_TRACKS:
        if art_key in candidate_norms and title_re.search(text_title):
            return True
    return False


def is_modern_country_crossover_track(artist: str, title: str = "") -> bool:
    """Return True if (artist, title) matches a known modern country crossover collaboration track."""
    candidate_norms: set[str] = set()
    for token in _split_artist_tokens(artist):
        candidate_norms.update(_artist_lookup_variants(token))
    text_title = str(title or "")
    for art_key, title_re in _MODERN_COUNTRY_CROSSOVER_TRACKS:
        if art_key in candidate_norms and title_re.search(text_title):
            return True
    return False


def modern_country_priority_multiplier(artist: str, title: str = "") -> float:
    """Return seed/calibration weight multiplier (2.5x core 6 tracks, 1.35x crossover/related artists)."""
    if is_modern_country_priority_entry(artist, title):
        return 2.5
    if is_modern_country_crossover_track(artist, title):
        return 1.35
    candidate_norms: set[str] = set()
    for token in _split_artist_tokens(artist):
        candidate_norms.update(_artist_lookup_variants(token))
    if candidate_norms & _MODERN_COUNTRY_PRIORITY_ARTISTS:
        return 1.35
    return 1.0


def compute_recency_frequency_weight(play_count: int, days_ago: float) -> float:
    """Compute YouTube history seed weight: log1p(play_count) * exp(-days_ago / 120.0)."""
    count = max(0, int(play_count))
    age_days = max(0.0, float(days_ago))
    return float(math.log1p(count) * math.exp(-age_days / 120.0))


def default_theory_stations(
    profile_path: Path | str = DEFAULT_THEORY_PROFILE_PATH,
) -> list[StationConfig]:
    """Load the 12 thematic MIR + Collaborative Graph stations from config/music_theory_profile.yaml."""
    profile = load_music_theory_profile(profile_path)
    raw_stations = profile.get("stations") or []
    stations = [StationConfig.from_dict(item) for item in raw_stations if isinstance(item, dict)]
    if stations:
        return stations
    return default_fallback_stations()


def default_fallback_stations() -> list[StationConfig]:
    """Fallback stations prioritizing the 12 canonical stations."""
    profile_stations = load_music_theory_profile(DEFAULT_THEORY_PROFILE_PATH).get("stations") or []
    if profile_stations:
        return [StationConfig.from_dict(item) for item in profile_stations if isinstance(item, dict)]
    return [
        StationConfig(
            station_id="pes_passion_groove",
            name="PES パッション",
            vibe="疾走・異国グルーヴ・青臭い高揚",
            region_policy="western_only",
            seed_tags=["indie pop", "folktronica", "indietronica"],
            seed_artists=["Phoenix", "Royel Otis", "Oberhofer"],
            max_popularity_views=500_000_000,
            exploration_rate=1.0,
        ),
        StationConfig(
            station_id="parisian_chic_disco",
            name="フランスおしゃん",
            vibe="パリ街歩き・甘くて洒脱・軽やか",
            region_policy="western_only",
            seed_tags=["nu-disco", "french pop", "french house"],
            seed_artists=["L'Imperatrice", "Kid Francescoli", "French 79"],
            max_popularity_views=500_000_000,
            exploration_rate=1.0,
        ),
        StationConfig(
            station_id="edm_dance_party",
            name="ブチ上げ 4つ打ち",
            vibe="解放感・フェス・多幸感4つ打ち",
            region_policy="western_only",
            seed_tags=["melodic progressive house", "festival dance", "dance pop"],
            seed_artists=["Avicii", "Calvin Harris"],
            max_popularity_views=500_000_000,
            exploration_rate=0.9,
        ),
        StationConfig(
            station_id="ukg_bass_bounce",
            name="跳ねUKG ＆ ベース",
            vibe="2ステップ・深夜グルーヴ・跳ねベース",
            region_policy="western_only",
            seed_tags=["uk garage", "2-step", "speed garage", "bassline"],
            seed_artists=["Chrystal & NOTION", "Sammy Virji", "Interplanetary Criminal"],
            max_popularity_views=500_000_000,
            exploration_rate=1.0,
        ),
        StationConfig(
            station_id="old_school_hiphop",
            name="90s オールドスクール",
            vibe="90sブームバップ・ジャズラップ・生ドラム首振り",
            region_policy="western_only",
            seed_tags=["boom bap", "jazz rap", "90s hip hop"],
            seed_artists=["The Pharcyde", "Mobb Deep", "2Pac", "A Tribe Called Quest"],
            max_popularity_views=500_000_000,
            exploration_rate=1.0,
        ),
        StationConfig(
            station_id="lofi_jazz_sampling",
            name="チル・Lo-Fi ＆ 元ネタ",
            vibe="Nujabes系ジャジービーツ・メロウソウル・哀愁元ネタ",
            region_policy="mixed",
            seed_tags=["lo-fi hip hop", "jazz hop", "mellow soul", "instrumental hip hop"],
            seed_artists=["Nujabes", "Uyama Hiroto", "J Dilla", "Haruka Nakamura"],
            max_popularity_views=500_000_000,
            exploration_rate=1.0,
        ),
        StationConfig(
            station_id="fast_furious_drive",
            name="ワイスピ・ドライブ",
            vibe="夜の高速・レゲトン・ラテン＆ストリートドライブ",
            region_policy="mixed",
            seed_tags=["reggaeton", "latin hip hop", "dembow", "street drive hip hop"],
            seed_artists=["G-Eazy & Kehlani", "Teriyaki Boyz", "J Balvin", "Pitbull", "Grits"],
            max_popularity_views=500_000_000,
            exploration_rate=1.0,
        ),
        StationConfig(
            station_id="modern_country_crossover",
            name="モダン・カントリー融合",
            vibe="アコギ×4つ打ちEDM・808トラップ・最新カントリー融合",
            region_policy="western_only",
            seed_tags=[
                "country edm", "country trap", "country rap",
                "modern country pop", "country pop remix", "hick hop", "country crossover",
            ],
            seed_artists=[
                "Blanco Brown", "Shaboozey", "Kane Brown", "Morgan Wallen",
                "Dasha", "Breland", "Florida Georgia Line", "Walker Hayes",
                "Sam Hunt", "Bailey Zimmerman", "Luke Combs", "Luke Bryan",
                "Thomas Rhett", "Jordan Davis", "Jelly Roll", "Dustin Lynch",
                "Mitchell Tenpenny", "Hardy",
            ],
            max_popularity_views=500_000_000,
            exploration_rate=1.0,
        ),
    ]


def _artist_lookup_variants(name: str) -> set[str]:
    """Generate normalized lookup variants including ¥->y, $->s, and diacritic-stripped ASCII."""
    import unicodedata

    raw = str(name or "").strip()
    if not raw:
        return set()
    variants: set[str] = set()
    base = normalize_artist(raw)
    if base:
        variants.add(base)
    translit = raw.replace("¥", "y").replace("￥", "y").replace("$", "s")
    t_norm = normalize_artist(translit)
    if t_norm:
        variants.add(t_norm)
    decomposed = "".join(
        ch for ch in unicodedata.normalize("NFKD", translit) if not unicodedata.combining(ch)
    )
    d_norm = normalize_artist(decomposed)
    if d_norm:
        variants.add(d_norm)
    return variants


def _split_artist_tokens(artist: str) -> list[str]:
    """Split collaborative artist strings into full string + individual artist tokens."""
    raw = str(artist or "").strip()
    if not raw:
        return []
    tokens = [raw]
    for part in _COLLAB_SPLIT_RE.split(raw):
        cleaned = part.strip(" ()[]")
        if cleaned and cleaned not in tokens:
            tokens.append(cleaned)
    return tokens


def classify_entry_to_station(
    artist: str,
    title: str,
    tags: list[str] | None = None,
) -> str:
    """Route a YouTube/YTMusic watch entry into one of the 12 canonical thematic stations.

    Routes Fast & Furious / Reggaeton / Latin Hip-Hop cleanly to fast_furious_drive (mixed),
    Modern Country Crossover (Country EDM / Folktronica / Country Trap) to modern_country_crossover (western_only),
    Lo-Fi/Jazzy Beats/Sampling sources to lofi_jazz_sampling (mixed), enforces a strict
    Western/Japanese hard gate for western_only stations, and separates 90s Boom Bap/Jazz Rap
    (old_school_hiphop) from modern US Bounce (us_hiphop_bouncy).
    """
    from src.models import is_japanese_music_entity

    candidate_norms: set[str] = set()
    for token in _split_artist_tokens(artist):
        candidate_norms.update(_artist_lookup_variants(token))
    combined = " ".join([artist or "", title or "", *(tags or [])])

    # Step 0a: Priority Fast & Furious Drive tracks (before JP gate so Teriyaki Boyz routes cleanly)
    if is_fast_furious_priority_entry(artist, title):
        return "fast_furious_drive"

    # Step 0a2: Core 6 Modern Country Crossover tracks (before _FAST_FURIOUS_DRIVE_ARTISTS so Pitbull - Timber routes here)
    if is_modern_country_priority_entry(artist, title):
        return "modern_country_crossover"

    # Step 0b: Mixed Lo-Fi / Jazzy Beats / Sampling-Source station (Nujabes, Uyama Hiroto, J Dilla, Elisa, etc.)
    if candidate_norms & _LOFI_JAZZ_SAMPLING_ARTISTS:
        return "lofi_jazz_sampling"

    # Step 0c: Mixed Fast & Furious / Reggaeton / Latin Drive station
    if candidate_norms & _FAST_FURIOUS_DRIVE_ARTISTS:
        return "fast_furious_drive"

    # Step 1: Japanese hard gate FIRST (JP Hip-Hop -> japan_hiphop_street, other JP -> jpop_citypop_groove)
    jp_substrings = ("bad hop", "yzerr", "zorn", "awich", "creepy nuts", "舐達麻", "yellow bucks")
    if (candidate_norms & _JP_HIPHOP_ARTISTS) or any(
        k in norm for norm in candidate_norms for k in jp_substrings
    ):
        return "japan_hiphop_street"
    if candidate_norms & _JPOP_CITYPOP_ARTISTS:
        return "jpop_citypop_groove"
    if is_japanese_music_entity(artist, title):
        if _LOFI_JAZZ_SAMPLING_KW_RE.search(combined):
            return "lofi_jazz_sampling"
        if _FAST_FURIOUS_DRIVE_KW_RE.search(combined):
            return "fast_furious_drive"
        if _JP_HIPHOP_KW_RE.search(combined):
            return "japan_hiphop_street"
        return "jpop_citypop_groove"

    # Step 2: Explicit Western artist lexicons (country crossover checked before melodic/us/edm; UKG before EDM)
    if is_modern_country_crossover_track(artist, title) or (candidate_norms & _MODERN_COUNTRY_CROSSOVER_ARTISTS):
        return "modern_country_crossover"
    if candidate_norms & _PARISIAN_CHIC_ARTISTS:
        return "parisian_chic_disco"
    if candidate_norms & _UKG_BASS_ARTISTS:
        return "ukg_bass_bounce"
    if candidate_norms & _OLD_SCHOOL_HIPHOP_ARTISTS:
        return "old_school_hiphop"
    if candidate_norms & _MELODIC_RAP_ALT_ARTISTS:
        return "melodic_rap_alt"
    if candidate_norms & _US_HIPHOP_ARTISTS:
        return "us_hiphop_bouncy"
    if candidate_norms & _EDM_ARTISTS:
        return "edm_dance_party"
    if candidate_norms & _PES_PASSION_ARTISTS:
        return "pes_passion_groove"

    # Step 3: Keyword fallback (Lo-Fi/Sampling, F&F/Reggaeton, Country Crossover & Old School before generic EDM/US Hip-Hop)
    if _LOFI_JAZZ_SAMPLING_KW_RE.search(combined):
        return "lofi_jazz_sampling"
    if _FAST_FURIOUS_DRIVE_KW_RE.search(combined):
        return "fast_furious_drive"
    if _MODERN_COUNTRY_CROSSOVER_KW_RE.search(combined):
        return "modern_country_crossover"
    if _PARISIAN_CHIC_KW_RE.search(combined):
        return "parisian_chic_disco"
    if _UKG_BASS_KW_RE.search(combined):
        return "ukg_bass_bounce"
    if _OLD_SCHOOL_HIPHOP_KW_RE.search(combined):
        return "old_school_hiphop"
    if _MELODIC_RAP_ALT_KW_RE.search(combined):
        return "melodic_rap_alt"
    if _EDM_KW_RE.search(combined):
        return "edm_dance_party"
    if _US_HIPHOP_KW_RE.search(combined):
        return "us_hiphop_bouncy"
    return "pes_passion_groove"


def _extract_video_id(url: str) -> str | None:
    if not url:
        return None
    try:
        parsed = urlparse(url)
        qs = parse_qs(parsed.query)
        if qs.get("v"):
            return str(qs["v"][0]).strip()
        if "youtu.be" in parsed.netloc and parsed.path.strip("/"):
            return parsed.path.strip("/").split("/")[0]
    except ValueError:
        return None
    return None


def _parse_iso_timestamp(raw_time: Any) -> datetime | None:
    if not raw_time:
        return None
    text = str(raw_time).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _clean_channel_artist(channel_name: str) -> str:
    cleaned = _CHANNEL_CLEAN_RE.sub("", channel_name or "").strip(" -_|")
    # Convert CamelCase VEVO names like "AviciiOfficialVEVO" -> "Avicii"
    cleaned = re.sub(r"Official$", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def _clean_takeout_title(raw_title: str) -> str:
    title = _TAKEOUT_PREFIX_EN.sub("", raw_title or "")
    title = _TAKEOUT_SUFFIX_JP.sub("", title).strip()
    match = _JP_BRACKET_TITLE_RE.match(title)
    if match:
        title = match.group(1).strip()
    return title


def _is_google_ad_entry(entry: dict[str, Any]) -> bool:
    details = entry.get("details") or []
    for item in details:
        if isinstance(item, dict) and _AD_DETAIL_RE.search(str(item.get("name") or "")):
            return True
    return False


def _channel_matches_title_artist(channel_name: str, title_artist: str) -> bool:
    """Return True if channel name and 'Artist - Track' left-side artist match or contain each other."""
    if not channel_name or not title_artist:
        return False
    ch_norm = normalize_artist(_clean_channel_artist(channel_name)).replace(" ", "")
    ar_norm = normalize_artist(title_artist).replace(" ", "")
    if len(ch_norm) < 2 or len(ar_norm) < 2:
        return False
    return ch_norm == ar_norm or ar_norm in ch_norm or ch_norm in ar_norm


def _iter_json_array_objects(path: Path, chunk_size: int = 131_072) -> Iterator[Any]:
    """Stream items from a top-level JSON array in fixed chunks using index-based raw_decode."""
    decoder = json.JSONDecoder()
    buf = ""
    pos = 0
    eof = False
    started = False

    def _skip_ws() -> None:
        nonlocal pos
        n = len(buf)
        while pos < n and buf[pos] in " \t\r\n":
            pos += 1

    def _read_more(fh: Any) -> bool:
        nonlocal buf, pos, eof
        if pos > 0:
            buf = buf[pos:]
            pos = 0
        chunk = fh.read(chunk_size)
        if not chunk:
            eof = True
            return False
        buf += chunk
        return True

    with path.open("r", encoding="utf-8-sig") as fh:
        while True:
            while not started:
                _skip_ws()
                if pos < len(buf):
                    if buf[pos] != "[":
                        raise ValueError("Expected top-level JSON array")
                    pos += 1
                    started = True
                    break
                if not _read_more(fh):
                    raise ValueError("Empty JSON file")

            _skip_ws()
            while pos >= len(buf) and not eof:
                _read_more(fh)
                _skip_ws()

            if pos >= len(buf):
                raise ValueError("Unterminated JSON array")

            ch = buf[pos]
            if ch == "]":
                return
            if ch == ",":
                pos += 1
                continue

            while True:
                try:
                    obj, end_idx = decoder.raw_decode(buf, pos)
                    pos = end_idx
                    if pos >= chunk_size:
                        buf = buf[pos:]
                        pos = 0
                    yield obj
                    break
                except json.JSONDecodeError as exc:
                    if eof:
                        raise ValueError(f"Malformed JSON stream: {exc}") from exc
                    _read_more(fh)


def parse_takeout_watch_history(
    takeout_path: Path | str,
    warnings: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Extract music video watch entries (with video_id and played_at timestamp) from Google Takeout JSON."""
    path = Path(takeout_path)
    if not path.exists():
        return []

    records: list[dict[str, Any]] = []
    try:
        for entry in _iter_json_array_objects(path):
            if not isinstance(entry, dict):
                continue
            # [M6] Exclude sponsored/Google Ads watch entries
            if _is_google_ad_entry(entry):
                continue

            header = str(entry.get("header") or "")
            url = str(entry.get("titleUrl") or "")
            raw_title = str(entry.get("title") or "")
            title = _clean_takeout_title(raw_title)
            if not title or title.lower().startswith("https://"):
                continue

            subtitles = entry.get("subtitles") or []
            channel_name = ""
            if subtitles and isinstance(subtitles[0], dict):
                channel_name = str(subtitles[0].get("name") or "").strip()

            is_yt_music = header.lower() == "youtube music" or "music.youtube.com" in url.lower()
            if not is_yt_music and (_NON_MUSIC_TITLE_RE.search(title) or _NON_MUSIC_TITLE_RE.search(channel_name)):
                continue

            dash_artist = ""
            dash_track = ""
            if " - " in title:
                left, right = title.split(" - ", 1)
                if 1 <= len(left.strip()) <= 45 and right.strip():
                    dash_artist = left.strip()
                    dash_track = _clean_takeout_title(right.strip())

            has_music_channel = bool(channel_name and _MUSIC_CHANNEL_RE.search(channel_name))
            has_music_title = bool(_MUSIC_SIGNAL_TITLE_RE.search(title))
            has_artist_channel_match = bool(
                dash_artist
                and _channel_matches_title_artist(channel_name, dash_artist)
                and not _NON_MUSIC_CHANNEL_RE.search(channel_name)
                and len(title) <= 60
                and not _EPISODE_OR_NUMBERED_RE.search(title)
                and not _NON_MUSIC_TITLE_RE.search(title)
            )

            # [M6 / Bug #4 / Audit #2] Require music channel, music title signal, or hardened artist-channel match
            if not (is_yt_music or has_music_channel or has_music_title or has_artist_channel_match):
                continue

            # Extract artist and clean track title
            artist = ""
            track_title = title
            if dash_artist and not is_yt_music:
                artist = dash_artist
                track_title = dash_track
            if not artist and channel_name:
                artist = _clean_channel_artist(channel_name)
            if not artist:
                continue

            records.append(
                {
                    "artist": artist,
                    "title": track_title,
                    "video_id": _extract_video_id(url),
                    "played_at": str(entry.get("time") or ""),
                    "weight": 1.5 if is_yt_music else 1.0,
                    "source": "takeout_ytmusic" if is_yt_music else "takeout_youtube",
                }
            )
    except (OSError, ValueError) as exc:
        msg = f"Failed to parse Takeout JSON {path}: {exc}"
        logger.warning(msg)
        if warnings is not None:
            warnings.append(msg)
        return []

    return records


def parse_ytmusic_history_and_likes(
    yt_client: YTMusic,
    liked_limit: int = 100,
    warnings: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fetch history & liked songs via authenticated ytmusicapi client."""
    records: list[dict[str, Any]] = []
    now_iso = datetime.now(UTC).isoformat()

    try:
        history = yt_client.get_history() or []
        for item in history:
            artists = item.get("artists") or []
            artist = str(artists[0].get("name", "")).strip() if artists and isinstance(artists[0], dict) else ""
            title = str(item.get("title") or "").strip()
            if artist and title:
                records.append(
                    {
                        "artist": artist,
                        "title": title,
                        "video_id": item.get("videoId"),
                        "played_at": now_iso,
                        "weight": 1.5,
                        "source": "ytmusic_history",
                    }
                )
    except Exception as exc:  # noqa: BLE001
        msg = f"ytmusicapi get_history() failed (auth may be expired): {exc}"
        logger.warning(msg)
        if warnings is not None:
            warnings.append(msg)

    try:
        liked = yt_client.get_liked_songs(limit=liked_limit) or {}
        for item in liked.get("tracks") or []:
            artists = item.get("artists") or []
            artist = str(artists[0].get("name", "")).strip() if artists and isinstance(artists[0], dict) else ""
            title = str(item.get("title") or "").strip()
            if artist and title:
                records.append(
                    {
                        "artist": artist,
                        "title": title,
                        "video_id": item.get("videoId"),
                        "played_at": now_iso,
                        "weight": 3.0,  # Liked songs carry higher preference weight
                        "source": "ytmusic_liked",
                    }
                )
    except Exception as exc:  # noqa: BLE001
        msg = f"ytmusicapi get_liked_songs() failed (auth may be expired): {exc}"
        logger.warning(msg)
        if warnings is not None:
            warnings.append(msg)

    return records


def build_weighted_theory_stations(
    records: list[dict[str, Any]],
    *,
    profile_path: Path | str = DEFAULT_THEORY_PROFILE_PATH,
    reference_time: datetime | None = None,
    max_weighted_seeds_per_station: int = 12,
    max_known_items: int = 5000,
) -> tuple[list[StationConfig], dict[str, list[str]]]:
    """Classify weighted YouTube history into the 5 DNA stations and build known_video_ids/track_keys."""
    now = reference_time or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    stations = default_theory_stations(profile_path=profile_path)
    station_by_id = {s.station_id: s for s in stations}

    # Aggregate artist play counts, unique titles, most recent play age (days_ago), and top track per station
    artist_counts: dict[str, Counter[str]] = defaultdict(Counter)
    artist_min_days: dict[str, dict[str, float]] = defaultdict(dict)
    artist_priority_boost: dict[str, dict[str, float]] = defaultdict(dict)
    artist_display_name: dict[str, str] = {}
    artist_top_track: dict[str, Counter[str]] = defaultdict(Counter)
    artist_liked_bonus: Counter[str] = Counter()
    global_artist_plays: Counter[str] = Counter()
    global_artist_titles: dict[str, set[str]] = defaultdict(set)

    # Track frequency x recency weights for known_video_ids and known_track_keys
    vid_counts: Counter[str] = Counter()
    vid_min_days: dict[str, float] = {}
    key_counts: Counter[str] = Counter()
    key_min_days: dict[str, float] = {}

    for rec in records:
        artist = str(rec.get("artist") or "").strip()
        title = str(rec.get("title") or "").strip()
        if not artist:
            continue
        a_norm = normalize_artist(artist)
        if not a_norm:
            continue
        artist_display_name.setdefault(a_norm, artist)

        dt = _parse_iso_timestamp(rec.get("played_at") or rec.get("time"))
        days_ago = max(0.0, (now - dt).total_seconds() / 86400.0) if dt is not None else 30.0
        increment = 3 if rec.get("source") == "ytmusic_liked" else 1
        credit_tokens = list(dict.fromkeys([a_norm, *split_artist_credits(artist)]))
        for tok in credit_tokens:
            global_artist_plays[tok] += 1

        vid = str(rec.get("video_id") or "").strip()
        if vid:
            vid_counts[vid] += increment
            prev_vid_days = vid_min_days.get(vid)
            if prev_vid_days is None or days_ago < prev_vid_days:
                vid_min_days[vid] = days_ago

        if title:
            t_key = normalize_track_key(artist, title)
            key_counts[t_key] += increment
            prev_key_days = key_min_days.get(t_key)
            if prev_key_days is None or days_ago < prev_key_days:
                key_min_days[t_key] = days_ago
            artist_top_track[a_norm][title] += 1
            for tok in credit_tokens:
                global_artist_titles[tok].add(t_key)

        st_id = classify_entry_to_station(artist, title)
        if st_id not in station_by_id:
            st_id = stations[0].station_id

        # Liked tracks count as stronger play signal while preserving frequency x recency formula
        artist_counts[st_id][a_norm] += increment
        if st_id == "fast_furious_drive":
            boost = fast_furious_priority_multiplier(artist, title)
            prev_boost = artist_priority_boost[st_id].get(a_norm, 1.0)
            if boost > prev_boost:
                artist_priority_boost[st_id][a_norm] = boost
        elif st_id == "modern_country_crossover":
            boost = modern_country_priority_multiplier(artist, title)
            prev_boost = artist_priority_boost[st_id].get(a_norm, 1.0)
            if boost > prev_boost:
                artist_priority_boost[st_id][a_norm] = boost
        if rec.get("source") == "ytmusic_liked":
            artist_liked_bonus[a_norm] += 1

        prev_days = artist_min_days[st_id].get(a_norm)
        if prev_days is None or days_ago < prev_days:
            artist_min_days[st_id][a_norm] = days_ago

    # Compute raw weights via log1p(play_count) * exp(-days_ago / 120.0) and normalize 0.0-1.0 per station
    for st in stations:
        counts = artist_counts.get(st.station_id)
        if not counts:
            continue

        scored_entries: list[dict[str, Any]] = []
        for a_norm, play_count in counts.items():
            days_ago = artist_min_days[st.station_id].get(a_norm, 30.0)
            raw_w = compute_recency_frequency_weight(play_count, days_ago)
            if st.station_id == "fast_furious_drive":
                raw_w *= artist_priority_boost["fast_furious_drive"].get(a_norm, 1.0)
            elif st.station_id == "modern_country_crossover":
                raw_w *= artist_priority_boost["modern_country_crossover"].get(a_norm, 1.0)
            top_title = artist_top_track[a_norm].most_common(1)[0][0] if artist_top_track[a_norm] else ""
            scored_entries.append(
                {
                    "artist": artist_display_name[a_norm],
                    "top_title": top_title,
                    "play_count": int(play_count),
                    "days_ago": round(float(days_ago), 1),
                    "raw_weight": round(raw_w, 4),
                }
            )

        scored_entries.sort(key=lambda item: item["raw_weight"], reverse=True)
        top_entries = scored_entries[:max_weighted_seeds_per_station]
        max_raw = max((e["raw_weight"] for e in top_entries), default=1.0) or 1.0

        normalized_seeds: list[dict[str, Any]] = []
        for entry in top_entries:
            norm_w = round(float(entry["raw_weight"] / max_raw), 4)
            normalized_seeds.append(
                {
                    "artist": entry["artist"],
                    "top_title": entry["top_title"],
                    "play_count": entry["play_count"],
                    "days_ago": entry["days_ago"],
                    "weight": norm_w,
                }
            )

        st.weighted_seeds = normalized_seeds
        # Prepend high-weight history artists to seed_artists (deduplicated) so digging prioritizes them
        history_artists = [item["artist"] for item in normalized_seeds[:6]]
        if st.station_id == "modern_country_crossover":
            pure_edm_bare = {
                "avicii", "pitbull", "vigiland", "marshmello", "diplo",
                "post malone", "lil nas x", "bebe rexha", "nelly",
            }
            history_artists = [
                a for a in history_artists
                if (normalize_artist(a) not in pure_edm_bare)
                and (
                    split_artist_credits(a)[0] not in pure_edm_bare
                    if split_artist_credits(a)
                    else True
                )
            ]
        merged_artists = list(dict.fromkeys([*history_artists, *st.seed_artists]))
        st.seed_artists = merged_artists[:14]

    sorted_known_vids = sorted(
        vid_counts.keys(),
        key=lambda v: compute_recency_frequency_weight(vid_counts[v], vid_min_days.get(v, 30.0)),
        reverse=True,
    )
    sorted_known_keys = sorted(
        key_counts.keys(),
        key=lambda k: compute_recency_frequency_weight(key_counts[k], key_min_days.get(k, 30.0)),
        reverse=True,
    )
    known_familiar_artists = sorted(
        [
            a_norm
            for a_norm, plays in global_artist_plays.items()
            if plays >= 5 or len(global_artist_titles.get(a_norm, set())) >= 3
        ],
        key=lambda a: (global_artist_plays[a], len(global_artist_titles.get(a, set()))),
        reverse=True,
    )
    history_index = {
        "known_video_ids": sorted_known_vids[:max_known_items],
        "known_track_keys": sorted_known_keys[:max_known_items],
        "known_familiar_artists": known_familiar_artists[:500],
    }
    return stations, history_index


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "hidden_gems"


def _heuristic_tags_for_artist(artist: str) -> list[str]:
    """Offline fallback genre guesser when MusicBrainz lookups are disabled/unreachable."""
    low = artist.lower()
    if any(k in low for k in ("avicii", "kygo", "calvin", "zedd", "martin garrix", "alesso")):
        return ["melodic progressive house", "electronic", "dance"]
    if any(k in low for k in ("four tet", "bonobo", "caribou", "floating points", "bicep")):
        return ["folktronica", "indietronica", "downtempo"]
    if any(k in low for k in ("oberhofer", "shins", "phoebe", "vampire", "tame")):
        return ["indietronica", "indie pop", "dream pop"]
    return ["indietronica", "indie", "alternative"]


def build_stations_from_history(
    records: list[dict[str, Any]],
    num_stations: int = 3,
    tag_resolver: Callable[[str], list[str]] | None = None,
    max_artists_to_resolve: int = 18,
) -> list[StationConfig]:
    """Cluster top artists and frequent tags from history into 2-4 coherent radio stations (legacy helper)."""
    target_stations = max(2, min(4, int(num_stations)))
    artist_scores: Counter[str] = Counter()
    for rec in records:
        artist = str(rec.get("artist") or "").strip()
        weight = float(rec.get("weight", 1.0))
        if artist:
            artist_scores[artist] += weight

    if not artist_scores:
        return default_fallback_stations()[:target_stations]

    top_artists = [artist for artist, _ in artist_scores.most_common(max_artists_to_resolve)]
    resolver = tag_resolver or _heuristic_tags_for_artist

    artist_tags: dict[str, list[str]] = {}
    tag_scores: Counter[str] = Counter()
    tag_to_artists: dict[str, list[str]] = defaultdict(list)

    for artist in top_artists:
        raw_tags = resolver(artist) or []
        clean_tags = [
            t.strip().lower()
            for t in raw_tags
            if t and t.strip().lower() not in _GENERIC_TAGS
        ]
        if not clean_tags:
            clean_tags = _heuristic_tags_for_artist(artist)
        artist_tags[artist] = clean_tags[:5]
        for rank_idx, tag in enumerate(artist_tags[artist]):
            tag_scores[tag] += artist_scores[artist] / (1.0 + 0.25 * rank_idx)
            if artist not in tag_to_artists[tag]:
                tag_to_artists[tag].append(artist)

    stations: list[StationConfig] = []
    used_anchors: set[str] = set()
    used_artist_sets: list[set[str]] = []
    ranked_tags = [tag for tag, _ in tag_scores.most_common(30)]

    for anchor_tag in ranked_tags:
        if len(stations) >= target_stations:
            break
        if anchor_tag in used_anchors:
            continue
        candidate_artists = sorted(
            tag_to_artists[anchor_tag],
            key=lambda a: artist_scores[a],
            reverse=True,
        )[:4]
        if not candidate_artists:
            continue

        artist_set = set(candidate_artists)
        if any(artist_set == prev for prev in used_artist_sets):
            continue

        co_tags: Counter[str] = Counter({anchor_tag: 10.0})
        for artist in candidate_artists:
            for t in artist_tags.get(artist, []):
                co_tags[t] += 1.0
        seed_tags = [t for t, _ in co_tags.most_common(3)]

        used_anchors.add(anchor_tag)
        used_artist_sets.append(artist_set)
        station_slug = f"gem_{_slugify(anchor_tag)}"
        if any(s.station_id == station_slug for s in stations):
            station_slug = f"{station_slug}_{len(stations) + 1}"

        stations.append(
            StationConfig(
                station_id=station_slug,
                name=f"{anchor_tag.title()} Hidden Gems",
                seed_tags=seed_tags,
                seed_artists=candidate_artists,
                max_popularity_views=500_000,
                exploration_rate=round(0.9 + 0.15 * len(stations), 2),
            )
        )

    if len(stations) < 2:
        for fallback in default_fallback_stations():
            if len(stations) >= max(2, target_stations):
                break
            if not any(s.station_id == fallback.station_id for s in stations):
                stations.append(fallback)

    return stations[:4]


def _select_stations_for_count(all_stations: list[StationConfig], num_stations: int) -> list[StationConfig]:
    """Return all 12 canonical stations when num_stations>=12, or a history-prioritized subset."""
    n = max(2, min(len(all_stations), int(num_stations)))
    if n >= len(all_stations):
        return list(all_stations)
    priority_order = [
        "pes_passion_groove",
        "parisian_chic_disco",
        "edm_dance_party",
        "ukg_bass_bounce",
        "us_hiphop_bouncy",
        "old_school_hiphop",
        "lofi_jazz_sampling",
        "melodic_rap_alt",
        "japan_hiphop_street",
        "jpop_citypop_groove",
        "fast_furious_drive",
        "modern_country_crossover",
    ]
    rank_map = {sid: idx for idx, sid in enumerate(priority_order)}
    ordered = sorted(
        all_stations,
        key=lambda st: (0 if st.weighted_seeds else 1, rank_map.get(st.station_id, 99)),
    )
    return ordered[:n]


def generate_stations_yaml(
    output_path: Path | str = Path("config/stations.yaml"),
    browser_auth_path: Path | str = Path("config/browser.json"),
    takeout_path: Path | str = Path("data/watch-history.json"),
    num_stations: int = 12,
    offline: bool = False,
    profile_path: Path | str = DEFAULT_THEORY_PROFILE_PATH,
    reference_time: datetime | None = None,
    calibrate_db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Read available history sources, build weighted 12-station config, and optionally calibrate SQLite MIR profiles."""
    records: list[dict[str, Any]] = []
    sources_used: list[str] = []
    warnings: list[str] = []

    browser_path = Path(browser_auth_path)
    # Also auto-check data/browser.json and data/oauth.json if default config/browser.json is absent
    effective_auth: Path | None = browser_path if browser_path.exists() else None
    if effective_auth is None and str(browser_auth_path) == "config/browser.json":
        effective_auth = resolve_youtube_auth_file()

    if effective_auth is not None and effective_auth.exists():
        try:
            yt = YTMusic(str(effective_auth))
            yt_records = parse_ytmusic_history_and_likes(yt, warnings=warnings)
            if yt_records:
                records.extend(yt_records)
                sources_used.append(f"ytmusicapi:{effective_auth}")
            elif not warnings:
                warnings.append(
                    f"ytmusicapi auth {effective_auth} loaded but returned 0 history/liked tracks."
                )
        except Exception as exc:  # noqa: BLE001
            msg = f"Failed to load ytmusicapi browser auth {effective_auth} (expired or invalid): {exc}"
            logger.warning(msg)
            warnings.append(msg)

    takeout_file = Path(takeout_path)
    if takeout_file.exists():
        takeout_records = parse_takeout_watch_history(takeout_file, warnings=warnings)
        if takeout_records:
            records.extend(takeout_records)
            sources_used.append(f"takeout:{takeout_file}")

    fallback_used = not bool(records)
    all_stations, history_index = build_weighted_theory_stations(
        records,
        profile_path=profile_path,
        reference_time=reference_time,
    )

    # Optionally enrich unknown artists' tags via MusicBrainz when online and history is present
    if records and not offline:
        lb_client = ListenBrainzClient(timeout=6.0)
        try:
            for st in all_stations:
                for seed_item in st.weighted_seeds[:2]:
                    _, mb_tags = lb_client.lookup_artist(str(seed_item["artist"]))
                    for t in mb_tags[:2]:
                        if t not in _GENERIC_TAGS and t not in st.seed_tags:
                            st.seed_tags.append(t)
        finally:
            lb_client.close()

    stations = _select_stations_for_count(all_stations=all_stations, num_stations=num_stations)

    meta = {
        "generated_at": datetime.now(UTC).isoformat(),
        "sources_used": sources_used if sources_used else ["default_seed_fallback"],
        "records_imported": len(records),
        "fallback_used": fallback_used,
        "theory_profile": str(profile_path),
    }
    out = Path(output_path)
    has_history_idx = bool(
        history_index["known_video_ids"]
        or history_index["known_track_keys"]
        or history_index["known_familiar_artists"]
    )
    save_stations_yaml(
        out,
        stations,
        meta=meta,
        history_index=history_index if has_history_idx else None,
    )

    calibrated_stations = 0
    if calibrate_db_path is not None:
        from src.db import RadioDatabase
        from src.recommender.calibrate_profile import calibrate_all_stations

        cal_db = RadioDatabase(calibrate_db_path)
        cal_res = calibrate_all_stations(
            cal_db,
            stations=stations,
            takeout_records=records,
            allow_network=not offline,
            reference_time=reference_time,
        )
        calibrated_stations = len(cal_res.get("stations") or {})

    return {
        "output_path": str(out),
        "station_count": len(stations),
        "station_ids": [s.station_id for s in stations],
        "records_imported": len(records),
        "calibrated_stations": calibrated_stations,
        "known_video_ids_count": len(history_index["known_video_ids"]),
        "known_track_keys_count": len(history_index["known_track_keys"]),
        "sources_used": meta["sources_used"],
        "fallback_used": fallback_used,
        "warnings": warnings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Auto-generate config/stations.yaml from YouTube / YouTube Music history (12-station Theory DNA)."
    )
    parser.add_argument(
        "--output",
        default="config/stations.yaml",
        help="Destination YAML path (default: config/stations.yaml)",
    )
    parser.add_argument(
        "--browser-auth",
        default="config/browser.json",
        help="Path to ytmusicapi browser/oauth auth JSON (default: config/browser.json; also checks data/browser.json & data/oauth.json)",
    )
    parser.add_argument(
        "--takeout",
        default="data/watch-history.json",
        help="Path to Google Takeout watch-history.json (default: data/watch-history.json)",
    )
    parser.add_argument(
        "--stations",
        type=int,
        default=12,
        choices=[2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        help="Number of stations to generate (2-12, default: 12)",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip MusicBrainz tag lookups and use fast local heuristics",
    )
    args = parser.parse_args(argv)

    summary = generate_stations_yaml(
        output_path=args.output,
        browser_auth_path=args.browser_auth,
        takeout_path=args.takeout,
        num_stations=args.stations,
        offline=args.offline,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
