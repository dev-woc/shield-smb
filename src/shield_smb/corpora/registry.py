"""Static registry of anti-spoofing corpora.

Every field below is filled only from the facts gathered in the WAY-243 plan's
RESEARCH section (source URLs are kept alongside each value). Nothing here was
guessed: where a fact (an exact byte size, a checksum, a protocol format) was
not confirmed, the corresponding field is ``None`` and the gap is called out in
``docs/data-sources.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Checksum:
    algorithm: str
    value: str


@dataclass(frozen=True)
class Archive:
    """One downloadable file belonging to a corpus."""

    url: str
    filename: str
    # "audio": the large eval/train archive sample mode must stream, not download.
    # "keys": a small, separately-published metadata/protocol archive.
    kind: str
    size_bytes: int | None
    checksum: Checksum | None
    note: str | None = None


@dataclass(frozen=True)
class Licence:
    id: str
    url: str
    commercial_use: bool
    note: str | None = None


@dataclass(frozen=True)
class Corpus:
    corpus_id: str
    display_name: str
    version: str
    licence: Licence
    citation: str
    source_url: str
    archives: tuple[Archive, ...] = field(default_factory=tuple)
    notes: tuple[str, ...] = field(default_factory=tuple)


_EDINBURGH_README = (
    "https://datashare.ed.ac.uk/bitstreams/765597d6-633f-418a-96b0-39274a8d56c9/download"
)
_EDINBURGH_LICENCE_TEXT = (
    "https://datashare.ed.ac.uk/bitstreams/60c7de6d-37d3-45c1-b52e-9f18b0338e47/download"
)
_ODC_BY = Licence(
    id="ODC-By-1.0",
    url=_EDINBURGH_LICENCE_TEXT,
    commercial_use=True,
    note="Open Data Commons Attribution License 1.0; allows commercial use with attribution.",
)

ASVSPOOF2019_LA = Corpus(
    corpus_id="asvspoof2019_la",
    display_name="ASVspoof 2019 Logical Access (LA)",
    version="DOI 10.7488/ds/2555",
    licence=_ODC_BY,
    citation=("ASVspoof 2019 database, University of Edinburgh DataShare, DOI 10.7488/ds/2555."),
    source_url="https://datashare.ed.ac.uk/handle/10283/3336",
    archives=(
        Archive(
            url="https://datashare.ed.ac.uk/bitstreams/a9f87c35-f055-4015-80e2-2fdff0d46269/download",
            filename="LA.zip",
            kind="audio",
            size_bytes=None,
            checksum=None,
            note=(
                "No checksum published on the record page. README gives size as "
                "~7.12 GB (approximate, not an exact byte count)."
            ),
        ),
    ),
    notes=(
        "No checksums are published on the DataShare record page; downloaded size "
        "is checked against the server's Content-Length (or, on a resumed "
        "download, Content-Range) when it sends one -- recorded as the manifest's "
        "'server_size' field, which is null when it sends neither -- and the "
        "computed SHA-256 is recorded as 'unverified'.",
        "Protocol files live inside the archive at "
        "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.{train.trn,dev.trl,eval.trl}.txt "
        "per the AASIST reference scripts; lines have 5 space-separated fields "
        "(index 1 = utterance id, index 4 = label), audio at "
        "<split dir>/flac/<id>.flac.",
        "The meaning of LA protocol fields 0, 2 and 3 was not confirmed in RESEARCH.",
    ),
)

ASVSPOOF2019_PA = Corpus(
    corpus_id="asvspoof2019_pa",
    display_name="ASVspoof 2019 Physical Access (PA)",
    version="DOI 10.7488/ds/2555",
    licence=_ODC_BY,
    citation=("ASVspoof 2019 database, University of Edinburgh DataShare, DOI 10.7488/ds/2555."),
    source_url="https://datashare.ed.ac.uk/handle/10283/3336",
    archives=(
        Archive(
            url="https://datashare.ed.ac.uk/bitstreams/852ec9ad-fe51-48e7-93bd-5259b94e25d6/download",
            filename="PA.zip",
            kind="audio",
            size_bytes=None,
            checksum=None,
            note=(
                "No checksum published on the record page. README gives size as "
                "~16.45 GB (approximate, not an exact byte count)."
            ),
        ),
    ),
    notes=(
        "The PA protocol column format was not confirmed in RESEARCH (only the LA "
        "format was). PA is therefore download/extract-only: shield_smb.corpora."
        "protocols has no PA parser, and fetch records metadata.csv as empty for PA "
        "rather than guessing a column layout.",
    ),
)

_ZENODO_2021_LICENCE_NOTE = (
    "Zenodo record metadata lists licence id 'odc-by' (ODC Attribution 1.0)."
)

_LA_2021_LICENCE = Licence(
    id="ODC-By-1.0",
    url="https://zenodo.org/api/records/4837263",
    commercial_use=True,
    note=_ZENODO_2021_LICENCE_NOTE,
)

ASVSPOOF2021_LA = Corpus(
    corpus_id="asvspoof2021_la",
    display_name="ASVspoof 2021 Logical Access (LA)",
    version="DOI 10.5281/zenodo.4837263",
    licence=_LA_2021_LICENCE,
    citation=("ASVspoof 2021 database (LA), Zenodo record 4837263, DOI 10.5281/zenodo.4837263."),
    source_url="https://zenodo.org/api/records/4837263",
    archives=(
        Archive(
            url="https://zenodo.org/api/records/4837263/files/ASVspoof2021_LA_eval.tar.gz/content",
            filename="ASVspoof2021_LA_eval.tar.gz",
            kind="audio",
            size_bytes=7763666128,
            checksum=Checksum("md5", "2abee34d8b0b91159555fc4f016e4562"),
        ),
        Archive(
            url="https://www.asvspoof.org/asvspoof2021/LA-keys-full.tar.gz",
            filename="LA-keys-full.tar.gz",
            kind="keys",
            size_bytes=None,
            checksum=None,
            note="No size or checksum published for the keys archive.",
        ),
    ),
    notes=(
        "No separate licence was found for the ASVspoof 2021 keys archives "
        "(hosted on asvspoof.org rather than Zenodo); they are assumed to carry "
        "the same ODC-By terms as the corpus they key, but this was not confirmed.",
        "Metadata file is keys/LA/CM/trial_metadata.txt inside the keys archive: "
        "8 columns -- speaker, trial, codec, transmission, attack, key, trim, "
        "subset. Codecs: none, alaw, pstn, g722, ulaw, gsm, opus. Keys: bonafide, "
        "spoof. Subsets: eval, progress, hidden.",
    ),
)

_PA_2021_LICENCE = Licence(
    id="ODC-By-1.0",
    url="https://zenodo.org/api/records/4834716",
    commercial_use=True,
    note=_ZENODO_2021_LICENCE_NOTE,
)

_PA_2021_PARTS = (
    ("ASVspoof2021_PA_eval_part00.tar.gz", 7060849202, "78bd4f9178b7508f2f5b78ecc5567335"),
    ("ASVspoof2021_PA_eval_part01.tar.gz", 7076100062, "8b6e8c68cfea31cbb4bc86c943b9ac68"),
    ("ASVspoof2021_PA_eval_part02.tar.gz", 7080406227, "d146e462b932905d13c9b3d5c82d960d"),
    ("ASVspoof2021_PA_eval_part03.tar.gz", 7080366778, "d9602472355b62fb2841a571c789d0e2"),
    ("ASVspoof2021_PA_eval_part04.tar.gz", 7067739398, "194b5a903edca4eb1696d476644b4410"),
    ("ASVspoof2021_PA_eval_part05.tar.gz", 5925710647, "01b1a1986bd0a33cb9e659c44c1afeef"),
    ("ASVspoof2021_PA_eval_part06.tar.gz", 4151149434, "59c33780f525e3b324cd0f8a4ecf08cb"),
)

ASVSPOOF2021_PA = Corpus(
    corpus_id="asvspoof2021_pa",
    display_name="ASVspoof 2021 Physical Access (PA)",
    version="DOI 10.5281/zenodo.4834716",
    licence=_PA_2021_LICENCE,
    citation=("ASVspoof 2021 database (PA), Zenodo record 4834716, DOI 10.5281/zenodo.4834716."),
    source_url="https://zenodo.org/api/records/4834716",
    archives=(
        tuple(
            Archive(
                url=f"https://zenodo.org/api/records/4834716/files/{name}/content",
                filename=name,
                kind="audio",
                size_bytes=size,
                checksum=Checksum("md5", md5),
            )
            for name, size, md5 in _PA_2021_PARTS
        )
        + (
            Archive(
                url="https://www.asvspoof.org/asvspoof2021/PA-keys-full.tar.gz",
                filename="PA-keys-full.tar.gz",
                kind="keys",
                size_bytes=None,
                checksum=None,
                note="No size or checksum published for the keys archive.",
            ),
        )
    ),
    notes=(
        "No separate licence was found for the ASVspoof 2021 keys archives; "
        "assumed to carry the same ODC-By terms as the corpus, not confirmed.",
        "PA metadata column layout: speaker is column 1, trial is column 2, and "
        "key/trim/subset are columns 10-12 of CM/trial_metadata.txt (exact path "
        "inside the keys archive was not confirmed; located by filename suffix).",
        "Split across 7 parts; sample mode only streams part00.",
    ),
)

_DF_2021_LICENCE = Licence(
    id="ODbL-1.0",
    url="https://zenodo.org/records/4835108",
    commercial_use=True,
    note=(
        "Licence conflict in RESEARCH: the Zenodo record lists 'ODbL-1.0' "
        "(Open Database License, share-alike) while the challenge site "
        "(https://www.asvspoof.org/index2021.html) states ODC Attribution for "
        "all three 2021 tracks. Per plan instruction, the stricter ODbL terms "
        "(attribution + share-alike on any published derivative database) are "
        "followed until this is clarified by a human."
    ),
)

_DF_2021_PARTS = (
    ("ASVspoof2021_DF_eval_part00.tar.gz", 8637050238, "4f2cbae07cf3ede2a1dde3b8d2ee55ea"),
    ("ASVspoof2021_DF_eval_part01.tar.gz", 8624944890, "1578c89ab433c2b60b1dce93bdf8fbec"),
    ("ASVspoof2021_DF_eval_part02.tar.gz", 8616337195, "5497a35f0126e94a1d7a7d26db57b4f7"),
    ("ASVspoof2021_DF_eval_part03.tar.gz", 8656151261, "42b7512ba2943e98a32a53c9608cf83c"),
)

ASVSPOOF2021_DF = Corpus(
    corpus_id="asvspoof2021_df",
    display_name="ASVspoof 2021 Deepfake (DF)",
    version="DOI 10.5281/zenodo.4835108",
    licence=_DF_2021_LICENCE,
    citation=("ASVspoof 2021 database (DF), Zenodo record 4835108, DOI 10.5281/zenodo.4835108."),
    source_url="https://zenodo.org/records/4835108",
    archives=(
        tuple(
            Archive(
                url=f"https://zenodo.org/api/records/4835108/files/{name}/content",
                filename=name,
                kind="audio",
                size_bytes=size,
                checksum=Checksum("md5", md5),
            )
            for name, size, md5 in _DF_2021_PARTS
        )
        + (
            Archive(
                url="https://www.asvspoof.org/asvspoof2021/DF-keys-full.tar.gz",
                filename="DF-keys-full.tar.gz",
                kind="keys",
                size_bytes=None,
                checksum=None,
                note="No size or checksum published for the keys archive.",
            ),
        )
    ),
    notes=(
        "No separate licence was found for the ASVspoof 2021 keys archives; "
        "assumed to carry the same terms as the corpus, not confirmed.",
        "DF metadata column layout (CM/trial_metadata.txt, path inside the keys "
        "archive located by filename suffix): 13 columns -- speaker, trial, "
        "compression, source, attack, key, trim, subset, vocoder, then four "
        "unexplained columns. Clean/uncompressed value is 'nocodec'.",
        "Split across 4 parts; sample mode only streams part00.",
    ),
)

IN_THE_WILD = Corpus(
    corpus_id="in_the_wild",
    display_name="In-the-Wild",
    version="Hugging Face revision 848bdd3a2b6e254ff79ab774c867f202cc6a318f",
    licence=Licence(
        id="CC-BY-NC-4.0",
        url="https://deepfake-total.com/in_the_wild",
        commercial_use=False,
        note=(
            "Project page states CC BY-NC 4.0 ('no commercial use'). Older copies/"
            "pages attributed Apache-2.0 or CC BY-SA 4.0 to this dataset; the "
            "current official licence (CC BY-NC 4.0) is used here. HUMAN DECISION "
            "NEEDED: the non-commercial term may conflict with an SBIR or "
            "commercial product -- keep this corpus separable from the others."
        ),
    ),
    citation=(
        'Mueller, N. M., et al. "Does Audio Deepfake Detection Generalize?" Interspeech 2022.'
    ),
    source_url="https://deepfake-total.com/in_the_wild",
    archives=(
        Archive(
            url=(
                "https://huggingface.co/datasets/mueller91/In-The-Wild/resolve/"
                "848bdd3a2b6e254ff79ab774c867f202cc6a318f/release_in_the_wild.zip"
            ),
            filename="release_in_the_wild.zip",
            kind="audio",
            size_bytes=8161489023,
            checksum=Checksum(
                "sha256",
                "46665f30a6758b45642c659c7e0e80da2ba3d121b064716824a56a010ddf9e1a",
            ),
        ),
    ),
    notes=(
        "58 speakers, 20.8 h bona fide / 17.2 h spoofed audio per the project page.",
        "Metadata file release_in_the_wild/meta.csv has columns file, speaker, "
        "label (third-party sources only -- confirmed from the real archive at "
        "fetch time). Labels observed as 'bona-fide' and 'spoof'; 'bona-fide' is "
        "normalised to 'bonafide'.",
        "Pinned to revision 848bdd3a2b6e254ff79ab774c867f202cc6a318f instead of "
        "'main' per the Hugging Face API blob listing.",
    ),
)

CORPORA: dict[str, Corpus] = {
    c.corpus_id: c
    for c in (
        ASVSPOOF2019_LA,
        ASVSPOOF2019_PA,
        ASVSPOOF2021_LA,
        ASVSPOOF2021_DF,
        ASVSPOOF2021_PA,
        IN_THE_WILD,
    )
}


def get(corpus_id: str) -> Corpus:
    try:
        return CORPORA[corpus_id]
    except KeyError:
        raise KeyError(f"Unknown corpus id {corpus_id!r}. Known ids: {sorted(CORPORA)}") from None
