# Data sources

Corpora, licences and the ingestion/telephone-band degradation pipeline for
shield-smb (WAY-243). Every fact below is sourced from the URL next to it, or
from the "Verified run" section, which records what this repo's own tooling
actually measured. Nothing here is invented or assumed.

## Corpora and licences

| Corpus id | Display name | Licence | Commercial use | Source |
|---|---|---|---|---|
| `asvspoof2019_la` | ASVspoof 2019 LA | ODC-By 1.0 | yes (with attribution) | [DataShare record](https://datashare.ed.ac.uk/handle/10283/3336), DOI `10.7488/ds/2555` |
| `asvspoof2019_pa` | ASVspoof 2019 PA | ODC-By 1.0 | yes (with attribution) | same as above |
| `asvspoof2021_la` | ASVspoof 2021 LA | ODC-By 1.0 (`odc-by` per Zenodo metadata) | yes | [Zenodo 4837263](https://zenodo.org/api/records/4837263), DOI `10.5281/zenodo.4837263` |
| `asvspoof2021_pa` | ASVspoof 2021 PA | ODC-By 1.0 (`odc-by` per Zenodo metadata) | yes | [Zenodo 4834716](https://zenodo.org/api/records/4834716), DOI `10.5281/zenodo.4834716` |
| `asvspoof2021_df` | ASVspoof 2021 DF | **ODbL 1.0** (see conflict below) | yes, with share-alike | [Zenodo 4835108](https://zenodo.org/records/4835108), DOI `10.5281/zenodo.4835108` |
| `in_the_wild` | In-the-Wild | **CC BY-NC 4.0 — no commercial use** | **no** | [project page](https://deepfake-total.com/in_the_wild) |

Run `python -m shield_smb.corpora list` for the machine-readable version of
this table (also prints each licence's note/caveat and the citation string).

### Licence issues carried over from RESEARCH

- **ASVspoof 2021 DF licence conflict.** The Zenodo record lists `ODbL-1.0`
  (Open Database License — share-alike) while the challenge site
  ([asvspoof.org/index2021.html](https://www.asvspoof.org/index2021.html))
  states ODC Attribution for all three 2021 tracks. This repo follows the
  **stricter** ODbL terms (attribution + share-alike on any published
  derivative database) until a human resolves the conflict. See
  `registry.ASVSPOOF2021_DF.licence.note`.
- **In-the-Wild is non-commercial (CC BY-NC 4.0).** The project page states
  "no commercial use." Some third-party copies/older pages attributed
  Apache-2.0 or CC BY-SA 4.0 to this dataset instead; this repo uses the
  current official licence (CC BY-NC 4.0) from the project page. **Human
  decision needed:** this non-commercial term may conflict with an SBIR or
  commercial product. `registry.IN_THE_WILD.licence.commercial_use` is
  hard-set to `False` and this corpus is kept separable (its own corpus id,
  its own licence block, never merged into a shared pool) from the other five
  corpora, which do permit commercial use.
- **No separate licence was found for the ASVspoof 2021 keys archives**
  (`{LA,DF,PA}-keys-full.tar.gz`, hosted on asvspoof.org rather than Zenodo).
  They are assumed to carry the same terms as the corpus they key, but this
  was not confirmed in RESEARCH.
- **ASVspoof 2019 PA has no confirmed protocol format.** Only the LA
  protocol's column layout was confirmed (AASIST reference scripts); PA's
  was not. `shield_smb.corpora.protocols` therefore has no PA-2019 parser —
  2019 PA is download/extract-only; `fetch` will record all its rows as
  metadata-less (empty label) if run against it.
- **ASVspoof 2019 LA protocol fields 0, 2 and 3 are unconfirmed.** Only field
  1 (utterance id) and field 4 (label) were confirmed. The parser leaves
  `speaker` and `attack` empty for this corpus rather than guessing which raw
  field means what. The protocol has no confirmed codec column either, so
  `codec` is also left empty — `telephony_cli` treats every 2019 LA row as
  codec-status-unknown (still processed, with a warning) rather than
  assuming it's clean.
- **ASVspoof 2021 PA metadata columns 3-9 are unconfirmed**; only speaker
  (col 1), trial (col 2) and key/trim/subset (cols 10-12) were confirmed. The
  parser leaves `attack` and `codec` empty for PA.

## Layout

```
<root>/raw/<corpus_id>/_archives/      full downloads (resumable .part files)
<root>/raw/<corpus_id>/extracted/      original archive tree, safely extracted
<root>/raw/<corpus_id>/metadata.csv    utt_id, path, label, speaker, split, attack, codec, source_corpus
<root>/raw/<corpus_id>/manifest.json   source URL, licence, mode, UTC time, per-file sha256/bytes/sample_rate/duration, per-archive server_size
<root>/telephone/<codec>/<corpus_id>/  degraded 8 kHz PCM_16 WAVs + manifest.json
```

`<root>` defaults to `$SHIELD_SMB_DATA_DIR`, falling back to `./data`
(gitignored at any depth, along with `*.wav`/`*.flac`, so none of this is ever
committed — see `tests/test_no_dataset_content.py`).

A clip whose audio file has no matching metadata row still gets a row, with
an empty `label` (never a guessed one); `fetch` prints how many such rows
there were.

## Commands

```
python -m shield_smb.corpora list
python -m shield_smb.corpora fetch <corpus_id> [--sample N] [--root PATH] --accept-license

python -m shield_smb.telephony_cli --input DIR --output DIR \
    --codec {none,g711_ulaw,g711_alaw,gsm_fr,all} [--allow-precoded]
```

`fetch` without `--accept-license` prints the licence and exits non-zero
**before making any network request** — verified by
`tests/test_corpora.py::test_fetch_without_accept_license_exits_nonzero_and_touches_no_network`,
which monkeypatches `urllib.request.urlopen` to raise if it is ever called.

`--sample N` never downloads a multi-GB archive: `.tar.gz` archives are read
as a forward-only gzip stream and the connection is closed as soon as N
*decodable* audio members have been collected; `.zip` archives are sampled
through a small HTTP-Range-backed file object handed to `zipfile.ZipFile`, so
only the central directory, the metadata file and N audio members are ever
transferred (`tests/test_corpora.py` asserts the bytes transferred are less
than the full archive size).

`telephony_cli --input` is expected to point at
`<root>/raw/<corpus_id>/extracted` — it infers `<corpus_id>` from the input
directory's parent name and, when `<root>/raw/<corpus_id>/metadata.csv`
exists, uses its listed paths as the authoritative file list (rather than
walking the whole extracted tree) and applies the precoded-trial filter
below.

### Download integrity: size checks, resume and `.part`

`download_full` streams into a `<filename>.part` file and only renames it
into place once it has passed every check below. A short/incomplete
transfer keeps `.part` so it can be resumed; a size or checksum mismatch
that indicates the wrong or a corrupt file (too many bytes, or a checksum
that doesn't match) discards it instead:

- The number of bytes actually received for the current HTTP request is
  checked against that response's `Content-Length` — on a 206 this is the
  partial chunk's length, not the whole file — because
  `http.client.HTTPResponse.read()` can hit a closed connection and return
  early without raising. A short read raises `IncompleteDownloadError` (a
  `ValueError` subclass) and keeps `.part` so a later call can resume it;
  `http.client.IncompleteRead` is converted to the same error.
- On a 206, the start offset in `Content-Range` must equal the resume
  position, checked before anything is written; a mismatch raises and
  leaves `.part` untouched. The response's declared total (from
  `Content-Range`, or from `Content-Length` on a 200) is recorded as
  `server_size` in the manifest (`null` if the server sent neither), and
  the final `.part` size is checked against it once the read completes.
- A 416 (Range Not Satisfiable) answering a resume request is handled
  explicitly: if the server's reported total equals what `.part` already
  has, the file is verified and finalised without re-reading it; if the
  total is smaller, `.part` is stale and is discarded so the download
  restarts once.
- Against the registry's `expected_size`, a final size that's too small
  also keeps `.part` (the transfer may simply have been cut short), while
  one that's too large, or a checksum mismatch, discards it.

### Precoded trials (ASVspoof 2021 LA/DF)

ASVspoof 2021 LA and DF eval sets already contain codec-processed trials
(metadata.csv's `codec` column: `none` for LA, `nocodec` for DF, means
clean). By default `telephony_cli` only degrades clean rows, to avoid
double-coding an already-coded trial; pass `--allow-precoded` to include the
rest anyway. Rows with unknown codec status — no metadata entry for a path
(including when there's no metadata.csv at all), a blank codec value, or a
corpus with no known clean codec value to compare against — are still
processed, with a "codec status unknown" warning printed to stderr once per
file (the filter runs once before the per-codec loop, so `--codec all`
doesn't repeat it four times).

Each codec's `manifest.json` additionally records `skipped_undecodable` (a
list of `{source_path, source_sha256, error}` for files that failed to
decode or that `degrade` rejected as empty/non-finite — these don't stop the
batch), plus `skipped_undecodable_count`, `skipped_precoded_count` and
`unknown_codec_status_count`; the same counts are echoed in the final
per-codec summary line. `telephony_cli` exits 1 if no audio files were found
at all, or if a requested codec ended up processing zero files while having
undecodable ones; it exits 0 otherwise — a manifest is always written, even
on exit 1. A write failure (`sf.write`) or an unsupported codec
(`RuntimeError` from `shield_smb.telephony.degrade`) is not caught and still
aborts the run.

## Telephone-band degradation

`shield_smb.telephony.degrade(audio, sample_rate, codec)`: validate -> downmix
to mono -> anti-aliased `scipy.signal.resample_poly` to 8 kHz -> 300-3400 Hz
Butterworth band-pass (`sosfiltfilt`, per [ITU-T G.712](https://www.itu.int/rec/dologin_pub.asp?lang=s&id=T-REC-G.712-199611-S%21%21PDF-E&type=items))
-> clip to [-1, 1] -> optional codec round trip.

Codecs (`none`, `g711_ulaw`, `g711_alaw`, `gsm_fr`) are real codecs, encoded
and decoded through an in-memory `soundfile` WAV with libsndfile subtypes
`ULAW`, `ALAW` and `GSM610` (confirmed present via `sf.check_format` in this
environment's libsndfile — version 1.2.2; see the FLAC decoder caveat below).
GSM 06.10 works in 160-sample blocks, so the decoded signal is trimmed/padded
back to the input length.

**Not simulated:** packet loss, jitter/reordering, AMR, or Opus. These matter
for real VoIP calls but are out of scope for this module, which only covers
the codecs libsndfile can round-trip in-process.

## Verified run

Command, date and environment:

```
uv run python -m shield_smb.corpora fetch asvspoof2021_la --sample 20 --root data/way243-rework1 --accept-license
uv run python -m shield_smb.corpora fetch in_the_wild --sample 20 --root data/way243-rework1 --accept-license
uv run python -m shield_smb.telephony_cli --input data/way243-rework1/raw/asvspoof2021_la/extracted \
    --output data/way243-rework1/telephone --codec all --allow-precoded
uv run python -m shield_smb.telephony_cli --input data/way243-rework1/raw/in_the_wild/extracted \
    --output data/way243-rework1/telephone --codec all
```

Run 2026-12-22, from this worktree (WAY-243 rework 1, PR #2), against the
real internet (no mocking; outbound network access was available in this
environment), into a fresh `data/way243-rework1` root that did not exist
beforehand. libsndfile 1.2.2, Python 3.12.16, numpy 2.5.5, scipy 1.18.1,
soundfile 0.14.0. Every number below is read directly from the generated
`manifest.json`/`metadata.csv` files and the files on disk, not carried over
from the previous run or from this plan.

### asvspoof2021_la — **sampled**

- Keys archive `LA-keys-full.tar.gz` downloaded in full (no published
  size/checksum, so `expected_size`/`checksum` are both `None`): 21,235,082
  bytes, `server_size` 21,235,082 (the server did send a Content-Length, so
  the download was still checked against it), SHA-256
  `e6eb0889404dc27d568a5a65fd7aeb9cf0538784664f0c3f2996eb9b1ea242b4`
  (recorded as `unverified` since no reference checksum exists to check it
  against).
- Audio archive `ASVspoof2021_LA_eval.tar.gz` (7,763,666,128 bytes, not
  downloaded in full): sample mode streamed it forward-only and stopped once
  20 decodable FLAC members were collected.
- **FLAC decode issue reproduced again:** of the 36 FLAC members scanned to
  reach 20 good ones, 16 (44%) failed to decode under this environment's
  libsndfile 1.2.2 embedded FLAC decoder, despite passing header inspection
  (`soundfile.info` succeeds; only the full decode fails) — the same 16
  member names as the previous verified run. This is an observation from
  that earlier run, not re-checked here: it reported these files as
  byte-identical across two independent re-fetches from Zenodo, which this
  run did not repeat. `shield_smb.corpora.download.is_decodable_audio` still
  verifies a full decode during sampling (not just header parsing) and keeps
  scanning past bad members rather than counting them toward N; the skipped
  member names are recorded in `manifest.json["notes"]`.
- Result: **20/20 decodable** FLAC files, 760,363 bytes total, all 16,000 Hz
  mono, durations 1.07-4.09 s, `metadata.csv` with 20 rows (0 missing-label).
  Label counts: 16 `spoof`, 4 `bonafide`. Codec counts in the sample: `pstn`
  6, `g722` 4, `opus` 3, `none` 3, `alaw` 2, `ulaw` 1, `gsm` 1 (matches
  RESEARCH's confirmed codec list for the LA CM protocol).
- Metadata note: the keys archive contains **two** files ending in
  `trial_metadata.txt` — `keys/LA/ASV/trial_metadata.txt` (speaker-
  verification trials, keys `target`/`nontarget`/`spoof`) and
  `keys/LA/CM/trial_metadata.txt` (countermeasure trials, keys
  `bonafide`/`spoof`, matching RESEARCH's documented 8-column layout exactly,
  including the real example row). The parser locates the **CM** file
  specifically (suffix `/CM/trial_metadata.txt`), not just any
  `trial_metadata.txt`, to avoid silently parsing the wrong file.
- Observed tree (`data/way243-rework1/raw/asvspoof2021_la/`):
  ```
  _archives/LA-keys-full.tar.gz
  extracted/ASVspoof2021_LA_eval/flac/LA_E_*.flac   (20 files)
  extracted/keys/LA/{ASV,CM}/trial_metadata.txt, README.txt, *-eval.npy, *-hidden.npy, *-prog.npy
  metadata.csv
  manifest.json
  ```

### in_the_wild — **sampled**

- Zip archive `release_in_the_wild.zip` (8,161,489,023 bytes, not downloaded
  in full): sample mode fetched only the central directory, `meta.csv`, and
  20 audio members via HTTP Range requests. **8,484,374 bytes transferred**
  (0.10% of the full archive), confirming sample mode does not fetch the
  whole zip.
- Result: 20/20 decodable WAV files, 5,395,836 bytes total, all 16,000 Hz
  mono, durations 0.88-9.65 s, `metadata.csv` with 20 rows (0 missing-label).
  Label counts: 15 `bonafide`, 5 `spoof`. `codec` is empty for all 20 rows
  (In-the-Wild's metadata has no codec column; `telephony_cli` treats every
  row as codec-status-unknown).
- Speakers in this sample: Donald Trump x3, Bill Clinton x2, Barack Obama
  x2, Alec Guinness x2, Dwight Eisenhower, Richard Nixon, Christopher
  Hitchens, Ayn Rand, Martin Luther King, Mitch Hedberg, Alan Watts, Malcolm
  X, Alexandria Ocasio-Cortez, Mr. Rogers, Nelson Mandela — this dataset
  splices real public-figure audio; see its licence note on consent/
  commercial-use above.
- Observed tree (`data/way243-rework1/raw/in_the_wild/`):
  ```
  extracted/release_in_the_wild/{2210,3103,4054,4539,6418,6602,7727,9221,
      11670,15101,15945,16153,16734,18601,22782,23183,24363,26738,30272,30280}.wav
  extracted/release_in_the_wild/meta.csv
  metadata.csv
  manifest.json
  ```

### Telephone-band degradation of the above

`telephony_cli --codec all` on both corpora produced, for each of
`none`/`g711_ulaw`/`g711_alaw`/`gsm_fr`: 20 files for `asvspoof2021_la` (run
with `--allow-precoded`, since the 20 sampled rows include `pstn`, `g722`,
`alaw`, `opus`, `ulaw` and `gsm` precoded trials alongside clean `none`
ones — each logged once to stderr, not once per codec) and 20 files for
`in_the_wild` (no precoded-trial filter applies, but every row triggers the
"codec status unknown" warning since In-the-Wild has no codec column).
Every one of the 8 manifests reports `skipped_undecodable_count: 0` and
`skipped_precoded_count: 0`; `unknown_codec_status_count` is 0 for the four
`asvspoof2021_la` manifests and 20 for the four `in_the_wild` manifests.
Total: **160 WAV files** (sum of `processed` across all 8 manifests) + 8
`manifest.json` files under `data/way243-rework1/telephone/<codec>/<corpus_id>/`.
Every output file is 8000 Hz, mono, PCM_16 (checked on every file, not just
a sample).

### What was sampled vs. what is only supported

**Sampled and verified by this run:** `asvspoof2021_la` (tar.gz sample path,
LA CM metadata parsing, telephone degradation, all 4 codecs) and
`in_the_wild` (zip sample path, meta.csv parsing, telephone degradation, all
4 codecs).

**Supported but not run** (registry entries, parsers and/or download paths
exist and are unit-tested against synthetic archives, but no real network
fetch was attempted in this session): `asvspoof2019_la` (zip sample path +
LA-2019 protocol parser), `asvspoof2019_pa` (download-only, no parser),
`asvspoof2021_df` and `asvspoof2021_pa` (multi-part tar.gz archives; DF/PA
metadata parsers exist per RESEARCH's column layout but were not exercised
against the real keys archives).

## Limitations

- `shield_smb.telephony` does not simulate packet loss, jitter, AMR or Opus.
- Full-corpus checksums are MD5 for the 2021 archives (as published) and
  unverified SHA-256 for anything with no published checksum (2019 archives,
  all `*-keys-full.tar.gz` files, the In-the-Wild zip has a published
  SHA-256 and is verified).
- ASVspoof 2019 PA and the exact meaning of several 2019/2021-PA protocol
  columns are unconfirmed in RESEARCH; see "Licence issues" above.
- A non-trivial fraction of real ASVspoof 2021 FLAC files fail to decode
  under this environment's libsndfile 1.2.2; `fetch --sample` now verifies
  decodability (not just header-readability) before counting a file toward
  N, but a **full** (non-sample) fetch of these corpora would still contain
  some genuinely undecodable files under this libsndfile version. Unlike
  `fetch --sample`, a full fetch doesn't filter these out at extraction
  time — but `telephony_cli` now skips and records any file it can't decode
  itself (`skipped_undecodable` in each codec's `manifest.json`, with the
  path, source SHA-256 and error message), printing the path and reason to
  stderr and continuing with the rest of the batch rather than aborting.

## Baseline + eval (WAY-244)

A baseline synthetic-speech countermeasure (`shield_smb.detector.LfccGmmDetector`,
an LFCC-GMM adapted from the ASVspoof 2021 LA reference baseline -- see
module docstrings in `shield_smb.features`, `shield_smb.detector` and
`shield_smb.metrics` for the exact sources ported) and an EER evaluation
harness (`shield_smb.eval_cli`) live alongside the ingestion/degradation
pipeline above. **The EER numbers themselves are never restated here or in
any other doc** -- they live only in `results/way244/results.json` and
`results/way244/results.md`, generated by the commands below and committed
as-is; `results/way244/scores.csv` has the per-clip scores a test recomputes
EER from, and `tests/test_results_reproducibility.py` checks that
recomputation matches `results.json` to within `1e-9` (it skips if
`results/way244/` is absent).

### Commands

```
uv run python -m shield_smb.corpora fetch asvspoof2021_la --sample 2000 --root data/way244 --accept-license
uv run python -m shield_smb.corpora fetch in_the_wild --sample 500 --root data/way244 --accept-license

uv run python -m shield_smb.telephony_cli --input data/way244/raw/asvspoof2021_la/extracted \
    --output data/way244/telephone --codec all --allow-precoded
uv run python -m shield_smb.telephony_cli --input data/way244/raw/in_the_wild/extracted \
    --output data/way244/telephone --codec all

uv run python -m shield_smb.eval_cli --root data/way244 --out results/way244
```

`eval_cli` trains only on a deterministic speaker-disjoint split of the
ASVspoof 2021 LA sample's own speakers (`shield_smb.eval_dataset.speaker_disjoint_split`,
`test_fraction=0.3`, hashed on `(seed, speaker)`), pooled across all four
telephony codecs (`none`, `g711_ulaw`, `g711_alaw`, `gsm_fr`). It scores the
held-out LA speakers plus every In-the-Wild clip as a separate, out-of-domain
comparison; In-the-Wild is never used for training.

### How this differs from the official ASVspoof 2021 LFCC-GMM baseline

- **8 kHz input.** The official baseline runs on the original 16 kHz
  ASVspoof audio; this one runs on this repo's 8 kHz telephone-band-degraded
  output (see "Telephone-band degradation" above), so the LFCC extractor's
  `nfft` is halved (512 instead of 1024) to keep the same Hz-per-bin.
- **Trained on 2021 LA eval-set speakers, not the 2019 LA train set.** The
  official baseline trains on ASVspoof2019 LA's dedicated training partition
  (25,380 trials). This repo has no 2019 LA sample; 2021 LA ships only an
  eval set, so "training" here means a speaker-disjoint split carved out of
  that same 2021 LA sample (see `eval_dataset.speaker_disjoint_split`) --
  train and test speakers never overlap, but both come from the same corpus
  and collection conditions, which the official train/eval split does not.
- **Much smaller sample.** `--sample 2000` / `--sample 500` versus the full
  multi-GB 2021 LA eval set and In-the-Wild release; exact clip/speaker/frame
  counts for the committed run are in `results/way244/results.json`'s
  `counts` block, not duplicated here.
- **Possible component-count reduction.** `n_components` defaults to 512 (the
  official value) but `LfccGmmDetector` lowers it per-class if that class has
  fewer training frames than components; whatever value was actually used is
  recorded in `results.json`'s `hyperparameters` block.
- **Filterbank-shape assumption.** `shield_smb.features._linear_filter_banks`
  uses linearly spaced triangular filters. RESEARCH did not show the body of
  the reference's `linear_filter_banks`, so this shape is an assumption, not
  a confirmed port -- see the caveat in `shield_smb/features.py`.

### Confidence and licensing

The sample sizes above are far smaller than the datasets' full releases, so
every EER in `results/way244/` is **low-confidence** -- treat it as a sanity
check that the pipeline works end-to-end, not as a claim about real-world
detector performance. In-the-Wild is CC BY-NC 4.0 (no commercial use, see
the licence table above); it is used here for **evaluation only**, is never
pooled into training, and `results/way244/scores.csv` carries no audio or
speaker names, only `utt_id`, corpus, codec and score columns.
