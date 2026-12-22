# Shield SMB — Product Requirements Document

Status: v0.1 draft (kickoff). Owner: shield-smb project agent. Human sponsor: Jordan.

## 1. Problem

Small businesses are getting hit by voice-cloned and AI-driven social-engineering
phone calls: a cloned "boss" or "vendor" voice calling an employee to redirect a
payment, request gift cards, or push an urgent wire transfer, often paired with
spoofed caller ID. SMBs have no SOC, no call-recording infrastructure, and no
budget for enterprise fraud-detection suites. Existing deepfake-voice detectors
are trained and tuned on clean, wideband audio and degrade badly on real phone
calls, which are compressed to 8 kHz telephone-band audio. There is currently no
affordable, real-time tool that flags a scam call to an SMB employee while the
call is happening, or immediately after, with enough confidence to act on.

## 2. Users

- Primary: owners/managers of small businesses (10-200 employees) who handle
  vendor payments, payroll, or wire transfers by phone — the classic BEC
  ("business email compromise") analog but voice-first.
- Secondary: office staff (AP clerks, assistants) who receive the calls and need
  a simple, fast signal ("this call looks risky") rather than a forensics report.
- Tertiary (research/funding): NSF SBIR reviewers evaluating technical
  feasibility and preliminary results (Cybersecurity topic, personal
  authentication / data integrity).

## 3. v1 Scope

v1 is a research-grade detection pipeline plus a minimal demo UI, not a
production phone-system integration. Concretely:

- Dataset plan and ingestion for public anti-spoofing corpora (ASVspoof 2019/
  2021, In-the-Wild, etc.) under their original licenses, plus a generated set
  of synthetic scam-call scripts (text only, synthesized with licensed/open TTS
  voices — never a real person's cloned voice without consent).
- A telephone-band degradation pipeline (resample to 8 kHz, codec simulation —
  G.711/GSM-like) so eval numbers reflect real call-quality audio, not studio
  clips.
- A baseline synthetic-speech ("is this voice AI-generated") detector + an eval
  harness reporting Equal Error Rate (EER) overall and broken out per codec/
  condition.
- A transcript-based intent/scam-pattern classifier: urgency language, payment-
  redirection requests, secrecy requests ("don't tell anyone"), plausible
  authority claims ("this is the CEO"). Built on top of faster-whisper
  transcription.
- A fusion model combining (a) synthetic-speech score, (b) intent score, and
  (c) a lightweight caller/context consistency check (does the claimed caller
  match prior known patterns for that contact).
- A latency benchmark on commodity hardware (GTX 1060 class GPU / CPU-only
  fallback), target <2s end-to-end per utterance window.
- A minimal demo: upload a call recording (or short streamed clip) and get a
  risk score + explanation. Web UI is explicitly last, after the detection
  pipeline has real measured numbers.

Target headline result for the SBIR pitch: >=90% detection of cloned-voice scam
calls at <=2% false-alarm rate on telephone-band audio — to be MEASURED, not
assumed, before any claim is reported as fact.

## 4. Out of Scope (v1)

- Any real-time integration with a live phone carrier, PBX, or VoIP provider.
- Recording or processing real calls involving real people without their
  explicit, documented consent.
- Cloning any real, identifiable person's voice for any purpose.
- Mobile apps or carrier-side deployment.
- Multi-language support beyond English (TBD (Jordan): confirm if Spanish
  support matters for the target SMB market before v2).
- A billing/subscription product layer — v1 is a research demo, not a SaaS.
- SOC2/compliance work — revisit only if/when a paying pilot customer needs it.

## 5. Stack

- Detection/ML: Python (uv-managed), PyTorch, faster-whisper for transcription.
- Web demo: Next.js on Vercel (house default), with Neon (Postgres) for any
  metadata/results storage — TBD (Jordan): confirm Neon is wanted here, since
  this project is ML-workload-heavy rather than CRUD-heavy; default is to still
  use it for the demo's result/run metadata so it matches house convention.
- Compute: local GTX 1060 (this box) for small models and quick iteration; PAX's
  RTX 4080 is NOT wired into this project's pipeline (house policy — ask
  explicitly before adding a second machine dependency).
- LLM calls (classification/report generation): via the CliProxyAPI pool at
  :8317, Opus plans / Sonnet codes, per house convention.
- CI/test runner: GitHub Actions on the dev-woc/shield-smb repo (pytest for the
  Python detection code, Next.js build + lint for the web demo once it exists).

## 6. Data Sources

- ASVspoof 2019 LA/PA and ASVspoof 2021 (public, licensed for research use).
- In-the-Wild deepfake-audio dataset (public).
- Synthetic scam-call scripts: generated text, converted to speech using
  licensed/open TTS voices that are NOT clones of any real identifiable person.
- No real customer call recordings in v1. If a future pilot wants to test on a
  real SMB's calls, that requires explicit written consent and is a decision
  for Jordan (TBD (Jordan): is a consented pilot dataset wanted for v2 /
  preliminary-results purposes?).
- See [docs/data-sources.md](data-sources.md) for per-corpus licences
  (including an unresolved In-the-Wild commercial-use question and an
  ASVspoof 2021 DF licence conflict needing a human decision), the ingestion
  CLI, the telephone-band degradation pipeline, and a verified real-data run.

## 7. Risks

- **Telephone-band degradation**: most public anti-spoof corpora are wideband;
  detector accuracy may drop sharply once audio is forced through 8 kHz/codec
  simulation — this is the core technical risk the SBIR hypothesis depends on,
  and the one place we most need honest measured numbers, including if they're
  bad.
- **Dataset licensing**: ASVspoof-family datasets have research-use terms that
  must be checked and followed before any public release of trained weights.
- **Compute limits**: GTX 1060 (~4-6GB usable VRAM) may be too small for larger
  fusion models; may need to fall back to smaller architectures or batch
  offline evaluation instead of live inference during early milestones.
- **False positives on legitimate urgent calls**: a real vendor genuinely
  asking for an urgent payment is hard to distinguish from a scam by intent
  language alone; this is why fusion (voice + intent + context) rather than
  single-signal matters, but it's unproven until measured.
- **Scope creep toward a full product**: v1 must stay a measurable research
  pipeline with a thin demo, not a production call-center integration — out-
  of-scope list above exists to protect this.
- **NSF SBIR timeline risk**: TBD (Jordan) — confirm the actual submission
  deadline so milestones below can be checked against it; default assumption
  is "no fixed external deadline yet known."

## 8. Milestones

M1. Repo scaffold: project structure, dependency management (uv), CI
    (lint + test runner), basic test harness wired up. No ML code yet.
M2. Dataset plan + ingestion scripts for ASVspoof/In-the-Wild (download,
    license check, directory layout) and the telephone-band degradation
    pipeline (resample + codec simulation), with unit tests on synthetic
    fixtures (never on copyrighted datasets we don't have local rights to
    commit).
M3. Baseline synthetic-speech detector + eval harness reporting EER overall
    and per-codec, run against a held-out split.
M4. Transcript-based intent/scam-pattern classifier on faster-whisper output,
    with a small labeled set of synthetic scam vs. non-scam scripts.
M5. Fusion model combining voice + intent + context signals, plus the latency
    benchmark on the GTX 1060/CPU.
M6. Minimal web demo (Next.js/Vercel + Neon): upload a clip, see a risk score
    and explanation, backed by the trained pipeline from M3-M5.
M7. Preliminary-results writeup for the NSF SBIR pitch: real measured
    detection rate / false-alarm rate on telephone-band audio, methodology,
    and limitations — handed to the nsf-seedfund hub agent.

Each milestone above maps to one Linear issue in team WAY, project
"shield-smb", filed at kickoff.
