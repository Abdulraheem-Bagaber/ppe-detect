# PPE detection: technical explanation and interview pitch

Written for an AI engineer interview at MBUZZ (systems integrator, Riyadh).
The role is software and systems integration. Their reference project is a
hospital door that opens only for people in doctor attire. This project does
**not** include a door. Section 6 is how I would build theirs.

**Rule for this document:** every number has a source in this repo. If a number
was not measured, it says **not measured yet**. Sources are short codes:

| Code | Source |
| --- | --- |
| `[DS]` | `reports/dataset_stats_worker-safety.txt` |
| `[TR]` | README "Detection (held-out test set)", from `runs/train/baseline/` (`results.csv`, `run_manifest.json`) |
| `[BM]` | `reports/benchmark.json` |
| `[OX]` | README "ONNX export parity" |
| `[DK]` | README Docker table, commit `ae54549` |
| `[C312]` | commit `312ba20` message (webhook / MQTT latency) |
| `[C846a]` | commit `846a2f3` message (1 and 2 cameras, GPU memory) |
| `[C846b]` | commit `846609f` message (detection fps vs camera count, event delay) |
| `[CF3]` | commit `f3eaa31` message (RTSP glitch, reconnect change) |
| `[PT]` | `.\make.ps1 check` run on 2026-12-01 (lint, type check, tests with coverage) |

---

## 1. Pitches

### One sentence

I built a camera system that finds people without a helmet or vest and sends a
signed, reliable alert to the systems a site already uses: webhook, MQTT or
Milestone XProtect.

### 30 seconds

It is a PPE compliance system for site cameras. A YOLOv8 model finds three
things: person, helmet and vest. It never learns "no helmet". A rule layer
decides if a helmet is actually on a person's head. If a person stays
non-compliant for 2 seconds, it creates one event. That event is saved with a
face-blurred photo and delivered to a webhook, an MQTT broker, or Milestone,
with retries if a receiver is down. Everything runs on-prem, on one laptop GPU.

### 2 minutes

The problem is simple: alert when a worker is not wearing PPE. The hard part is
not the model. It is making the alerts trustworthy and getting them into the
systems a site already has.

**The model.** I fine-tuned YOLOv8 nano on a public CC BY 4.0 dataset of 1,206
images `[DS]`. It detects only person, helmet and vest. On the held-out test
set, mAP@50 is 0.885 `[TR]`. But the number I watch is vest recall: 0.744
`[TR]`. About one worn vest in four is missed. In this system a missed vest
means a false alarm, so I treat that as the main weakness.

**The rules.** Compliance is not a model class. A rule layer checks geometry:
a helmet counts only if it sits in the top part of the person's box. So if a
site only needs vests, it is a config change, not retraining.

**The event engine.** One bad frame should not raise an alarm. A violation
must last 2 seconds. Gaps up to 2 seconds are tolerated, because my phone's
RTSP stream drops for about 1.2 seconds at a time `[CF3]`. Then the same
person is not reported again for 60 seconds.

**Integration.** Each event is written to SQLite with an outbox row in the
same transaction. A dispatcher delivers it to each output with retries. The
webhook is HMAC-signed. MQTT uses QoS 1. Milestone XProtect gets a generic
event over TCP. On localhost, median delay from detection to webhook was 69 ms
and to MQTT 64 ms `[C312]`.

**Operations.** A dashboard shows live camera previews, a live event feed,
today's counts and the health of each output. Cameras reconnect on their own.

**Quality.** There are 620 automated tests at 89% coverage `[PT]`. What is not
done yet: I have no violation recall on real video. That needs annotated
footage, and it is my next step.

---

## 2. Architecture

```mermaid
flowchart LR
    CAM["Camera<br/>RTSP / MJPEG / webcam / file"] --> SRC["Reconnecting source<br/>newest frame only"]
    SRC --> DET["Shared YOLOv8n detector<br/>one model + lock, max_fps"]
    DET --> TRK["ByteTrack<br/>stable person IDs"]
    TRK --> RUL["Rules + zones<br/>helmet on head? vest on torso?"]
    RUL --> ENG["Event engine<br/>2 s persist, 2 s gap, 60 s cooldown"]
    ENG --> REC["Background recorder<br/>SQLite + blurred snapshot + outbox"]
    REC --> DSP["Dispatcher<br/>one worker per output, retries"]
    DSP --> WH["Webhook<br/>HMAC signed"]
    DSP --> MQ["MQTT<br/>QoS 1"]
    DSP --> MS["Milestone XProtect<br/>TCP generic event"]
    REC --> DASH["Dashboard<br/>MJPEG previews, SSE feed, counts, health"]
```

One line per component, on why it exists:

| Component | Why it exists |
| --- | --- |
| Reconnecting source | Phone and IP cameras drop. The source retries with backoff (1, 2, 4, 8, max 10 s) instead of crashing, and reads only the newest frame so a slow loop never falls behind. |
| Shared detector + lock | One model in GPU memory for all cameras. The lock is there because Ultralytics models are not thread-safe. |
| `max_fps` | PPE does not change 30 times a second. Detecting at 10 fps lets one GPU serve more cameras. |
| ByteTrack | Gives each person an ID, so timers and cooldowns are per person, not per frame. |
| Rules + zones | Turn boxes into a decision: is this helmet on this person, and are they in the work area. Pure Python, unit-tested. |
| Event engine | Turns noisy frame results into one event per real violation. |
| Background recorder | Saving a JPEG and writing SQLite is slow. It runs on its own thread, so the camera loop only puts work in a queue. |
| Dispatcher + outbox | Delivery must survive a dead receiver or a restart. Each event's delivery state is in the database. |
| Webhook / MQTT / Milestone | The three common ways a site's other systems receive alerts. |
| Dashboard | Operators see live previews, events, counts and output health in one page. |

---

## 3. Key engineering decisions and trade-offs

### Event engine timing: 2 s persistence, 2 s gap, 60 s cooldown

- **2 s persistence.** A violation must last 2 seconds before it is an event.
  Shorter means flicker becomes alarms. Longer means slower alerts. Measured
  delay from violation start to event: 2.00 to 2.04 s `[C846b]`.
- **2 s allowed gap.** The violation only ends after 2 seconds with no
  evidence. My phone's RTSP stream has glitches of about 1.2 s `[CF3]`. With a
  smaller gap, a real violation on a glitchy stream keeps restarting and is
  never reported. A test shows exactly that `[CF3]`. The cost: a person who
  puts on a helmet is still counted as violating for up to 2 more seconds.
- **60 s cooldown.** Same person, same missing item: report again only after
  60 s. This stops alert floods. The cost: if tracking loses the person and
  gives a new ID, the cooldown does not apply and they can be reported twice.
- **One timer per person per item.** Before, a flickering vest restarted the
  helmet timer. Now they are independent `[CF3]`.

### Video time vs wall clock

- Video files use `frame_index / fps`. Live cameras use the wall clock.
- Why: a file analysed twice must give the same events. A test runs real
  video through the pipeline while every Python clock function raises, and the
  events still land at the right video time (commit `69e4785`).
- Trade-off: with live cameras, an outage shows up as a jump in time. The gap
  rule handles that.

### One shared model + lock

- All cameras share one detector instance behind a lock.
- Why: GPU memory. With two cameras, GPU memory stayed flat at about 1.2 GB for
  the whole card `[C846a]`.
- Trade-off: cameras wait for each other at the lock. That is fine while the
  GPU is mostly idle (see the next table).

### Detection fps vs number of cameras

Measured with the real model on an RTX 2060, using 30 fps video files played in
real time. "Real time" means detection at 90% or more of the target and at
least 27 fps shown `[C846b]`.

| Detection fps per camera | Cameras in real time | What failed with one more camera |
| --- | --- | --- |
| 30 | 1 | 2 cameras: 21.8 fps each |
| 10 | 3 | 4 cameras: detection kept up, display 22.8 fps |
| 5 | 3 | 4 cameras: detection kept up, display 26.7 fps |

GPU was 5 to 33% busy in these runs `[C846b]`. So the GPU was not the limit at
5 to 10 fps. CPU % was **not recorded**.

### Outbox, idempotency and HMAC

- The event row and one outbox row per output are written in **one
  transaction**. If the app crashes, pending deliveries resume at the next
  start `[C312]`.
- `event_id` is the idempotency key. A receiver that sees the same id twice
  can ignore the repeat. The sample receiver does this.
- The webhook body is signed with HMAC-SHA256 in `X-PPE-Signature`. The secret
  comes from `.env`. The receiver rejects a bad signature with 401.
- Trade-off: delivery is **at least once**, not exactly once. Receivers must
  deduplicate.

### Per-output workers

- One worker per output, each with its own retry schedule: 1, 2, 4, 8 s, 5
  attempts, then marked failed `[C312]`.
- Why: a dead MQTT broker must never delay the webhook.

### Privacy

- Faces are blurred before **any** image is written to disk or streamed:
  snapshots, review video, live previews. The top 25% of every person box is
  blurred. It uses no face detector, on purpose: a face detector can miss a
  face, and blurring too much is the safe kind of mistake.
- Detection runs on the original frame, so blurring costs no accuracy. Running
  the detector on blurred frames was measured to lose 53% of detections
  (533 to 249 over 144 frames), which is why blur happens only on output
  (`tests/privacy/test_detection_sees_raw_pixels.py`).
- A test feeds a high-detail "canary" image through every image path and
  checks that head detail is gone. Another test lists which modules are
  allowed to write images at all (commit `312ba20`).
- Retention: events and snapshots older than 30 days are deleted at startup
  and daily.
- The API binds to `127.0.0.1`. Camera start/stop needs an API key.
- No secrets in git: camera passwords and the webhook and MQTT secrets come
  from a gitignored `.env`. Passwords are masked as `***` in every log line. A
  test fails if a password appears in logs (commit `c0ec262`).
- Honest note: older commits in the public repo still contain the previous
  test password and phone IP. History was not rewritten (commit `f39c8f0`).

### Parameterised queries only

- Every SQL query is fixed text with `?` parameters. Group-by columns come from
  a whitelist (commit `43dc64d`).
- The snapshot endpoint looks up the file by event id only, and the path must
  stay inside the snapshot folder. Path-traversal attempts are tested.
- The planned LLM "ask" feature will call these fixed query functions. It will
  never write SQL.

---

## 4. Results

| What | Result | Source |
| --- | --- | --- |
| Automated tests | 620 passed, 1 skipped (the live Mosquitto test, which needs Docker running) | `[PT]` |
| Test coverage | 89% | `[PT]` |
| Dataset | 1,206 images (997 / 119 / 90), person 2,817, helmet 2,543, vest 1,343 | `[DS]` |
| Training | YOLOv8n, 50 epochs, seed 1337, RTX 2060, 57 minutes | `[TR]` |
| Detection, all classes | mAP@50 0.885, mAP@50-95 0.503, precision 0.882, recall 0.846 | `[TR]` |
| Detection, vest | mAP@50 0.847, precision 0.901, **recall 0.744** | `[TR]` |
| Inference, PyTorch CUDA | p50 18.2 ms, p95 21.5 ms, 55.1 fps | `[BM]` |
| Inference, ONNX CPU | p50 77.5 ms, p95 114.1 ms, 12.9 fps | `[BM]` |
| Inference, PyTorch CPU | p50 83.7 ms, p95 118.4 ms, 11.9 fps | `[BM]` |
| ONNX parity | box drift 0.00104 px, score drift 1.4e-07 | `[OX]` |
| Docker image (ONNX, no torch) | 1.86 GB on disk (from 3.41 GB), 0.47 GB transfer | `[DK]` |
| 1 video-file camera, every frame | 28 to 30 fps | `[C846a]` |
| 2 video-file cameras, every frame | 22 to 25 fps each, GPU 24 to 34% busy, GPU memory about 1.2 GB | `[C846a]` |
| Cameras in real time at 30 / 10 / 5 detection fps | 1 / 3 / 3 | `[C846b]` |
| GPU busy at 5 to 10 detection fps | 5 to 33% | `[C846b]` |
| CPU % | **not recorded** | |
| Event delay (violation start to event) | 2.00 to 2.04 s | `[C846b]` |
| Detection to webhook (localhost) | median 69 ms (range 47 to 250), 9 events | `[C312]` |
| Detection to MQTT (localhost) | median 64 ms (range 43 to 242), 9 events | `[C312]` |
| Violation recall / false alarms per hour on real video | **not measured yet** (step 10) | |

### Status: what is built, and how it was tested

**Built and tested with the real model or real devices**

- Training, evaluation on the test split, ONNX export, benchmark.
- Phone camera input over RTSP and MJPEG, including reconnects.
- Event engine, recorder, SQLite, blurred snapshots, retention.
- Webhook and MQTT delivery to a local receiver and a real Mosquitto broker.
- Shared detector with several cameras (the fps and GPU numbers above).
- Dashboard, including a Playwright browser test.

**Built, but only tested with stubs or fakes**

- **Milestone XProtect output.** Tested against a local TCP server standing
  in for XProtect. Off by default. No real XProtect server yet (commit
  `fddda40`).

**Planned**

- Step 8: "ask" questions in Arabic or English through a local LLM (Ollama),
  which picks from fixed query functions.
- Step 9: README rewrite.
- Step 10: violation recall, false alarms per hour and alert delay on
  annotated phone videos.

---

## 5. Known limitations

- **ID switches after occlusion.** If someone walks behind another person,
  ByteTrack can give them a new ID. Their timers start again, and the 60 s
  cooldown does not cover the new ID, so they may be reported twice. Not
  measured yet.
- **Half-body people are judged with full-body rules.** The helmet and vest
  bands are fractions of the person box and assume a full, upright body. A
  person cut off at the waist inside the picture (behind a desk, or in a
  photo) can be wrongly flagged. Seen on 2026-11-30 when filming a photo on a
  laptop screen: the vest was detected at 0.79 but not matched to the person.
  People cut off by the top of the camera frame are already skipped.
- **Trained on hard hats only.** The data is construction sites. Other headwear
  (caps, scarves, medical caps) is not a class. Results on a hospital or a
  different site will be worse until it is retrained.
- **CPU video decoding is probably the scaling limit.** At 4 cameras, the
  display fps dropped while the GPU was only 5 to 33% busy `[C846b]`. That
  points at the CPU side, decoding and drawing. I did not record CPU %, so this
  is a likely cause, not a measured one. Fix: hardware decoding, or lower
  stream resolution at the camera.
- **No real-video recall yet.** All accuracy numbers are per image on a public
  test set. Event-level recall and false alarms per hour need annotated
  footage.
- **Vest recall is 0.744** `[TR]`, so false "no vest" alerts are expected.
- **The snapshot blur also covers the helmet.** The blur band is the top 25%
  of the person box, which is where a helmet is. A reviewer cannot always
  confirm a "no helmet" alert from the photo.
- **This is a monitoring system, not a safety interlock.** It raises alerts.
  It must not be the only thing protecting anyone.

---

## 6. How I would build MBUZZ's hospital door

**Not built in this project.** This is how I would use what I have built.

### What carries over and what changes

- **Carries over:** camera input and reconnects, shared detector, tracking,
  rule layer, event storage, signed outputs, dashboard, privacy, tests.
- **Changes:** the classes, the rule, and a new decision step at the door.

### Data, labeling and measuring

1. **Define the policy first, with the hospital.** For example: white coat or
   scrubs, plus a mask in some zones. Each item becomes a class:
   `person`, `coat`, `scrubs`, `mask`. Like here, no "not a doctor" class.
2. **Data.**
   - Record on the real camera, at the real door, in the real lighting. Public
     data does not match one door's angle.
   - Include hard cases: coat over street clothes, coat carried on the arm,
     green vs blue scrubs, visitors in light-coloured clothes, nurses and
     cleaners in similar uniforms.
   - Get consent and follow PDPL. Faces are not needed for training labels.
3. **Labeling.** Boxes for person and each garment, in a tool like CVAT or
   Label Studio. Write a short labeling guide first, for example "coat counts
   only if worn, not carried". Have two people label a sample and compare.
   Disagreements show where the guide is unclear.
4. **Measuring before deployment.** For a door, the key error is **opening for
   the wrong person**. So:
   - Hold out whole recording sessions for testing. Do not test on frames from
     the same video used for training.
   - Report precision of open decisions per entry attempt, not mAP per image.
   - Pick the threshold on a validation set to reach the precision the
     hospital asks for, then confirm it once on the test set.
   - Run in shadow mode first: the system logs decisions, the door keeps
     working as before, and staff compare. Only then let it control the lock.

### Decision rules I would use

- **Positive proof only.** Open only when the required items are each seen
  above a strict threshold. Never open just because no violation was seen.
  This alert system uses 0.25 because a missed item is a false alarm; a door
  needs a much higher bar because a wrong open is the dangerous error.
- **Held for a moment.** Require the items continuously for about one second,
  so a single lucky frame cannot open it.
- **One person at a time,** to stop tailgating.
- **Fail-secure.** Camera offline, no decision in a few seconds, or no
  confirmation from the door controller means stay locked, with a reason
  logged.
- **Short-lived, signed commands.** The open command carries an id, is signed
  (HMAC, like the webhook here), expires in a couple of seconds, and is
  accepted once. The controller rejects expired and replayed commands.
- **Every decision stored** with a blurred snapshot, for audit.

### Spoofing

A printed photo of someone in a white coat could pass a vision check. Fixes,
from cheapest:

1. **The badge stays the first factor.** Vision only adds a condition.
2. **Liveness by movement:** the person must walk into the zone, so the box
   grows and moves over time instead of appearing still.
3. **A depth or IR camera,** so a flat photo has no 3D shape or body heat.

### Integration with Milestone XProtect and access controllers

- **Milestone.** This project already sends XProtect generic events over TCP,
  from a config template, so the text can match a rule in the Management
  Client. Next step: test against a real XProtect server. Later, video could
  be read from the XProtect recording server instead of directly from cameras.
- **Access controllers.** A hospital will already have an access control
  system (for example a panel with Wiegand or OSDP readers, or a vendor API).
  Two common ways in:
  1. The access controller asks the vision system "allow or deny" after the
     badge read, and keeps control of the relay.
  2. The vision system drives a dry contact or relay input that the controller
     treats as a second condition.
  Either way, the controller keeps ownership of the lock and of fire-alarm
  release.
- **Emergency egress must never depend on this.** Fire exits must open
  regardless of any camera, model or network. Vision would only control
  entry.

### On-prem and PDPL

- Everything runs locally: model, database, broker, dashboard. Nothing is sent
  to the internet. The planned LLM feature also runs locally through Ollama.
- Faces are blurred in everything stored or streamed. Detection still uses the
  original frame.
- Retention is set in config (30 days by default) and enforced daily.
- Secrets live in `.env`, never in git. Logs mask passwords.
- The API listens on localhost by default. Exposing it means a reverse proxy
  with TLS and proper authentication, which is not built.

---

## 7. Likely interview questions

**1. Why not just use a lower threshold?**
For alerts, a lower vest threshold actually cuts false alarms, because a
missed vest is what causes them. The cost is that a fake vest detection could
hide a real violation. So I would pick the threshold from a precision/recall
curve on validation data, not guess. For a door it is the opposite: a wrong
open is the dangerous error, so the threshold goes up. The real fix for missed
vests is more vest data, because vest is the class with the least data.

**2. What happens when the network drops?**
The camera source retries with backoff: 1, 2, 4, 8, then every 10 s. The
dashboard shows the camera as reconnecting. Short drops up to 2 s do not break
an ongoing violation. If an output is down, its deliveries stay pending in
the outbox and retry. Pending ones resume after a restart.

**3. How would you scale to 100 cameras?**
Not on one laptop. On my machine, 3 cameras run in real time at 10 detection
fps, and the GPU is mostly idle, so the limit is the CPU side. For 100, I
would: decode on GPU or on the cameras' substreams at low resolution; batch
frames from many cameras into one model call; run several worker machines,
each owning a set of cameras; and keep the event store and delivery central.
I have not built or measured that.

**4. How do you know the model works?**
Per image, I know: on a held-out test set, mAP@50 is 0.885 and vest recall is
0.744. Per event on real video, I do not know yet. That is the honest gap.
The next step is recording phone videos, marking when each violation starts
and ends, and measuring recall, false alarms per hour and delay.

**5. What did AI write vs you?**
Honest answer: most of the code was written with an AI coding assistant
(Claude Code). I set the requirements and the order of work, made the design
calls (for example the event timing, secrets out of git, a separate database
for experiments, and cutting features that did not belong), ran it on my own
phone and network, read the results, and pushed back when something was
wrong. I can explain every part in this document.
*(Adjust this to what is true for you.)*

**6. Why not train a `no_helmet` class?**
Because then the policy is inside the weights. You cannot change what is
required without retraining, and you cannot unit-test the rule. Here the model
only says what it sees, and the rule decides.

**7. How do you avoid alert spam?**
2 s persistence, 2 s gap tolerance, one event per violation, 60 s cooldown per
person per item, and one `no_ppe` event when both items are missing.

**8. Why is the alert 2 seconds late?**
On purpose. Measured delay is 2.00 to 2.04 s. A shorter delay turns detector
flicker into alarms. It is a config value.

**9. How do you make sure an alert is not lost or faked?**
Lost: the event and its outbox rows are written in one transaction, and each
output retries on its own. Faked: the webhook body is HMAC-signed, and the
receiver rejects a bad signature. Duplicates: every event has an id the
receiver can use to ignore repeats.

**10. What if MQTT is down for an hour?**
MQTT deliveries stay pending or are marked failed after 5 attempts, and the
dashboard shows it. The webhook and Milestone keep working, because each
output has its own worker. The events themselves are safe in SQLite.

**11. How would you integrate with Milestone?**
It already sends XProtect generic events over TCP, from a template in config,
so an XProtect rule can match them and, for example, bookmark the video or
alert an operator. It is tested against a stand-in TCP server, not a real
XProtect yet.

**12. How do you handle privacy?**
Faces blurred before anything is saved or streamed, 30-day retention, local
only, secrets out of git, and tests that check blurring on every image path.

**13. Why YOLOv8 nano?**
It is small and fast: 18.2 ms per frame on my GPU and 12.9 fps on CPU with
ONNX. That leaves room for several cameras and a local LLM on a 6 GB GPU. The
model sits behind an interface, so it can be swapped. Ultralytics is AGPL, so
for a commercial product the licence needs checking, or a different model.

**14. Why SQLite and not Postgres?**
One site, one machine, few writes per second. SQLite in WAL mode lets cameras
write while the dashboard reads. Queries are behind a small store class, so
moving to Postgres later is contained.

**15. What would you do first in your first month here?**
Learn your access control and VMS setup, then run a vision model in shadow
mode on one real door with your cameras, and measure decision precision
before anything controls a lock.

---

## 8. Three-minute live demo

**Before the interview (once):**

- Record a 30 to 60 s video on the phone: walk in without PPE, stand still,
  then put on a cap or helmet and a vest. Copy it to
  `data/clips/demo.mp4`. This folder is gitignored. This is the fallback.
- Run the tests once so you know they pass.
- Check `.env` has `PPE_PHONE_HOST`, `PPE_API_KEY`, `PPE_WEBHOOK_SECRET` and
  the MQTT login.
- Start Docker Desktop.

**Before the demo, in separate terminals:**

```powershell
.\make.ps1 broker
```

```powershell
.\make.ps1 webhook-receiver
```

```powershell
.\make.ps1 viewer
```

**Script:**

| Time | Do | Say |
| --- | --- | --- |
| 0:00 | Open `http://127.0.0.1:8001/dashboard`. Point at the phone camera tile. | "Live phone camera over RTSP. Faces are blurred in everything shown or saved." |
| 0:30 | Step in front of the phone, full body, without PPE. Wait about 2 s. | "It waits 2 seconds before raising an event, so flicker does not cause alarms." |
| 0:50 | Show the event in the live feed. Click it to enlarge the snapshot. | "Saved in SQLite with a blurred snapshot." |
| 1:10 | Switch to the webhook receiver terminal. | "Delivered to the webhook, signed with HMAC. The receiver checks the signature and prints the latency." |
| 1:40 | Put on helmet or cap and vest. Stand still. | "Now compliant, so nothing new fires. One event per violation, with a cooldown." |
| 2:00 | Stop the broker (`.\make.ps1 broker-stop`), cause one more event, show the MQTT health chip. Start the broker again. | "MQTT down does not block the webhook. Its deliveries wait in the outbox and retry." |
| 2:40 | Show today's counts and the event filters. | "Everything is local. No video leaves the machine." |

**Fallback if the phone camera fails** (stop the viewer with Ctrl+C first):

```powershell
.\make.ps1 watch data/clips/demo.mp4
```

This runs the same detection and event engine on the recorded video and prints
each event. Then show them:

```powershell
.\make.ps1 events
```

Or start the viewer again and upload `demo.mp4` on `http://127.0.0.1:8001/`
to show the annotated, blurred video.

Note: `watch` stores the demo events in the main database, so `events` can
show them. That is fine for a demo. For measurements, use a separate database
(`--db data/measure/events.db`).

Say: "The phone is on Wi-Fi, so it is the first thing to fail in a demo. The
pipeline is the same for files and live cameras. Only the time source
changes."

---

## Claims not verified from the repo

These were said or measured during development but are **not** recorded in a
file or commit in this repo, so they are not used as results above:

- **Phone camera fps** (one phone camera about 28 to 30 fps; two phone cameras
  RTSP 20 to 28 and MJPEG 10 to 19). Measured in a session, not saved.
- **Reconnect log lines** from the real phone test. The reconnect logic is
  tested, but the phone log was not saved.
- **CPU %** during the camera-count runs. Never recorded.
- **"CPU video decoding is the bottleneck."** An inference from low GPU use
  `[C846b]`, not measured.
- **ID switches after occlusion.** Expected ByteTrack behaviour, not measured
  here.
- **The half-body false alarm** (section 5) was diagnosed from two event
  snapshots in the local `data/events/` folder, which is not committed.
- **Everything in section 6** is a design, not built or tested here. The two
  ways to connect an access controller are general industry patterns.
- **MBUZZ's hospital door details** come from what they told you, not from
  this repo.
