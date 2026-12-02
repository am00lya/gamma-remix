# gamma40

`gamma40` is a command-line tool and Python package that adds a 40 Hz amplitude modulation to
audio: it makes the loudness of a song, or part of it, rise and fall 40 times per second. It
also measures how strong that 40 Hz rhythm is in the amplitude envelope of any audio file, so
you can compare files and settings with numbers instead of guesses.

A Chrome extension in `extension/` applies the same modulation live to audio and video playing
in the browser. See [Chrome extension](#chrome-extension).

The idea comes from an [essay by Samarth Jajoo](https://jajoo.sh/gamma).

This project makes no health claims. Whether listening to modulated audio has any effect on
anyone is unproven. `gamma40` is a tool for exploring one tradeoff: how strong the modulation
is versus how listenable the music stays.

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [Commands](#commands)
- [Modulation modes](#modulation-modes)
- [The gain envelope](#the-gain-envelope)
- [Loudness matching and peak protection](#loudness-matching-and-peak-protection)
- [The verifier](#the-verifier)
- [Hear the tradeoff](#hear-the-tradeoff)
- [Make sham and control files](#make-sham-and-control-files)
- [Chrome extension](#chrome-extension)
- [Development](#development)
- [License](#license)

## Install

`gamma40` needs Python 3.11 or later. From the repository root, install it into a virtual
environment with uv:

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .
```

Or with pip:

```sh
python3 -m venv .venv
.venv/bin/pip install -e .
```

The `gamma40` command is then available as `.venv/bin/gamma40`, or as `gamma40` after you
activate the environment.

### Optional: stems mode

Stems mode separates a song into vocals, drums, bass, and other instruments with
[Demucs](https://github.com/facebookresearch/demucs). Demucs and PyTorch are large, so they are
an optional extra:

```sh
uv pip install --python .venv/bin/python -e ".[stems]"
```

The first separation downloads the model weights. Separation runs on the CPU by default and
takes roughly 5 seconds per 10 seconds of audio.

### ffmpeg for compressed formats

`gamma40` reads WAV, FLAC, AIFF, OGG, and MP3 through libsndfile. For formats that libsndfile
can't read, such as M4A/AAC, it decodes through [ffmpeg](https://ffmpeg.org/), which must be on
your `PATH`. On macOS:

```sh
brew install ffmpeg
```

AAC and M4A files decoded through ffmpeg can come out a few hundred samples longer than the
source, because of the encoder's padding. The output of `modulate` has the decoded length.

### Supported audio

- Loudness measurement supports up to five channels, so `modulate` and `sweep` accept mono to
  5-channel files. `verify` mixes any number of channels to mono.
- Stems mode accepts mono and stereo only.
- `verify` needs at least 1.1 s of audio, and `modulate` needs at least 0.4 s.

### If the repository is in an iCloud-synced folder

If you keep the repository in an iCloud Drive folder (for example, Desktop or Documents with
iCloud syncing turned on), name the virtual environment with a `.nosync` suffix and point
`.venv` at it with a symlink:

```sh
uv venv --python 3.12 .venv.nosync
ln -s .venv.nosync .venv
```

iCloud doesn't sync folders whose names end in `.nosync`. Without the suffix, iCloud uploads
the tens of thousands of files in the environment and can evict them from your disk, which
makes imports slow or makes them fail.

## Quick start

The examples in this README use a 30-second synthetic test file, so you can reproduce every
output shown. To use your own music instead, replace `song.wav` with your file.

1. With the virtual environment activated, write the test file `song.wav`: a four-note chord
   plus stereo pink noise.

   ```sh
   python - <<'EOF'
   import numpy as np
   from gamma40 import audio_io, signals

   sr = 44100
   chord = signals.chord([220.0, 277.18, 329.63, 440.0], 30.0, sr, amp=0.25)
   noise = signals.pink_noise(30 * sr, sr, seed=1, channels=2, rms=0.06)
   audio_io.write_audio("song.wav", np.stack([chord, 0.8 * chord], axis=1) + noise, sr)
   EOF
   ```

1. Optional: make an MP3 copy for the stems example.

   ```sh
   ffmpeg -i song.wav song.mp3
   ```

1. Make a modulated copy. Only the 300–2000 Hz range is modulated, at depth 0.5:

   ```sh
   gamma40 modulate song.wav song_40hz.wav --mode band --depth 0.5
   ```

   The command prints the gain it applied, the loudness before and after, and the output true
   peak.

1. Measure the 40 Hz rhythm in the original and in the copy:

   ```sh
   gamma40 compare song.wav song_40hz.wav
   ```

   ```
   40 Hz envelope component, full band
                       snr_db  mod_index     LUFS   true peak
   A  song.wav            0.7      0.006    -17.1   -6.3 dBTP
   B  song_40hz.wav      18.1      0.120    -17.1   -6.0 dBTP
   B - A                +17.4     +0.114     +0.0     +0.3 dB
   ```

1. Listen to both files.

## Commands

Every command prints one line on stderr and exits with a non-zero code when something goes
wrong, such as a missing file, a format that can't be decoded, a missing dependency, or an
invalid value. Run `gamma40 --help` or `gamma40 COMMAND --help` for the full option list.

The outputs shown in this section come from `song.wav`, the test file from
[Quick start](#quick-start).

### modulate

`gamma40 modulate IN OUT` writes a modulated copy of `IN` to `OUT`.

```sh
gamma40 modulate song.wav out_band.wav --mode band --depth 0.5 --band 300 2000
gamma40 modulate song.mp3 out_stems.wav --mode stems --stems other,bass --depth 0.7
gamma40 modulate song.wav out_layer.wav --mode layer --layer-db -18
gamma40 modulate song.wav sham.wav --mode full --depth 0.5 --freq 37
```

The output keeps the input's sample rate and channel count. The format follows the extension of
`OUT`; the default sample format is 24-bit PCM (`--subtype PCM_24`).

Output of the first example:

```
song.wav -> out_band.wav
  band mode, band 300-2000 Hz: depth 0.5 at 40 Hz sine; 44100 Hz, 2 channels, 30.0 s, PCM_24
  gain:      makeup +0.84 dB, peak trim +0.00 dB, total +0.84 dB
  loudness:  -17.11 LUFS -> -17.11 LUFS  (target: input loudness)
  true peak: -5.97 dBTP (ceiling -1.0 dBTP)
```

For what the gain values mean, see
[Loudness matching and peak protection](#loudness-matching-and-peak-protection). If the output
couldn't reach the input's loudness, a `warning:` line on stderr says by how much.

Main options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--mode` | `full` | `full`, `band`, `stems`, or `layer`. See [Modulation modes](#modulation-modes). |
| `--depth` | `0.5` | Depth in [0, 1]. The gain dips to `1 − depth` once per cycle. |
| `--freq` | `40` | Modulation frequency in Hz. |
| `--waveform` | `sine` | `sine` or `square`. |
| `--duty`, `--ramp-ms` | `0.5`, `1.0` | Square wave shape. |
| `--band LO HI` | `300 2000` | Band that band mode modulates, or the band of the layer-mode noise bed. |
| `--stems` | `other` | Stems mode: comma-separated stems from `vocals`, `drums`, `bass`, `other`. |
| `--stems-model`, `--device` | `htdemucs`, `cpu` | Stems mode: Demucs model and torch device (`cpu`, `mps`, `cuda`). |
| `--layer-db` | `-20` | Layer mode: noise-bed loudness relative to the input, in dB. |
| `--depth-min` | off | Dynamic depth. See [Dynamic depth](#dynamic-depth). |
| `--no-match-loudness` | matching on | Skip loudness matching; apply only peak protection. |
| `--peak-ceiling` | `-1.0` | Maximum output true peak in dBTP. |
| `--subtype` | `PCM_24` | Output sample format, for example `PCM_16` or `FLOAT`. |
| `--seed` | `0` | Layer mode: random seed of the noise bed. |

### verify

`gamma40 verify FILE` measures the 40 Hz component of the file's amplitude envelope.

```sh
gamma40 verify out_band.wav
gamma40 verify out_band.wav --json
gamma40 verify out_band.wav --band 300 2000
```

The default output is one line:

```
out_band.wav: 40 Hz envelope component  snr_db 18.1 dB  mod_index 0.120  (30.0 s, full band)
```

With `--json`, stdout contains only the JSON object; warnings, such as a note that the file is
too short for full frequency resolution, go to stderr:

```json
{
  "file": "out_band.wav",
  "freq": 40.0,
  "snr_db": 18.123194605949756,
  "mod_index": 0.11968973125774288,
  "envelope_mean": 0.11811391990369584,
  "band": null,
  "duration_s": 30.0,
  "resolution_hz": 0.25
}
```

`envelope_mean` is the mean of the amplitude envelope, in sample units; here it happens to be
close to `mod_index`, which is a ratio.

To measure another frequency, use `--freq HZ` (10 < HZ ≤ 140). To measure only part of the
spectrum, use `--band LO HI`. Measure band-mode files with the band you modulated:

```
out_band.wav: 40 Hz envelope component  snr_db 24.6 dB  mod_index 0.274  (30.0 s, band 300-2000 Hz)
```

For what the numbers mean, see [The verifier](#the-verifier).

### compare

`gamma40 compare A B` measures two files and prints them side by side with the difference:

```sh
gamma40 compare song.wav out_band.wav
```

```
40 Hz envelope component, full band
                   snr_db  mod_index     LUFS   true peak
A  song.wav           0.7      0.006    -17.1   -6.3 dBTP
B  out_band.wav      18.1      0.120    -17.1   -6.0 dBTP
B - A               +17.4     +0.114     +0.0     +0.3 dB
```

`LUFS` is the integrated loudness of each file. `compare` takes the same `--freq`, `--band`,
and `--json` options as `verify`.

### sweep

`gamma40 sweep IN OUTDIR` writes one modulated file per depth to `OUTDIR` and measures each
one:

```sh
gamma40 sweep song.wav outdir/ --mode band --depths 0.1,0.25,0.5,0.75,1.0
```

```
song.wav: band mode, 40 Hz measured on full band
   depth   snr_db  mod_index     LUFS   true peak  file
   0.100      7.1      0.028    -17.1   -6.5 dBTP  song_band_d0.100.wav
   0.250     13.1      0.063    -17.1   -6.3 dBTP  song_band_d0.250.wav
   0.500     18.1      0.120    -17.1   -6.0 dBTP  song_band_d0.500.wav
   0.750     20.7      0.170    -17.1   -5.6 dBTP  song_band_d0.750.wav
   1.000     21.9      0.209    -17.1   -5.3 dBTP  song_band_d1.000.wav
wrote 5 files and sweep.csv to outdir
```

These full-band scores are high because most of the test file's level is the chord, and the
chord sits inside the 300–2000 Hz band. On music or noise with more energy outside the band,
band-mode files score only a few dB on the full-band envelope. To see the modulation in the
band you modulated, measure that band:

```sh
gamma40 sweep song.wav outdir/ --mode band --depths 0.1,0.25,0.5,0.75,1.0 --verify-band 300 2000
```

```
song.wav: band mode, 40 Hz measured on band 300-2000 Hz
   depth   snr_db  mod_index     LUFS   true peak  file
   0.100     10.2      0.049    -17.1   -6.5 dBTP  song_band_d0.100.wav
   0.250     17.9      0.125    -17.1   -6.3 dBTP  song_band_d0.250.wav
   0.500     24.6      0.274    -17.1   -6.0 dBTP  song_band_d0.500.wav
   0.750     28.8      0.458    -17.1   -5.6 dBTP  song_band_d0.750.wav
   1.000     31.4      0.661    -17.1   -5.3 dBTP  song_band_d1.000.wav
wrote 5 files and sweep.csv to outdir
```

`OUTDIR/sweep.csv` has one row per file. Its columns are `depth`, `snr_db`, `mod_index`, `lufs`,
`true_peak_dbfs`, `makeup_gain_db`, `peak_gain_db`, `total_gain_db`,
`loudness_target_missed`, and `file`. Each row is written as soon as its file is finished, so
if a sweep stops partway, the CSV still lists the files that were completed.

- `sweep` takes the same modulation options as `modulate`, except that `--depths` replaces
  `--depth` and `--layer-dbs` replaces `--layer-db`. The default mode is `band`.
- By default, each file is measured on its full-band envelope, so numbers from different modes
  use the same measurement. To measure only one band, use `--verify-band LO HI`. To measure
  another frequency, use `--verify-freq HZ`.
- In stems mode, `sweep` separates the input once and reuses the stems for every depth.
- In layer mode, depth has no effect because the noise bed is always fully modulated. Sweep the
  bed level instead:

  ```sh
  gamma40 sweep song.wav outdir_layer/ --mode layer --layer-dbs -30,-24,-18,-12 --verify-band 300 2000
  ```

  ```
  song.wav: layer mode, 40 Hz measured on band 300-2000 Hz
  layer_db   snr_db  mod_index     LUFS   true peak  file
     -30.0      0.4      0.005    -17.1   -6.3 dBTP  song_layer_-30dB.wav
     -24.0      1.6      0.011    -17.1   -6.3 dBTP  song_layer_-24dB.wav
     -18.0      5.7      0.030    -17.1   -6.3 dBTP  song_layer_-18dB.wav
     -12.0     12.9      0.093    -17.1   -6.0 dBTP  song_layer_-12dB.wav
  wrote 4 files and sweep.csv to outdir_layer
  ```

  The `depth` column is always `1`, and a `layer_db` column follows `lufs`.

## Modulation modes

All modes build one gain curve `g(t)` from the sample index and apply it identically to every
channel, so the modulation has the same phase on the left and right channels.

### full

```
y = x · g
```

The whole signal rises and falls. This mode gives the strongest envelope modulation for a given
depth and is the most audible. Use it as a reference point and for sham files.

### band

```
b = bandpass(x, LO, HI)
y = (x − b) + b · g
```

Only the `--band` range (default 300–2000 Hz) is modulated. The modulation leaves bass, kick
drums, and the top end unchanged, so the music keeps its weight and air. Choose this mode when
full modulation sounds too choppy. At depth 0 the output equals the input.

"Unchanged" describes the modulation step. With loudness matching on (the default), the whole
file, including the content outside the band, is then scaled by the printed makeup gain. On
pink noise that's roughly +0.5 dB at depth 0.5 and +0.8 to +1 dB at depth 1.0. To keep the
out-of-band content at exactly its original level, use `--no-match-loudness`.

### stems

```
y = Σ (targeted stems) · g + Σ (other stems)
```

Demucs separates the song into `vocals`, `drums`, `bass`, and `other`. The stems named by
`--stems` are modulated and all stems are summed back together. Choose this mode to modulate
particular instruments, for example sustained pads in `other`, and leave vocals untouched. It
needs the [stems extra](#optional-stems-mode). At depth 0 the output is the sum of the stems,
which is very close to, but not exactly, the input.

### layer

```
bed = bandpass(pink_noise, LO, HI) · g        (g at depth 1.0)
y   = x + bed
```

The music isn't modified at all. A band-limited pink-noise bed, fully modulated, is mixed under
it. The bed's integrated loudness, measured in the music's channel layout, is the music's
loudness plus `--layer-db`. The same mono bed is added to every channel. Choose this mode to
leave the music itself intact; `--layer-db` replaces depth as the strength control.

## The gain envelope

The gain `g` never exceeds 1 and never goes below `1 − d`, where `d` is the depth.

- **Sine** (`--waveform sine`, the default):

  ```
  g(t) = 1 − d · (1 − cos(2π f t)) / 2
  ```

  `g` swings smoothly between 1 and `1 − d`, starting at 1.

- **Square** (`--waveform square`): `g = 1 − d · s(t)`, with `s` switching between 0 (full
  level) and 1 (dipped). `--duty` is the fraction of each cycle spent at full level (default
  0.5). Each edge is a raised-cosine ramp of `--ramp-ms` milliseconds (default 1.0), centered
  on the nominal edge, so the file starts mid-ramp at `g = 1 − d/2`. `--ramp-ms 0` gives hard
  edges, which click audibly. The square wave puts more energy into the 40 Hz rhythm than a
  sine at the same depth, and it also adds harmonics at 80, 120, … Hz.

Depth 0 gives `g = 1` exactly, so the audio passes through unchanged.

### Dynamic depth

With `--depth-min X`, depth follows the input's short-term level: loud, dense passages get the
full `--depth` and quiet passages get as little as `X`. The level is measured in a 0.4 s window
and smoothed over 1 s. Levels at or above the track's 90th-percentile level map to `--depth`;
levels 6 dB or more below that (or below the 10th percentile, whichever is lower) map to `X`.
Use this to keep the modulation less exposed in quiet sections. Dynamic depth doesn't apply in
layer mode.

## Loudness matching and peak protection

After modulation, `gamma40` adjusts the level in two stages. Both use a single gain for the
whole file, so the waveform is never limited, compressed, or clipped.

1. **Loudness matching** (on by default). Modulation removes energy, so the result is quieter
   than the input. A *makeup gain* scales it back to the input's integrated loudness (ITU-R
   BS.1770, in LUFS). The target is always the input's own loudness, so the output is never
   louder than the input in LUFS.
1. **Peak protection** (always the last stage). If the true peak (measured with 4× oversampling)
   is above `--peak-ceiling` (default −1 dBTP), a *peak trim* turns the whole file down until it
   fits.

The printed gains are:

- `makeup`: the loudness-matching gain. It's 0 dB with `--no-match-loudness`.
- `peak trim`: the peak-protection gain, 0 dB or negative.
- `total`: makeup plus peak trim, the overall gain applied after modulation.

"Never louder" refers to integrated loudness (LUFS), which weights frequencies the way
BS.1770 specifies. Other level measures can differ slightly: for example, a band-mode file at
depth 1.0 can measure about 0.3 dB higher in RMS than the input with the same LUFS.

If the input has little headroom, for example a mastered track that already peaks near 0 dBFS,
the makeup gain would push the peaks over the ceiling. Peak protection wins: the file ends up
quieter than the input, and `modulate` prints a warning with the shortfall in LU. Either accept
the quieter file, or use a lower depth, band mode, or layer mode, which remove less energy.

With `--no-match-loudness`, only peak protection is applied. In full, band, and stems modes the
gain curve never exceeds 1, so the output is no louder than the input in LUFS. Layer mode adds
a noise bed, so without matching its output is louder by the bed's contribution (about
+0.04 LU at `--layer-db -20`).

`--peak-ceiling` above 0 dBTP can produce samples beyond full scale. Integer formats can't store
those without clipping, so `gamma40` refuses to write the file; use `--subtype FLOAT` or a
ceiling of 0 or lower.

Input shorter than 0.4 s (one loudness-measurement block) is rejected in every mode, because its
loudness can't be measured.

## The verifier

`verify`, `compare`, and `sweep` all use the same measurement. It measures a property of the
audio signal: how much of the audio's amplitude envelope fluctuates at the target frequency.

### Algorithm

1. Mix the channels to mono by averaging them.
1. Optional: with `--band LO HI`, apply a zero-phase band-pass filter.
1. Compute the amplitude envelope as the magnitude of the analytic signal (Hilbert transform).
1. Low-pass the envelope at 150 Hz, resample it to 1 kHz, and trim 50 ms from each end to drop
   edge transients.
1. Estimate the envelope's power spectral density (PSD) with Welch's method: Hann window,
   4-second segments, 50% overlap, which gives 0.25 Hz resolution. The PSD is corrected for the
   response of the 150 Hz low-pass filter.
1. Compute `snr_db` and `mod_index` from two bands of that PSD:
   - The *signal band*: the target frequency ±0.5 Hz (39.5–40.5 Hz for 40 Hz).
   - The *reference band*: the target ±10 Hz, excluding the target ±2 Hz (30–38 Hz and
     42–50 Hz for 40 Hz).

### What the numbers mean

`snr_db`
: The mean PSD in the signal band divided by the mean PSD in the reference band, in dB. It
  says how far the 40 Hz component stands above the envelope's neighboring frequencies.
  Unmodulated broadband audio scores about 0 dB. The score for a given depth varies a lot with
  the audio; see [What the score depends on](#what-the-score-depends-on).

`mod_index`
: The amplitude of the envelope's sinusoidal component at the target frequency, divided by the
  envelope's mean. The expected noise contribution in the signal band is subtracted first. For
  sine modulation of depth `d` on a steady carrier:

  ```
  mod_index = d / (2 − d)
  ```

  So depth 0.5 gives 0.333 and depth 1.0 gives 1.0. On real music, `mod_index` reads lower
  than this, because the music's own envelope also varies and because of the carrier effect
  described below.

### How much audio you need

`snr_db` is a statistical estimate. Longer audio makes it steadier, but doesn't raise its
expected value. On unmodulated pink noise, its standard deviation was about 1.7 dB at 10 s,
0.8 dB at 30 s, and 0.5 dB at 60 s. Measure at least 30 s, and preferably 60 s. Files shorter
than about 4.1 s produce a warning about degraded frequency resolution; files shorter than
1.1 s can't be measured.

### What the score depends on

The score depends strongly on the spectrum of the audio that carries the modulation (the
*carrier*), not only on the depth. It does so in two ways:

- **Envelope distortion.** Carrier energy near or below the modulation frequency doesn't carry
  a clean amplitude envelope, so the measured 40 Hz component is weaker. Sine modulation at
  depth 0.5 gives a `mod_index` of 0.333 on white noise, but about 0.29 on
  `gamma40.signals.pink_noise` and about 0.24 on pink noise with a true 1/f spectrum.
- **Envelope background.** The carrier's own random envelope fluctuations near 40 Hz set the
  reference level that `snr_db` is measured against. Pink noise has a much higher background
  than white noise, about 10–13 dB higher relative to its envelope mean. This is the larger of
  the two effects.

Measured `snr_db` for sine modulation at depth 0.5 in full mode, on 60 s of each carrier:

| Carrier | At 16 kHz | At 44.1 kHz |
| --- | --- | --- |
| White noise | 29 dB | 33 dB |
| Audio-band pink noise (`signals.pink_noise` high-passed at 20 Hz) | 21 dB | 22.4 dB |
| `gamma40.signals.pink_noise` (spectrum held flat below 20 Hz) | 19.1 dB | 20.4 dB |
| Pink noise with a true 1/f spectrum down to the lowest frequencies | 15.9 dB | 16.4 dB |

Measuring with `--band` looks only at that band of the audio. That removes most of the
envelope distortion and replaces the background with the background of that band.

What this means in practice:

- A score is comparable between versions of the same track, which is what `sweep` and
  `compare` are for. It isn't comparable across different tracks: the same depth scores
  differently on a bass-heavy song and on a bright one.
- Measure band-mode files with the band you modulated, using `--band` for `verify` and
  `compare` or `--verify-band` for `sweep`. The full-band score of a band-mode file mostly
  reflects how much of the track's level lies inside the band.

  ```sh
  gamma40 verify out_band.wav --band 300 2000
  ```

- Compare numbers only when they were measured the same way: same `--freq`, same `--band`.

### What the verifier doesn't measure

The verifier measures the audio, not any brain response. A high `snr_db` means that the audio's
loudness rises and falls 40 times per second; it says nothing about what happens in anyone who
listens to it.

## Hear the tradeoff

Stronger modulation is easier to measure and harder to listen to. To find where that tradeoff
sits for a particular song:

1. Pick a song of at least 30 s and run a sweep:

   ```sh
   gamma40 sweep song.wav sweep_band/ --mode band --depths 0.1,0.25,0.5,0.75,1.0
   ```

1. Open `sweep_band/sweep.csv` in a spreadsheet. Check that `snr_db` rises with depth and that
   `lufs` stays at the input's loudness.
1. Listen to the files in order from the lowest depth up. Note the first depth where the
   modulation becomes distracting, and the highest depth you would still listen to.
1. Repeat the sweep with other modes on the same song, and compare the `snr_db` you get at the
   highest tolerable setting in each:

   ```sh
   gamma40 sweep song.wav sweep_full/ --mode full
   gamma40 sweep song.wav sweep_stems/ --mode stems --stems other
   gamma40 sweep song.wav sweep_layer/ --mode layer --layer-dbs -30,-24,-18,-12
   ```

   The sweeps measure the full-band envelope by default, so the numbers for one song use the
   same measurement in every mode. Band-mode files score low on it when much of the song lies
   outside the band; add `--verify-band 300 2000` to see the modulated band itself.
1. Compare your favorite setting with the original directly:

   ```sh
   gamma40 compare song.wav sweep_band/song_band_d0.500.wav
   ```

## Make sham and control files

To compare against a file that is processed the same way but isn't modulated at 40 Hz, use a
nearby frequency such as 37 Hz:

```sh
gamma40 modulate song.wav sham.wav --mode full --depth 0.5 --freq 37
```

The sham file has the same mode, depth, and loudness as a 40 Hz file. Score it at both
frequencies:

```sh
gamma40 verify sham.wav --freq 37
gamma40 verify sham.wav --freq 40
```

It scores high at 37 Hz and low at 40 Hz. At 40 Hz the score can be well below 0 dB, because
the 37 Hz component falls inside the 40 Hz reference band. For an unprocessed control, use the
original file, or `--depth 0`, which passes the audio through the same loudness and peak stages
without modulating it.

## Chrome extension

The Chrome extension in `extension/` adds a 40 Hz amplitude modulation to `<audio>` and `<video>`
elements while they play, on the sites you turn it on for. It does the same thing to the audio
as `gamma40 modulate` with a sine envelope, but live and without writing a file. It's off on
every site until you turn it on, and it describes only what happens to the audio; like the rest
of this project, it makes no health claims.

The extension is plain JavaScript (Manifest V3) with no build step and no dependencies.

### Install the extension

1. Open `chrome://extensions` in Chrome.
1. Turn on **Developer mode** (top right).
1. Click **Load unpacked** and select the `extension/` folder of this repository.
1. Optional: pin **gamma40** from the extensions (puzzle) menu so its button stays in the
   toolbar.
1. Reload any tab that was already open: the extension can't see pages that were loaded
   before it was installed.

The content script is injected into every frame of every page, but on a site that is off it
only reads the settings and listens for changes: it creates no `AudioContext`, touches no media
element, and adds no page listeners.

### Use the popup

Click the **gamma40** toolbar button on a page with audio or video. The popup shows the site's
host name and these controls:

- **On for this site**: turns the modulation on or off for every page on this host, including
  players in embedded frames. Every site starts off. Turning a site off fades the modulation
  out within about 0.1 s; the audio keeps playing.
- **Depth** (0–100 %, default 40 %): how far the level dips on each 40 Hz cycle. You hear the
  change while you drag. Depth and mode apply to every site you've turned on.
- **Mode**: **Full** modulates the whole signal. **Band** (the default) modulates mainly the
  300–2000 Hz range and leaves bass and treble steady. See
  [How the extension processes audio](#how-the-extension-processes-audio).

How the popup saves settings:

- Depth and mode are saved 0.4 s after you stop changing them, so holding an arrow key on the
  slider writes once, not once per step. A pending change is saved when the popup closes.
- The site switch is saved at once. It reads the current site list just before writing, so
  sites turned on in another window in the meantime are kept.
- If a save fails, the popup puts the control back to the saved value, tells the page to use
  that value again, and shows **Couldn't save settings:** followed by the reason.
- All settings live in `chrome.storage.sync`, so they follow your Chrome profile. The site list
  is one storage item, and Chrome limits an item to 8 KB, which is room for a few hundred
  sites.

The status line under the controls tells you what the extension is doing on the page:

| Status | Meaning |
|---|---|
| Off for this site | The site isn't turned on. The extension doesn't touch the page. |
| Processing N media element(s) | N players on the page (all frames together) are being modulated. |
| No audio or video found on this page | The site is on, but there's no `<audio>` or `<video>` element with a source yet. Start playback and open the popup again. |
| Checking where the player's media comes from | The extension is checking that the player's media doesn't come from another site, or is waiting for the player to load the start of its media before it checks (see [How the extension processes audio](#how-the-extension-processes-audio)). The player isn't modulated yet. |
| Click anywhere on the page to start | Chrome hasn't allowed the page to start audio yet. Click or press a key on the page (in the player's frame, if it's embedded); the waiting players are then processed. |
| Can't process this player (cross-origin media) | The media comes from another site without CORS permission. Routing it through Web Audio would make it silent, so the extension leaves it alone and it plays unmodulated. |
| Can't process this player (its media source could not be checked) | The server never answered the extension's check of where the media comes from (three tries, about 22 s). The player is left alone and plays unmodulated; after 30 s the extension may check again the next time it looks at the player (a new load, a click on the page, or opening the popup). |
| Reload the page to use the extension here | No content script answered: the tab was open before the extension was installed or reloaded. |
| Can't run on this page | Chrome doesn't let extensions run here (`chrome://` pages, the Chrome Web Store, or `file://` pages without file access). |

A second line can add details, for example when one player is processed and another one is
skipped. Rarer messages cover a player that the page already routes through its own Web Audio
graph, a live stream (`srcObject`), and a player that switched to cross-origin media after it
was processed.

### How the extension processes audio

When you turn a site on, the content script creates one `AudioContext` per frame, takes each
media element's audio with `createMediaElementSource` (once per element), and sends it through
this graph:

```
source ──────────────► dryGain ──────────► speakers
source ─► bandpass ──► wetGain ──────────► speakers
lfo (40 Hz sine) ─► lfoDry ─► dryGain.gain
lfo (40 Hz sine) ─► lfoWet ─► wetGain.gain
```

Both paths always exist. Mode, depth, and on/off only move gain targets, with a 30 ms
exponential ramp, so changes don't click. With depth `d`:

- **Full**: `y = x · g`, with `g` swinging between `1 − d` and 1, the same sine envelope as the
  CLI's `--waveform sine`. The output is never louder than the input, sample by sample.
- **Band**: `y = c · (x − m(t) · bandpass(x))`, with `m(t)` swinging between 0 and `d`. Only
  the band-passed part dips.

Band mode in the browser differs from the CLI's `--mode band`:

- The CLI splits the band with a 4th-order zero-phase Butterworth filter and modulates the
  whole 300–2000 Hz band fully. The extension uses one 2nd-order band-pass biquad centred at
  775 Hz (Q ≈ 0.46), because a single biquad guarantees that, frequency by frequency, the
  output is never stronger than the input. That filter is only −3 dB at 300 and 2000 Hz, so
  the band edges are modulated less and some modulation reaches content outside the band.
- The browser has no limiter or peak protection after the graph, and band mode can push
  individual samples above the input where the band-passed signal has the opposite sign. So
  band mode scales its whole output by a trim `c = 10^(−3·d/20)`: 3 dB per unit of depth,
  1.2 dB at the default 40 %, and exactly 1 at depth 0. The trim only changes the overall level,
  not the modulation.

The trim is a measured bound for dense, full-scale programme material, not a guarantee. In the
round-trip test, hard-limited full-scale white noise (the worst realistic case found) peaked at
−0.27 dBFS in band mode at depth 0.4, against +0.93 dBFS without a trim. A signal constructed
against the band-pass filter still exceeded full scale by about +2.4 dB at depth 0.4, and naive
full-scale square and sawtooth waves at 1 kHz by about +0.3 dB. Full mode has the strict
guarantee: its gain never exceeds 1.

The automated round-trip test (`extension/test/run_roundtrip.py`, below) renders 60 s test
signals through the graph offline and scores them with `gamma40 verify`. At depth 0.5 it
measured:

| Signal, mode | snr_db | mod_index | Output level vs input |
|---|---|---|---|
| White noise, full | 33.4 dB | 0.332 | −2.3 dB |
| Pink noise, full | 22.2 dB | 0.315 | −2.3 dB |
| White noise, band, scored in band (300–2000 Hz) | 19.4 dB | 0.231 | −1.7 dB |
| Pink noise, band, scored in band | 18.5 dB | 0.235 | −2.1 dB |
| Steady chord, band, scored in band | 31.9 dB | 0.239 | −2.9 dB |
| CLI `--mode band` on the same white noise, scored in band | 21.5 dB | 0.299 | −0.1 dB |

So on broadband noise the browser's band mode scores about 2 dB lower in band than the CLI's,
with about 0.77 times its modulation index. At depth 0 the output equals the input sample for
sample, in both modes.

#### Which players are processed

A player is routed through Web Audio only when its audio is known to stay readable; otherwise
Web Audio would output silence. That means `blob:` and `data:` sources, media loaded in CORS
mode (the `crossorigin` attribute was present when the load started), and same-origin media.

A same-origin URL can redirect to another site, which makes the media unreadable without
changing its address. So before routing a same-origin player, the extension sends one small
request for the same URL: a same-origin-only `fetch` for the first byte (`Range: bytes=0-0`)
that is neither stored in nor served from Chrome's HTTP cache, so it doesn't make the player's
own request wait for it in the cache. The extension sends this check only once the player has
received the start of its own media (its metadata), so the player's own request goes first. If
an answer for the URL is already known, it is used at once. If the request is redirected to
another origin, the player is left alone and counted as cross-origin; if any response comes
back, the player is routed. There is one request per distinct media URL, repeated at most every
10 minutes per URL.

While the player is still loading and while the request is outstanding, the status says
**Checking where the player's media comes from**; the player plays normally, unmodulated. If
the server doesn't answer within 4 s, the extension tries again 5 s later, up to three times (about 22 s in all); after that it leaves
the player alone and the status says **Can't process this player (its media source could not
be checked)**. In the live test, with the server holding the check for 1.5 s, the player
reached `playing` 15–18 ms after it was inserted (three runs) and was routed when the answer
came; with a server that never answered, the player played normally throughout and was left
alone after the third try. In both cases the player's own request reached the server before
the check. With five of Chrome's six connections to the site already in use and a check that
was never answered, the player reached `playing` 20–35 ms after it was inserted, in three runs;
see [Limitations](#limitations). In the end-to-end test the request was not blocked by a page's
`Content-Security-Policy` (`connect-src 'none'`): the page's policy didn't apply to the content
script's request.

#### Players that are removed and come back

Single-page apps often remove players and insert new ones. About a second after a player is
removed from the page while paused or ended, the extension takes down its audio graph and keeps
only the small source node, so a page that swaps hundreds of players doesn't accumulate graphs.
In the live test, after 33 swaps no graph was left and a settings change updated only the
graphs of players still on the page. A player that is removed but keeps playing keeps its
graph. If a taken-down player plays again or is put back into the page, the graph is rebuilt
before its audio starts; if the `AudioContext` isn't running at that moment, the player is
connected straight to the output, unmodulated, and switched to a new graph as soon as the
context runs.

#### When the extension is turned off or removed

If you disable, reload, or remove the extension, players in open tabs stay routed through Web
Audio (Chrome can't undo that), but within about 2 seconds the content script fades the
modulation to depth 0, so the audio plays unchanged until you reload the page. The end-to-end
test removed the extension while a page was playing: the content script reacted 1.2 s later,
every gain was back at its neutral value, and playback continued.

### Test the extension

The tests need Node 22 and Google Chrome; the browser tests run Chrome headless with a
throwaway profile and never touch your own profile. Run them from the repository root.

- Unit tests of the graph, controller, and popup logic, with fakes (119 tests, about a second):

  ```sh
  node --test extension/test/*.test.js
  ```

- Round trip: renders test signals through the real graph in an `OfflineAudioContext` and
  scores them (96 checks, about 45 seconds):

  ```sh
  .venv/bin/python extension/test/run_roundtrip.py
  ```

- Live test: runs the real controller and popup against real `<audio>` elements with a fake
  `chrome` object, records the controller's actual output in real time, and scores it (206
  checks, about 3 minutes). Each test page is served from its own local origin, so the pages
  don't compete for Chrome's 6 connections per host. It covers a site that is off, turning it
  on, depth changes through both settings paths, toggling while playing, players swapped by
  single-page apps, cross-origin media with and without CORS, redirects and the redirect check
  (including a server that never answers, and a site with only one free connection), a
  `crossorigin` attribute added late, taking down and restoring removed players, a
  blocked-autoplay start and a suspended context that wait for a real click, a cross-origin
  iframe, and every popup control and status line:

  ```sh
  .venv/bin/python extension/test/run_live.py --keep /tmp/gamma40-live
  ```

  `--keep` saves the recordings, the test media, and popup screenshots in light and dark mode
  to that folder, plus `requests.json` and `conns.json`, the server's log of every media request
  and connection. In the live test, full mode at depth 0.5 on white noise scored 33.8 dB with
  `mod_index` 0.333 (theory: 0.333); turning the site off left the audio unmodulated (0.1 dB)
  and at the dry level within 0.001 dB while it kept playing.

- End to end: loads the real unpacked extension into headless Chrome through the DevTools
  protocol, opens its real popup with the toolbar action, turns a test page on and off, checks
  the content script's state, the status messages and the redirect check (also on a page with
  a strict Content Security Policy), and finally removes the extension while the page plays
  (24 steps, about 12 seconds):

  ```sh
  .venv/bin/python extension/test/run_e2e.py
  ```

`.venv/bin/pytest` runs all of these too; see [Development](#development).

### Check the extension by hand

On a plain `<audio>` page:

1. With the virtual environment activated, make a test page with 30 s of pink noise and serve
   it over HTTP (the extension doesn't process `file://` pages):

   ```sh
   mkdir -p /tmp/g40page && cd /tmp/g40page
   python -c "from gamma40 import audio_io, signals; audio_io.write_audio('noise.wav', signals.pink_noise(30 * 44100, 44100), 44100)"
   printf '<audio src="noise.wav" controls loop></audio>\n' > index.html
   python -m http.server 8000
   ```

1. Open `http://localhost:8000` and start playback. Open the popup: it says **Off for this
   site** and the noise sounds unchanged.
1. Turn **On for this site** on while the noise plays, and listen closely at that moment. The
   audio moves from Chrome's normal output into the `AudioContext`, which adds about 30 ms of
   latency; listen for a gap, a click, or a jump in level. No automated test measures this
   instant. Then the status changes to **Processing 1 media element(s)** and you hear a fast,
   even flutter.
1. Drag **Depth** between 0 % and 100 %: the flutter follows while you drag, and at 0 % the
   noise sounds exactly as it did with the site off.
1. Switch between **Full** and **Band**: band mode leaves the low rumble and the hiss steady.
1. Turn the site off while it plays: the flutter fades out and playback doesn't stop.
1. Turn it on again, then disable the extension on `chrome://extensions` while the noise
   plays: within about 2 seconds the flutter stops and playback continues.
1. Reload the page and start playback again: the site is still on, and the popup again says
   **Processing 1 media element(s)**.

On YouTube:

1. Open a video and start it. Open the popup: **Off for this site**.
1. Turn the site on. The status says **Processing 1 media element(s)** and the modulation is
   audible. If it says **Click anywhere on the page to start**, click the video once.
1. Change depth and mode while the video plays, then turn the site off and on again. Playback
   must not pause, stutter, or click.
1. Click another video without reloading the page (YouTube swaps the player in place). The new
   video is modulated too, and the popup still counts one element.
1. Check that YouTube's own volume slider and mute button still work.
1. Watch for lip sync. Routing audio through Web Audio adds the `AudioContext`'s output latency
   (about 30–40 ms in the headless test), which is usually not noticeable.
1. Turn the site off and confirm that the audio is back to normal.

### Limitations

- **DRM-protected players.** Players that use Encrypted Media Extensions (many paid streaming
  services) may not route through `createMediaElementSource`, and then they play unmodulated or
  go silent while routed. The fallback that would handle them, capturing the tab with
  `chrome.tabCapture` in an offscreen document, is not implemented.
- **Cross-origin media without CORS** is left alone and plays unmodulated, including media
  behind a same-origin URL that redirects to another site. Routing it through Web Audio would
  make it silent: the live test measured exactly zero output for such elements routed by hand.
- **The redirect check on a busy HTTP/1.1 site.** Chrome opens at most 6 HTTP/1.1 connections
  to one host, shared by all your tabs, and a playing player keeps one of them while it plays.
  Because the check waits until the player has received the start of its own media, starting
  a player isn't delayed when only one connection is free and the server never
  answers the check: in a standalone test with five other open connections, the player started
  after 12–14 ms (it took 4.0 s when the check went first), and the live test's regression
  scenario measured 20–35 ms. One case remains: a player with `preload="metadata"` that you
  start later. After loading the metadata Chrome frees the player's connection, the check can
  take it, and when the check isn't answered the player's next request waits for the check's
  4 s timeout. In a standalone test with `play()` 1.5 s after insertion, that request reached
  the server about 4.0 s after insertion instead of about 1.5 s; playback still started at once
  because the start of the file was already buffered, so an audible stall wasn't demonstrated
  either way. The live test reproduces this case and reports it without a pass/fail criterion
  (the request arrived 4.0 s after insertion). When all six connections are busy, the check can't be sent at all; after three
  tries the player is left alone and plays unmodulated. The limit doesn't apply to HTTP/2 or
  HTTP/3 connections (not measured here).
- **Media switched to a cross-origin source after processing.** Once an element is routed
  through Web Audio it can't be un-routed. If it later loads cross-origin media without CORS,
  it goes silent until you reload the page; the popup says so.
- **A `crossorigin` attribute added before the extension first sees the player.** The
  extension decides from the attribute as it was when the current media started loading. It
  records that at every new load it sees, but if the page added the attribute after the load
  started and before the extension first looked at the player, the extension can mistake a
  non-CORS load for a CORS one. Such a player goes silent until the next load or a reload.
- **The page's own Web Audio.** If a page already routes a player through its own
  `createMediaElementSource`, the extension skips that player. If the extension got there first,
  the page's own call throws, and whatever the page wanted to do with that audio (for example a
  visualizer or an equalizer) may stop working on a site you've turned on.
- **Elements outside the page.** Media elements that are never attached to the document
  (`new Audio(url).play()`) aren't seen. Media in shadow roots that are attached after the
  page loads is found on the next scan, which happens when you click or press a key on the page
  (at most once a second) or open the popup.
- **Pages open before installation** need a reload, and so does every open tab after you reload
  or update the extension; until then the popup says **Reload the page to use the extension
  here**.
- **`file://` pages are never processed.** Media on a local file counts as cross-origin for
  Web Audio. Serve the folder with a local HTTP server instead, for example
  `python -m http.server`.
- **Each frame needs its own user activation.** A player in an embedded frame starts only
  after a click or key press inside that frame (or after the page has already started audio
  there); until then the popup says **Click anywhere on the page to start**.
- **Live streams** (`srcObject`, for example a `MediaStream` from a camera or a call) are left
  alone.
- **No peak protection or loudness matching.** Unlike the CLI, the extension has no limiter
  and doesn't compensate the level. Full mode can never exceed the input, sample by sample.
  Band mode stays under full scale on dense, hot programme material thanks to its trim, but
  signals built against the filter, or loud square and sawtooth waves around 1 kHz, can still
  clip (see [How the extension processes audio](#how-the-extension-processes-audio)). Both
  modes make the audio quieter on average: about 2.3 dB in full mode at depth 0.5, and 1.7 to
  2.9 dB in band mode at depth 0.5, depending on the material.
- **Turning a site off doesn't unhook players.** Until you reload the page, players that were
  processed keep flowing through Web Audio at depth 0. The live test measured that output at the
  dry level within 0.001 dB, and no sample differed from the dry signal by more than 2 × 10⁻⁵.
- **Band mode is gentler than the CLI's band mode** on broadband material; see the table in
  [How the extension processes audio](#how-the-extension-processes-audio).
- **Storage.** All turned-on sites share one `chrome.storage.sync` item of at most 8 KB, which
  holds a few hundred host names. Beyond that, turning on another site fails with **Couldn't
  save settings**.
- **The popup needs its toolbar button.** The extension has only the `activeTab` permission,
  so it learns the tab's address when you click its button. Opening `popup.html` as an
  ordinary tab shows **Can't run on this page**.
- **Tested in headless Chrome only.** The automated tests measure what comes out of the
  extension's audio graph. They don't check real speakers, real sites, DRM players, or
  Bluetooth latency; use the hand check lists above for that.

## Development

Run every command in this section from the repository root.

### Virtual environments

The project uses two virtual environments:

- `.venv` (a symlink to `.venv.nosync`): the runtime dependencies (numpy, scipy, soundfile,
  pyloudnorm) and pytest, without Demucs. The test suite runs here.
- `.venv-stems.nosync`: the same, plus Demucs and torch, with `gamma40` installed in editable
  mode. Use it to run stems mode for real.

Both names end in `.nosync` so that iCloud Drive doesn't sync them; see
[If the repository is in an iCloud-synced folder](#if-the-repository-is-in-an-icloud-synced-folder).

Install the development extra into `.venv`:

```sh
uv pip install --python .venv/bin/python -e ".[dev]"
```

### What the tests need

- **Python tests**: only `.venv`. They use synthetic signals. Stems-mode tests use a fake
  separator, so they don't need Demucs; the one test that runs the real model is skipped when
  Demucs isn't installed.
- **ffmpeg** on your `PATH` for the M4A/AAC decoding tests. Without it, those tests are skipped.
- **Node 22** for the extension's unit tests. Without `node`, that test is skipped.
- **Google Chrome** for the browser tests (round trip, live, and end to end). They run Chrome
  headless with a throwaway profile and never touch your own profile. Without Chrome, they're
  skipped.

### Run the tests

Run the fast suite while you work. It includes the extension's Node unit tests (through
`tests/test_extension_node.py`) and leaves out the tests that drive Chrome. It takes about
30 seconds:

```sh
.venv/bin/pytest -m "not browser"
```

Run the full suite before you commit. It adds the three Chrome-driven tests and takes a little
over 4 minutes, most of it the live test, which records audio in real time:

```sh
.venv/bin/pytest
```

To see a browser test's full report, run its runner directly. Each prints a table of checks and
ends with a `RESULT:` line:

```sh
node --test extension/test/*.test.js                   # unit tests, about 1 s
.venv/bin/python extension/test/run_roundtrip.py       # 96 checks, about 45 s
.venv/bin/python extension/test/run_live.py            # 206 checks, about 3 minutes
.venv/bin/python extension/test/run_e2e.py             # 24 steps, about 12 s
```

`run_live.py` also takes these options:

- `--keep DIR` keeps the recordings, test media, popup screenshots, and the server's request and
  connection logs in `DIR`.
- `--pages LIST` runs only some test pages, for example `--pages j,j5,probectl,popup`.
- `--analyse-only DIR` re-scores a folder written earlier with `--keep`, without Chrome.
- `--rec SECONDS` changes the length of each scored recording (default 26).

See [Test the extension](#test-the-extension) for what each runner checks.

### Regenerate the extension's icons

A standard-library script draws the icons in `extension/icons/`. After you change it, run it
again and commit the new PNG files; a test checks that the committed icons match the script:

```sh
.venv/bin/python extension/icons/make_icons.py
```

### Run stems mode with the real model

```sh
.venv-stems.nosync/bin/gamma40 modulate song.wav out_stems.wav --mode stems --stems other
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
