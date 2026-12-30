# Turn a transcript into SRT subtitles

Give Ciada the sound of a video and its script, and it writes the subtitle file. It runs on your computer, and nothing is uploaded.

## In your browser

Add the recording and its script in the [demo](https://ciada.dev/demo/#own), press Align, and download the SRT file.

## From a terminal

```sh
pip install ciada
ciada talk.mp3 script.txt en -o talk.srt
```

The script is a plain text file with the words in the order they are said. For a video, take the sound out first:

```sh
ffmpeg -i video.mp4 talk.mp3
```

## What it writes

```text
1
00:00:01,196 --> 00:00:05,251
The Internet combines elements of both
mass and interpersonal communication.
```

A new subtitle begins after a sentence, at a pause of 0.7 seconds, or when the last one is full: two lines of 42 letters, or six seconds.

## Captions that light up word by word

WebVTT has room for the time of every word. A player that supports it can highlight each word as it is said.

```sh
ciada talk.mp3 script.txt en -o talk.vtt
```

```text
WEBVTT

00:00:01.196 --> 00:00:05.251
The <00:00:01.313>Internet <00:00:01.696>combines <00:00:02.198>elements …
```

## When the script and the video differ

In recordings longer than 30 seconds, passages that were never read get no subtitle, and speech that is not in the script is skipped. If the script belongs to another recording, `ciada` says so.

## Many videos

`ciada.align_each` works through a list, several at a time. [The docs](https://ciada.dev/docs/#many-recordings) have an example.
