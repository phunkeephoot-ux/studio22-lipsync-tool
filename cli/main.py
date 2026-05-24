#!/usr/bin/env python3
"""
LipSync Tool CLI

Usage examples:
  python -m cli.main generate artist.jpg song.mp3 --type trap_rap
  python -m cli.main generate artist.jpg song.mp3 --type rnb_female --bpm 88.5
  python -m cli.main analyze song.mp3
  python -m cli.main genres
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

# Project root on path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.audio.analyzer import AudioAnalyzer
from src.audio.segmenter import AudioSegmenter
from src.lipsync.genre_profiles import GENRE_PROFILES, SONG_TYPE_LABELS
from src.lipsync.prompt_engine import PromptEngine
from src.lipsync.sequence_builder import SequenceBuilder
from src.api.higgsfield_client import HiggsfieldClient
from src.video.assembler import VideoAssembler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("lipsync.cli")


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #

def cmd_genres(args) -> None:
    """List all supported song types."""
    print("\n🎵 Supported Song Types\n")
    print(f"{'ID':<22} {'Label':<28} {'BPM Range':<12} {'Intensity'}")
    print("─" * 75)
    for key, label in SONG_TYPE_LABELS.items():
        p = GENRE_PROFILES[key]
        print(
            f"{key:<22} {label:<28} "
            f"{p.bpm_typical[0]}-{p.bpm_typical[1]:<7}  {p.intensity_label()}"
        )
    print()


def cmd_analyze(args) -> None:
    """Analyze audio file and print BPM + duration."""
    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"❌ Audio file not found: {audio_path}")
        sys.exit(1)

    print(f"\n🎵 Analyzing: {audio_path.name}")
    analyzer = AudioAnalyzer()
    analysis = analyzer.analyze(audio_path)

    print(f"\n  BPM:        {analysis.bpm:.1f}  (confidence: {analysis.bpm_confidence:.0%})")
    print(f"  Duration:   {analysis.duration:.1f}s  ({analysis.duration / 60:.1f} min)")
    print(f"  Beats:      {len(analysis.beat_times)}")
    print(f"  Peaks:      {len(analysis.dynamic_peaks)}")
    print(f"  BPM range:  {analysis.suggested_bpm_range[0]}–{analysis.suggested_bpm_range[1]}")
    print()

    segmenter = AudioSegmenter()
    segments = segmenter.segment(analysis)
    print(f"  Clip segments: {len(segments)} × ~4 s each")

    engine = PromptEngine()
    if args.type:
        prompts = engine.build_prompts(analysis, segments, args.type)
        print(f"\n  Sample prompt (clip 1):")
        print(f"  {prompts[0].positive_prompt[:200]}…")
        print(f"\n  Motion bucket: {prompts[0].motion_bucket}")
    print()


async def _run_generation(args) -> None:
    """Async core for cmd_generate."""
    image_path = Path(args.image)
    audio_path = Path(args.audio)

    for p, label in [(image_path, "Image"), (audio_path, "Audio")]:
        if not p.exists():
            print(f"❌ {label} file not found: {p}")
            sys.exit(1)

    api_key = os.environ.get("HIGGSFIELD_API_KEY", "")
    if not api_key and not args.dry_run:
        print("❌ HIGGSFIELD_API_KEY environment variable not set.")
        print("   Get your key at https://higgsfield.ai")
        print("   Tip: run with --dry-run to preview all prompts without an API key.")
        sys.exit(1)

    if args.type not in GENRE_PROFILES:
        print(f"❌ Unknown song type: '{args.type}'")
        print("   Run: python -m cli.main genres")
        sys.exit(1)

    output_path = Path(args.output) if args.output else Path("lipsync_output.mp4")
    work_dir = output_path.parent / f".lipsync_{output_path.stem}"
    clips_dir = work_dir / "clips"

    print(f"\n🎬 LipSync Tool — Studio 22 Phunkee Phoot Productions")
    print(f"   Image:     {image_path.name}")
    print(f"   Song:      {audio_path.name}")
    print(f"   Type:      {SONG_TYPE_LABELS[args.type]}")
    print(f"   Output:    {output_path}\n")

    # 1. Analyze
    print("1/5  🎵 Analyzing audio…")
    analyzer = AudioAnalyzer()
    analysis = analyzer.analyze(audio_path, override_bpm=args.bpm)
    print(f"     BPM: {analysis.bpm:.1f}  Duration: {analysis.duration:.1f}s")

    # 2. Segment
    print("2/5  ✂️  Segmenting…")
    segmenter = AudioSegmenter()
    segments = segmenter.segment(analysis)
    print(f"     {len(segments)} clips × ~4 s")

    # 3. Prompts
    print("3/5  ✍️  Building lip-sync prompts…")
    engine = PromptEngine()
    prompts = engine.build_prompts(analysis, segments, args.type)

    if args.dry_run:
        print(f"\n{'─'*70}")
        print(f"  DRY RUN — {len(prompts)} clip prompts for Nano Banana Pro 2")
        print(f"{'─'*70}\n")
        for p in prompts:
            peak_tag = " 🔥 PEAK" if any(
                kw.lower()[:10] in p.positive_prompt.lower()
                for kw in ["explosive", "burst", "throws", "maximum"]
            ) else ""
            print(f"Clip {p.segment_index+1:02d} [{p.start:.1f}s – {p.end:.1f}s]  "
                  f"bucket={p.motion_bucket}{peak_tag}")
            print(f"  ▶ {p.positive_prompt[:200]}…")
            print()
        print(f"[Dry run complete — {len(prompts)} clips, no API calls made]\n")
        print(f"To generate for real, set HIGGSFIELD_API_KEY and remove --dry-run")
        return

    # 4. Generate
    done_count = [0]
    total = len(prompts)

    def progress(done: int, n: int, msg: str) -> None:
        done_count[0] = done
        bar = "█" * int(done / n * 30) + "░" * (30 - int(done / n * 30))
        print(f"\r4/5  🎬 [{bar}] {done}/{n}", end="", flush=True)

    print(f"4/5  🎬 Generating {total} clips with Nano Banana Pro 2…")
    async with HiggsfieldClient(api_key=api_key) as client:
        builder = SequenceBuilder(
            client=client,
            image_path=image_path,
            output_dir=clips_dir,
            max_concurrent=args.concurrent,
        )
        clips = await builder.build(prompts, progress_cb=progress)
    print()

    failed = [c for c in clips if c.status == "failed"]
    if failed:
        print(f"     ⚠️  {len(failed)} clips failed — will use placeholder frames")

    # 5. Assemble
    print("5/5  🔧 Assembling final video…")
    assembler = VideoAssembler()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    assembler.assemble(
        clips=[c.video_path for c in clips],
        clip_durations=[p.duration_seconds for p in prompts],
        audio_path=audio_path,
        output_path=output_path,
    )
    print(f"\n✅ Done!  {output_path}  ({output_path.stat().st_size / 1e6:.1f} MB)\n")


def cmd_generate(args) -> None:
    asyncio.run(_run_generation(args))


# --------------------------------------------------------------------------- #
# Arg parser
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lipsync",
        description="Music Video Lip-Sync Tool — Studio 22 Phunkee Phoot",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # genres
    sub.add_parser("genres", help="List supported song types").set_defaults(func=cmd_genres)

    # analyze
    p_analyze = sub.add_parser("analyze", help="Analyze audio BPM and segment count")
    p_analyze.add_argument("audio", help="Audio file path")
    p_analyze.add_argument("--type", choices=list(GENRE_PROFILES.keys()),
                           help="Show sample prompt for this song type")
    p_analyze.set_defaults(func=cmd_analyze)

    # generate
    p_gen = sub.add_parser("generate", help="Generate full lip-sync music video")
    p_gen.add_argument("image", help="Artist photo (jpg/png/webp)")
    p_gen.add_argument("audio", help="Song file (mp3/wav/flac/m4a)")
    p_gen.add_argument(
        "--type", "-t",
        choices=list(GENRE_PROFILES.keys()),
        required=True,
        help="Song type (run 'genres' to list)",
    )
    p_gen.add_argument("--bpm", type=float, default=None,
                       help="Override auto-detected BPM")
    p_gen.add_argument("--output", "-o", default=None,
                       help="Output file path (default: lipsync_output.mp4)")
    p_gen.add_argument("--concurrent", type=int, default=3,
                       help="Max concurrent Higgsfield jobs (default: 3)")
    p_gen.add_argument("--dry-run", action="store_true",
                       help="Print prompts only — skip API calls")
    p_gen.set_defaults(func=cmd_generate)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
