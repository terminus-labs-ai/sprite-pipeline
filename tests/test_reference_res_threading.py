"""sprite-pipeline-80 AC3-r1: the stills call sites thread the project's
`drive.resolution` into `stills.guide` (cli.py:240) and `stills.reanchor`
(cli.py:257).

Those two arguments are the only way the project's drive resolution reaches
the floor rule of the stills stage; the rule itself is asserted in
test_tunables_yaml (test_r6d, test_r6e) and the still preparation hands the
same project value to `stills.anchor`. Deleting `p.drive.resolution` at either
site restores the module default (`stills.DRIVE_RES`, 704), so the observable
is a project whose resolution is not 704: the guide and the re-anchored still
land on the floor line of the project's resolution and not on the default's.

Fixture: examples/isometric with `drive.resolution: 800`,
`sprite.frame_size: 1152` (a frame above the resolution, where the rule's
`max(frame_size, reference_res)` canvas is the frame and the shift is
`(1152 - reference_res) // 2` rows) and `directions.generate: [s, se]`. At
those numbers the floor line is 601.555556 rows at 800 and 636.222222 at the
704 default — 34.666667 rows apart, so an image placed at one reference
resolution is never the image placed at the other.

The stage runs through the real `go` entry point, twice, with `approve`
between the runs: run 1 ends at the FR 8 `s` stop after guiding, editing and
re-anchoring `s`; run 2 finds `s` approved and guides, edits and re-anchors
`se` from it. Blender is faked at subprocess.run and the ComfyUI edit at its
`--copy-to` destination; `cli.render_mannequin` plans its guide render on a
stand-in project at `Path.cwd()`, so the runs hold the process cwd for their
duration while `subprocess.run` is faked — the shape of
tests/test_arm_drop.py's r1 test.

No network, GPU, real Blender or real ComfyUI; everything is written under one
temporary directory that is removed afterwards.
"""
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import mannequins
import yaml
from PIL import Image
from test_review import TINY_PNG

from sprite_pipeline import cli, metrics, project, stills

ROOT = Path(__file__).resolve().parent.parent

# the fixture's drive keys: a resolution that is not the 704 default the two
# call sites fall back to
RESOLUTION = 800
FRAME_SIZE = 1152
DIRS = ("s", "se")
# the canonical test mannequin's reference-res floor row per direction
FLOOR_Y = {d: mannequins.DIRS[d]["floor_y"] for d in DIRS}
# the edit canvas and the centre-crop row of the animate mapping, (1024-832)/2
CANVAS_W, CANVAS_H, CROP_Y = 832, 1024, 96
# the faked edit's figure: its own colours, so its raw output and the run's
# stills can never be mistaken for a guide render
EDIT_CORNER, EDIT_FIGURE = (5, 160, 15), (200, 60, 120)


def rule_floor_y(floor_y, reference_res):
    """FR 14's floor line on the edit canvas, written from the rule and not
    from `stills`: the reference-res floor row shifts by
    `(canvas - reference_res) // 2` with `canvas = max(frame_size,
    reference_res)`, and the animate workflow's mapping (centre crop from row
    96, then scale by 832 / frame_size) is undone: x 832 / frame_size + 96."""
    canvas = max(FRAME_SIZE, reference_res)
    return (floor_y + (canvas - reference_res) // 2) * CANVAS_W / FRAME_SIZE + CROP_Y


def raw_edit():
    """The faked edit's raw output on the edit canvas: one figure 400 px tall
    and 200 wide, feet 10 px from the bottom edge. The same frame for every
    direction, so the only thing a re-anchor can change is where it lands."""
    return mannequins.pose_frame(CANVAS_W, CANVAS_H, body_h=400, body_w=200,
                                 feet_from_bottom=10, corner=EDIT_CORNER,
                                 colour=EDIT_FIGURE)


class _Ok:
    """The result a faked subprocess.run hands back: exit 0, no output."""

    returncode = 0
    stdout = ""
    stderr = ""


class ThreadingFixture(unittest.TestCase):
    """The example project at `drive.resolution: 800` on `frame_size: 1152`,
    `generate: [s, se]`, with `go`'s stills stage runnable on fakes."""

    def setUp(self):
        self._work = tempfile.TemporaryDirectory()
        self.addCleanup(self._work.cleanup)
        self.tmp = Path(self._work.name)
        base = self.tmp / "isometric"
        shutil.copytree(ROOT / "examples" / "isometric", base)
        (base / "anims").mkdir(parents=True, exist_ok=True)
        (base / "anims" / "ual.glb").write_bytes(TINY_PNG)
        (base / "stills").mkdir(parents=True, exist_ok=True)
        mannequins.standing_still().save(base / "stills" / "courier.png")
        mannequins.register(TINY_PNG, glb_name="ual.glb")
        self.project_path = base / "project.yaml"
        doc = yaml.safe_load(self.project_path.read_text())
        doc["drive"] = {**(doc.get("drive") or {}), "resolution": RESOLUTION}
        doc["sprite"] = {**doc["sprite"], "frame_size": FRAME_SIZE}
        doc["directions"] = {"generate": list(DIRS), "mirror": {}}
        self.project_path.write_text(yaml.safe_dump(doc))
        self.base = base
        self.out = base / "out" / "courier"
        self.master = self.out / "master"
        self.proj = project.load_project(self.project_path)
        self.profile = project.anchor_profile(self.proj)
        self._runs = 0
        self._old_run = subprocess.run
        self.addCleanup(self._restore_run)

    def _restore_run(self):
        subprocess.run = self._old_run

    # ------------------------------------------------------------ the run

    def run_stills(self):
        """Run the stills stage over the fixture through the real CLI, twice,
        with the real `approve` between the runs (the two-stop build of
        tests/test_s_stop.py), and return their joined output:

        - run 1 ends at the FR 8 `s` stop, having anchored the still and
          guided, edited and re-anchored `s`;
        - `approve` records the guided `s`, the command that stop prints;
        - run 2 finds the `s` stop passed and guides, edits and re-anchors
          `se` from the guided `s`, stopping at the full review stop.

        So `master/s.guide.png` and `master/s.png` come from run 1 and
        `master/se.guide.png` and `master/se.png` from run 2 — the two call
        sites under test each run for both directions."""
        out = [self._cli("go", str(self.project_path))]
        self.assertIn("[courier/s] direction edit", out[0])
        self.assertIn("[courier] s review sheet", out[0])
        out.append(self._cli("approve", str(self.project_path), "courier"))
        self.assertIn("approved", out[1])
        out.append(self._cli("go", str(self.project_path)))
        self.assertIn("[courier/se] direction edit", out[2])
        self.assertIn("[courier] review sheet", out[2])
        return "\n".join(out)

    def _cli(self, *argv):
        """One CLI run: isolated config home, cwd held for
        `cli.render_mannequin`'s stand-in project, every subprocess faked."""
        self._runs += 1
        old_home = os.environ.get("SPRITE_PIPELINE_HOME")
        old_cwd = os.getcwd()
        old_argv = list(sys.argv)
        os.environ["SPRITE_PIPELINE_HOME"] = str(self.tmp / f"home{self._runs}")
        subprocess.run = self._fake_subprocess
        try:
            os.chdir(self.tmp)
            sys.argv = ["sprite-pipeline"]
            buf, err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf), redirect_stderr(err):
                code = cli.main(list(argv))
            out = buf.getvalue() + err.getvalue()
        finally:
            sys.argv = old_argv
            os.chdir(old_cwd)
            subprocess.run = self._old_run
            if old_home is None:
                os.environ.pop("SPRITE_PIPELINE_HOME", None)
            else:
                os.environ["SPRITE_PIPELINE_HOME"] = old_home
        self.assertEqual(code, 0, out)
        return out

    def _fake_subprocess(self, argv, **kwargs):
        argv = [str(a) for a in argv]
        joined = " ".join(argv)
        if "render_drive.py" in joined:
            self._produce_render(argv[argv.index("--") + 1:])
        elif "sprite_pipeline.comfy" in joined and " edit" in joined:
            dst = Path(argv[argv.index("--copy-to") + 1])
            dst.parent.mkdir(parents=True, exist_ok=True)
            raw_edit().save(dst)
        elif "cutout" in joined:
            out = Path(argv[argv.index("--out") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"keyed")
        elif argv[0] == "ffmpeg":
            dst = Path(argv[-1])
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"drive")
        return _Ok()

    def _produce_render(self, rest):
        """The faked guide render: the stub mannequin of the facing direction,
        at the resolution the plan names."""
        d = mannequins.FACING_DIRS[rest[3]]
        frames = Path(rest[2])
        frames.mkdir(parents=True, exist_ok=True)
        res = int(next(a[4:] for a in rest if a.startswith("res=")))
        mannequins.tpose_render(**mannequins.DIRS[d], resolution=res).save(
            frames / "f0001.png")

    # -------------------------- the expected placements: the very same two
    # -------------------------- callers, on the very same inputs, at a
    # -------------------------- named reference resolution (the placed
    # -------------------------- image is the only observable here, since
    # -------------------------- subprocess.run fakes argv, not arguments)

    def _place(self, kind, d, reference_res, src_image, tag):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        tmp = Path(work.name)
        src = tmp / f"{tag}-src.png"
        src_image.save(src)
        dst = tmp / f"{tag}-{d}-{reference_res}.png"
        getattr(stills, kind)(src, dst, FRAME_SIZE, self.profile, d,
                              reference_res)
        return dst

    def guide_expected(self, d, reference_res):
        """The guide placed at `reference_res`. Its render is the one the
        run's guide plan names: `cli.render_mannequin` builds its stand-in
        project at the drive defaults, so the guide render arrives at 704
        whatever the project's resolution (that is production behaviour,
        pinned by tests/test_arm_drop.py) — while the placement's
        `reference_res` is the project's, the argument under test."""
        return self._place("guide", d, reference_res,
                           mannequins.tpose_render(**mannequins.DIRS[d]),
                           "guide")

    def reanchor_expected(self, d, reference_res):
        return self._place("reanchor", d, reference_res, raw_edit(), "reanchor")

    def _pixels(self, path):
        return Image.open(path).convert("RGB").tobytes()

    def assert_placed_at(self, got_path, kind, d):
        """The run's file is byte-for-byte the placement of the run's own
        input at the project resolution — and the placement at the 704
        default the call site falls back to is a different image, so the pin
        can only be satisfied by the threaded value."""
        place = {"guide": self.guide_expected,
                 "reanchor": self.reanchor_expected}[kind]
        self.assertEqual(self._pixels(got_path),
                         self._pixels(place(d, RESOLUTION)),
                         f"{got_path.name} is not stills.{kind} placed at "
                         f"reference_res {RESOLUTION}")
        self.assertNotEqual(self._pixels(got_path),
                            self._pixels(place(d, 704)),
                            f"GUARD: stills.{kind} places the same image at "
                            f"{RESOLUTION} and at 704, so this pin cannot see "
                            f"the threading")


class TestGuideCallSiteThreadsTheResolution(ThreadingFixture):
    """cli.py:240 — `stills.guide(render, guide, p.sprite.frame_size, profile,
    d, p.drive.resolution)`."""

    def test_r1_the_s_guide_is_placed_at_the_project_resolution(self):
        self.run_stills()
        guide = self.master / "s.guide.png"
        self.assertTrue(guide.is_file(), guide)
        self.assert_placed_at(guide, "guide", "s")

    def test_r1b_the_direction_guide_is_placed_at_the_project_resolution(self):
        self.run_stills()
        guide = self.master / "se.guide.png"
        self.assertTrue(guide.is_file(), guide)
        self.assert_placed_at(guide, "guide", "se")

    def test_r1c_the_guide_measures_the_project_floor_line(self):
        """The run's guide has its feet on the rule's floor line at the
        project's 800; the rule's row at the 704 default is elsewhere, and the
        measured figure is not the image that placement writes."""
        self.run_stills()
        guide = self.master / "s.guide.png"
        self.assertAlmostEqual(metrics.measure(guide)["floor_y"],
                               rule_floor_y(FLOOR_Y["s"], RESOLUTION), delta=1.0)
        self.assertNotAlmostEqual(rule_floor_y(FLOOR_Y["s"], 704),
                                  rule_floor_y(FLOOR_Y["s"], RESOLUTION),
                                  delta=1.0)
        self.assertNotEqual(self._pixels(guide),
                            self._pixels(self.guide_expected("s", 704)))


class TestReanchorCallSiteThreadsTheResolution(ThreadingFixture):
    """cli.py:257 — `stills.reanchor(raw, dst, p.sprite.frame_size, profile, d,
    p.drive.resolution)`."""

    def test_r2_the_reanchored_stills_are_at_the_project_resolution(self):
        self.run_stills()
        for d in DIRS:
            dst = self.master / f"{d}.png"
            self.assertTrue(dst.is_file(), dst)
            self.assert_placed_at(dst, "reanchor", d)

    def test_r2b_the_reanchored_feet_land_on_the_project_floor_line(self):
        self.run_stills()
        for d in DIRS:
            self.assertAlmostEqual(
                metrics.measure(self.master / f"{d}.png")["floor_y"],
                rule_floor_y(FLOOR_Y[d], RESOLUTION), delta=1.0)

    def test_r2c_the_two_floor_candidates_are_different_rows(self):
        """Guard the guard at the fixture's own numbers: at frame_size 1152
        the rule's floor for `s` (524) is 601.555556 rows at the project's 800
        and 636.222222 at the 704 default — a smaller reference resolution
        leaves a bigger `(canvas - reference_res) // 2` shift — so a still
        placed at one reference resolution can never read as the other. The
        gap is 48 reference rows scaled by 832 / 1152 = 34.666667."""
        self.run_stills()
        self.assertAlmostEqual(rule_floor_y(524, 800), 601.555556, places=5)
        self.assertAlmostEqual(rule_floor_y(524, 704), 636.222222, places=5)
        self.assertAlmostEqual(rule_floor_y(524, 704) - rule_floor_y(524, 800),
                               34.666667, places=5)
        for d in DIRS:
            self.assertGreater(rule_floor_y(FLOOR_Y[d], 704),
                               rule_floor_y(FLOOR_Y[d], RESOLUTION))


class TestAnchorCallSiteThreadsTheResolution(ThreadingFixture):
    """cli.py:296 — the prepare step of `run_stills`, `stills.anchor(cs.still,
    anchored, p.sprite.frame_size, profile, "s", p.drive.resolution,
    p.metrics.min_height_fraction, p.metrics.lower_band_fraction)`.

    The third site threading `p.drive.resolution` (sprite-pipeline-81). Unlike
    `guide` and `reanchor`, `anchor` takes the project's two standing
    fractions after `reference_res`, so deleting the resolution argument
    shifts those into `reference_res` and restores the 704 default; the
    anchored still lands on the floor line of 704 rather than the project's.
    The site runs in run 1 of `run_stills`, where `master/still.png` is
    absent and is created from `base/stills/courier.png`."""

    def anchor_expected(self, reference_res):
        """The anchored still at `reference_res`: the very same caller on the
        very same source still the run anchors (`base/stills/courier.png`),
        with the standing fractions production passes, taken from the loaded
        project."""
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        src = self.base / "stills" / "courier.png"
        dst = Path(work.name) / f"anchor-s-{reference_res}.png"
        stills.anchor(src, dst, FRAME_SIZE, self.profile, "s", reference_res,
                      self.proj.metrics.min_height_fraction,
                      self.proj.metrics.lower_band_fraction)
        return dst

    def test_r3_the_anchored_still_is_placed_at_the_project_resolution(self):
        """AC1: `master/still.png` is byte-for-byte the direct `stills.anchor`
        placement of the run's own source still at reference_res 800 — and the
        placement of that still at the 704 default the call site falls back to
        is a different image, so the pin can only be satisfied by the threaded
        value."""
        self.run_stills()
        anchored = self.master / "still.png"
        self.assertTrue(anchored.is_file(), anchored)
        self.assertEqual(self._pixels(anchored),
                         self._pixels(self.anchor_expected(RESOLUTION)),
                         "still.png is not stills.anchor placed at reference_res "
                         f"{RESOLUTION}")
        self.assertNotEqual(self._pixels(anchored),
                            self._pixels(self.anchor_expected(704)),
                            "GUARD: stills.anchor places the same still at "
                            f"{RESOLUTION} and at 704, so this pin cannot see the "
                            "threading")

    def test_r3b_the_anchored_feet_land_on_the_project_floor_line(self):
        """AC2: the run's anchored still has its feet on the rule's floor line
        at the project's 800 (the row written from the rule, as test_r1c
        does); the rule's row at the 704 default is elsewhere, and the
        measured figure is not the image that placement writes."""
        self.run_stills()
        anchored = self.master / "still.png"
        self.assertAlmostEqual(metrics.measure(anchored)["floor_y"],
                               rule_floor_y(FLOOR_Y["s"], RESOLUTION), delta=1.0)
        self.assertNotAlmostEqual(rule_floor_y(FLOOR_Y["s"], 704),
                                  rule_floor_y(FLOOR_Y["s"], RESOLUTION),
                                  delta=1.0)
        self.assertNotEqual(self._pixels(anchored),
                            self._pixels(self.anchor_expected(704)))
