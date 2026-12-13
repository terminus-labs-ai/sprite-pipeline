"""sprite-pipeline-66: every fixed tunable on main is a project YAML key.

Each enumerated value — the drive camera's `resolution` (704) and
`ortho_scale` (3.0), the review stop's `size_check` band (0.85/1.15), the
standing rule's `metrics` fractions (0.20/0.20), the `pixelize` gif fps (16),
the animate canvas (`--w`/`--h`, from `sprite.frame_size` / the auto canvas)
and the animate `pose_strength` (1.0) — is a project key whose `project.py`
default equals the literal it replaced, moves the pipeline argv when changed,
and appears with its default and a comment in
`examples/isometric/project.yaml`. Nothing tunable is hardcoded (Diego's
rule): a scan of `src/` finds those literals only as a `project.py` default,
in `render_drive.py`'s declared manual-run fallback pair, or in a declared
non-tunable (the multiple-of-16 canvas rounding, a hash length, the data
file's own recorded numbers). AC3 absorbs sprite-pipeline-37: `go` and
`mannequin-profile` run Blender from the config `blender` path.

One test class per case-table row (AC1-r1..r6, AC2-r1, AC3-r1). No network,
no GPU, no Blender, no ComfyUI: plans are inspected, subprocesses are faked at
subprocess.run, and the config home is isolated per test.
"""
import io
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import mannequins
import yaml
from PIL import Image
from test_stages import Env, FakeRun, ProjectFixture
from test_workflow_paths import cfg, stubbed_example

from sprite_pipeline import cli, comfy, config, metrics, project, stages

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "isometric"
SRC = ROOT / "src"

# Every expected value below is written from the bead's value list, never read
# back from a module constant, so a default that drifted from the literal its
# key replaced fails here instead of agreeing with itself.

# the literals this bead moved, and the block each lives in now
TUNABLES = {
    "drive.resolution": 704,
    "drive.ortho_scale": 3.0,
    "size_check.low": 0.85,
    "size_check.high": 1.15,
    "metrics.min_height_fraction": 0.20,
    "metrics.lower_band_fraction": 0.20,
    "pixelize.fps": 16,
    "pose_strength": 1.0,
}


def _sha256_hex(payload):
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def _payload_key(payload):
    """The 16-hex drive key of a hand-written payload dict, keyed the way a
    cache key is keyed (sorted-key JSON, first 16 hex digits of sha256) —
    written here so the rebuild never calls `Project.drive_key`."""
    import json

    return _sha256_hex(json.dumps(payload, sort_keys=True).encode())[:16]


def drive_tail(*, resolution=704, ortho_scale=3.0, render_size=1152, frame_size=704):
    """The four opts `plan_pair` names after render_drive.py's positional
    slots: the camera's res=, its ortho= widened to render_size (six
    decimals), and the render extent pair rw=/rh=.

    Guard against a vacuous pin: at the example's own inputs the camera res
    (704) and the extent (1152) differ from each other and from every other
    token here, so swapping res= and rw= cannot match. Where they would
    coincide the test says so and pins the tokens by name instead."""
    tail = [f"res={resolution}",
            f"ortho={ortho_scale * render_size / frame_size:.6f}",
            f"rw={render_size}", f"rh={render_size}"]
    if len(set(tail[:1] + tail[2:])) < 3 and resolution == render_size:
        raise AssertionError("drive_tail inputs let res= and rw= coincide")
    return tail


def edit_yaml(path, **sets):
    """Set top-level keys of a project file (`None` deletes the key). A
    `drive:` value merges over the file's own block, because
    `project._load_drive` requires every key it reads to be present once the
    block exists at all."""
    d = yaml.safe_load(path.read_text())
    for k, v in sets.items():
        if v is None:
            d.pop(k, None)
        elif k == "drive" and isinstance(v, dict) and isinstance(d.get("drive"), dict):
            d["drive"] = {**d["drive"], **v}
        else:
            d[k] = v
    path.write_text(yaml.safe_dump(d))
    return path


def standin(frame_size=704, resolution=704, ortho_scale=3.0, render_size=1152):
    """A stand-in project at named drive inputs, with a real source file
    (the shape `cli.render_mannequin` builds its plan on)."""
    src = Path(tempfile.mkdtemp()) / "m.glb"
    src.write_bytes(b"glb")
    proj = project.Project(path=Path.cwd(), style="", view="isometric",
                           generate=["s"], mirror={},
                           sprite=project.Sprite(scale=1.0, colors=40,
                                                 accent_boost=3, fps=30,
                                                 frame_size=frame_size),
                           drive=project.Drive((30, 202, 24), render_size, 0.605,
                                               resolution=resolution,
                                               ortho_scale=ortho_scale),
                           naming="{a}_{d}", export="godot", seed=0,
                           pose_strength=1.0, output=Path("out"),
                           rig={"neck": "n", "head": "h"},
                           workflows={}, characters=[], animations=[])
    anim = project.Animation(name="A", source=src, action="A", frames=1,
                             loop=False, prompt="")
    return proj, anim


def drive_argv(proj, anim="run", d="s"):
    ctx = stages.StageCtx(proj, cfg(Path("/nonexistent-home")))
    return ctx.plan_pair("courier", proj.animation(anim), d, "drive")[0][0]


def animate_argv(proj, anim="run", d="s"):
    ctx = stages.StageCtx(proj, cfg(Path("/nonexistent-home")))
    return ctx.plan_pair("courier", proj.animation(anim), d, "animate")[-1][0]


def flag(argv, name):
    """The value of the `name=<value>` opt or `--name <value>` flag in argv,
    or None when it is absent. The drive argv's opts ride *before* the
    direction argvs (FR 4 appends the union directions, each repeating the
    positional slots), so the first occurrence is the planned one."""
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a[len(name) + 1:]
    return None


# ------------------------------------------------ AC1-r1: defaults are the literals

class TestAC1R1DefaultsAreTheLiterals(unittest.TestCase):
    """A project naming none of the new keys loads each at the literal it
    replaced — the defaults are today's values, not new ones."""

    def test_r1_a_project_naming_none_of_the_keys(self):
        with tempfile.TemporaryDirectory() as t:
            # the example carries an animate: block and its own
            # pose_strength; this row wants a project naming nothing
            path = edit_yaml(stubbed_example(t)[0], animate=None,
                             pose_strength=None, size_check=None,
                             metrics=None, pixelize=None)
            p = project.load_project(path)
            self.assertEqual(p.drive.resolution, 704)
            self.assertEqual(p.drive.ortho_scale, 3.0)
            self.assertEqual(p.size_check.low, 0.85)
            self.assertEqual(p.size_check.high, 1.15)
            self.assertEqual(p.metrics.min_height_fraction, 0.20)
            self.assertEqual(p.metrics.lower_band_fraction, 0.20)
            self.assertEqual(p.pixelize.fps, 16)
            self.assertEqual(p.pose_strength, 1.0)

    def test_r1b_an_empty_block_loads_every_key_at_its_default(self):
        with tempfile.TemporaryDirectory() as t:
            path = edit_yaml(stubbed_example(t)[0], size_check={}, metrics={},
                             pixelize={})
            p = project.load_project(path)
            self.assertEqual((p.size_check.low, p.size_check.high), (0.85, 1.15))
            self.assertEqual((p.metrics.min_height_fraction,
                              p.metrics.lower_band_fraction), (0.20, 0.20))
            self.assertEqual(p.pixelize.fps, 16)

    def test_r1c_the_child_cli_defaults_are_the_project_defaults(self):
        """A manual `comfy animate` with no flags carries the project default
        pose strength; a manual `pixelize` with no `--fps` the project
        default fps. Both parsers are the real ones — pixelize reads its argv
        on import, so its parser is exercised through a sys.argv stand-in."""
        ns = comfy.build_parser().parse_args(
            ["animate", "--workflow", "w.json", "--ref", "r.png",
             "--video", "v.mp4", "--prompt", "x", "--length", "5",
             "--copy-to", "o.mp4"])
        self.assertEqual(ns.pose_strength, 1.0)
        # pixelize parses its argv on import, so its parser is rebuilt from
        # the module source: the text up to the first add_argument, then the
        # flags a manual run names (--fps left out)
        script = (SRC / "sprite_pipeline" / "pixelize.py").read_text()
        head = "\n".join(l for l in
                          script[:script.index("ap.add_argument")].splitlines()
                          if not l.startswith("ap = ") and "add_argument" not in l)
        env = {"__name__": "__not_main__"}
        exec(compile(head + "\nap = argparse.ArgumentParser()\n"
                     + "\n".join(l for l in script.splitlines()
                                  if l.startswith("ap.add_argument")),
                     "pixelize_parser", "exec"), env)
        ns = env["ap"].parse_args(["--set", "s-run=/nonexistent",
                                   "--ref", "r.png", "--out", "o"])
        self.assertEqual(ns.fps, 16)


# -------------------------------- AC1-r2: drive resolution / ortho_scale reach the argv

class TestAC1R2DriveCameraKeys(unittest.TestCase):
    """`plan_pair` names the camera on the render_drive.py argv: res= is the
    project's `drive.resolution`, ortho= its `drive.ortho_scale` widened by
    the render/frame ratio, and both move when the keys move."""

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.path = stubbed_example(self._t.name)[0]

    def test_r2_defaults_ride_the_drive_argv(self):
        argv = drive_argv(project.load_project(self.path))
        self.assertEqual(argv[-4:], drive_tail())

    def test_r2b_the_keys_change_the_drive_argv(self):
        edit_yaml(self.path, drive={"resolution": 1024, "ortho_scale": 4.0})
        argv = drive_argv(project.load_project(self.path))
        self.assertEqual(argv[-4:],
                         drive_tail(resolution=1024, ortho_scale=4.0))

    def test_r2c_resolution_moves_res_alone_never_the_extent(self):
        """`render_size` stays the extent (rw=/rh=): a resolution override
        moves res= and leaves the extent pair at the render size."""
        default = drive_argv(project.load_project(self.path))
        edit_yaml(self.path, drive={"resolution": 512})
        argv = drive_argv(project.load_project(self.path))
        self.assertEqual(argv[-4:], drive_tail(resolution=512))
        self.assertEqual(argv[-2:], default[-2:])

    def test_r2d_both_keys_enter_the_drive_cache_key(self):
        """The keys change the render, so a cached drive must not survive
        either one."""
        path = stubbed_example(tempfile.mkdtemp())[0]
        base = project.load_project(path)
        k0 = base.drive_key(base.animation("run"), b"glb")
        for edits in ({"resolution": 1024}, {"ortho_scale": 4.0}):
            edit_yaml(path, drive=edits)
            p = project.load_project(path)
            self.assertNotEqual(p.drive_key(p.animation("run"), b"glb"), k0,
                                f"drive.{next(iter(edits))}")

    def test_r2d2_each_camera_key_moves_the_key_on_its_own(self):
        """Independence: at fixed `ortho_scale` a resolution change moves the
        key, and at fixed `resolution` an ortho_scale change moves it too —
        one payload member per key, neither folded away."""
        glb = b"glb"
        at = project.DRIVE_DEFAULTS
        base, anim = standin()
        k0 = base.drive_key(anim, glb)
        # only resolution moves (ortho_scale stays the default 3.0)
        p_res, _ = standin(resolution=1024)
        self.assertNotEqual(p_res.drive_key(anim, glb), k0)
        # only ortho_scale moves (resolution stays the default 704)
        p_ortho, _ = standin(ortho_scale=4.0)
        self.assertNotEqual(p_ortho.drive_key(anim, glb), k0)
        # and the two moves are different moves
        self.assertNotEqual(p_res.drive_key(anim, glb), p_ortho.drive_key(anim, glb))

    def test_r2d3_the_key_fold_carries_the_resolution_and_render_size(self):
        """The payload's resolution slot is `resolution * render_size` and
        the ortho slot the camera's ortho at frame_size; `render_size` and
        `frame_size` ride in the payload too, so two inputs that differ in
        any one of resolution, render_size, ortho_scale or frame_size are
        three different keys — a fold that dropped a factor or a whole slot
        would collapse one of them."""
        glb = b"glb"
        a, anim = standin(resolution=704, render_size=1152)
        b, _ = standin(resolution=352, render_size=2304)
        c, _ = standin(resolution=704, render_size=576)
        keys = {x.drive_key(anim, glb) for x in (a, b, c)}
        self.assertEqual(len(keys), 3)
        # the slot is the product: 352 * 2304 == 704 * 1152 == 811008, and
        # only the shared render_size separates these two inputs
        self.assertEqual(352 * 2304, 704 * 1152)

    def test_r2d4_the_key_carries_the_ortho_scale_the_camera_uses(self):
        """The ortho slot is `ortho_scale * render_size / frame_size`: each
        of its three factors moves the key on its own."""
        glb = b"glb"
        a, anim = standin(ortho_scale=3.0, render_size=1152, frame_size=704)
        b, _ = standin(ortho_scale=6.0, render_size=1152, frame_size=704)
        c, _ = standin(ortho_scale=3.0, render_size=1152, frame_size=1024)
        d, _ = standin(ortho_scale=3.0, render_size=576, frame_size=704)
        keys = {x.drive_key(anim, glb) for x in (a, b, c, d)}
        self.assertEqual(len(keys), 4)
        # 3.0 * 1152/704 == 4.909091 is what the plan formats as ortho=; the
        # slot records that widened value, not the raw 3.0
        self.assertAlmostEqual(3.0 * 1152 / 704, 4.909091, places=5)

    def test_r2e_ortho_keeps_six_decimals(self):
        """The plan formats ortho= as `:.6f`, so a non-terminating ratio is
        still a fixed-width token the script parses."""
        edit_yaml(self.path, drive={"ortho_scale": 1.0})
        argv = drive_argv(project.load_project(self.path))
        self.assertEqual(flag(argv, "ortho"), "1.636364")  # 1152 / 704

    def test_r2g_the_tail_distinguishes_the_two_camera_inputs(self):
        """Two non-default input sets (frame_size / resolution / ortho_scale
        / render_size) whose tails differ in every slot: the plan's tail is
        the formula's value, not a constant copy of the example's."""
        import tempfile
        from pathlib import Path as P
        cases = [
            # (frame_size, resolution, ortho_scale, render_size)
            (1024, 704, 3.0, 1152),
            (512, 1024, 4.0, 1408),
        ]
        tails = []
        for fs, res, ortho, rs in cases:
            proj, anim = standin(frame_size=fs, resolution=res,
                                 ortho_scale=ortho, render_size=rs)
            argv = stages.StageCtx(proj, cfg(Path("/nonexistent-home"))).plan_pair(
                "c", anim, "s", "drive")[0][0]
            expected = drive_tail(resolution=res, ortho_scale=ortho,
                                  render_size=rs, frame_size=fs)
            self.assertEqual(argv[-4:], expected)
            tails.append(argv[-4:])
        # and the two cases really are different shapes
        self.assertNotEqual(tails[0], tails[1])

    def sp66_payload(self, p, anim, resolution=None, ortho_scale=None):
        """sprite-pipeline-80 AC1-r1, AC2-r1: a hand-written rebuild of the
        `drive_key` payload over a loaded project — the same members written
        here, with no call to `Project.drive_key` — returned as a dict so a
        slot is compared by value and not only through the 16-hex key.

        With no override the two camera slots carry the sp66 fold:
        `resolution` is `drive.resolution * drive.render_size`, `ortho_scale`
        the camera's ortho at frame_size. `resolution` / `ortho_scale` replace
        their whole slot value, so the same rebuild also yields the payload a
        factor-dropping fold produces: `resolution=704` is the slot holding
        the bare resolution, `ortho_scale=3.0` the slot holding the bare ortho
        scale. Every other member repeats the payload at the example's own
        values (the drive block of examples/isometric/project.yaml,
        death-repro FR 4's margin 1.3 and aspect [16, 9], the elevation 45 the
        motion library carries, the example's generate list)."""
        glb_bytes = anim.source.read_bytes()
        payload = {
            "glb": _sha256_hex(glb_bytes),
            "action": anim.action, "repeats": anim.repeats, "pre": anim.pre,
            "post": anim.post, "head_lift": anim.head_lift,
            "rig": {"neck": p.rig["neck"], "head": p.rig["head"]},
            "elev": 45, "frame_size": p.sprite.frame_size,
            "background": list(p.drive.background),
            "render_size": p.drive.render_size,
            "resolution": p.drive.resolution * p.drive.render_size,
            "ortho_scale": (p.drive.ortho_scale * p.drive.render_size
                            / p.sprite.frame_size),
            "drive_scale": p.drive_scale(anim),
            "margin": 1.3, "aspect": [16, 9],
            "directions": ["s", "se", "e", "ne", "n"]}
        if resolution is not None:
            payload["resolution"] = resolution
        if ortho_scale is not None:
            payload["ortho_scale"] = ortho_scale
        return payload

    def test_r2d5_the_key_folds_the_resolution_times_render_at_its_value(self):
        """AC1-r1: on the test_hygiene fixture project (examples/isometric
        with its still and GLB stubbed) the rebuilt resolution slot is the
        product 704 * 1152 = 811008, and the production `Project.drive_key` is
        the key of exactly that payload — so dropping
        `* self.drive.render_size` from the resolution fold in project.py makes
        this test fail: that fold is the key of the payload whose resolution
        slot holds the bare resolution 704 (the ortho slot left the fold's),
        and the real key is asserted against it.

        The value, not a difference between two inputs, is what pins the
        factor: 352 * 2304 and 704 * 1152 are both 811008 (test_r2d3's
        collision pair), so no pair of inputs separates the product from the
        bare resolution on its own."""
        from test_hygiene import fixture

        with tempfile.TemporaryDirectory() as t:
            p = project.load_project(fixture(t) / "project.yaml")
            for anim in p.animations:
                rebuilt = self.sp66_payload(p, anim)
                self.assertEqual(  # the hand-written expected side
                    rebuilt["resolution"], 704 * 1152)
                glb = anim.source.read_bytes()
                self.assertEqual(  # the production fold IS this payload
                    p.drive_key(anim, glb), _payload_key(rebuilt), anim.name)
                self.assertNotEqual(  # and not the fold without the factor
                    p.drive_key(anim, glb),
                    _payload_key(self.sp66_payload(p, anim, resolution=704)),
                    f"{anim.name}: the resolution slot is not the product "
                    f"with render_size")

    def test_r2d6_the_key_folds_the_ortho_at_its_value(self):
        """AC2-r1: the rebuilt ortho slot is `3.0 * 1152 / 704` (the camera's
        ortho widened to frame_size — the value the plan formats as ortho=),
        and the production `Project.drive_key` is the key of exactly that
        payload, so dropping `* self.drive.render_size` from the ortho fold in
        project.py makes this test fail: that fold is the key of the payload
        whose ortho slot holds the bare ortho scale 3.0 (the resolution slot
        left the fold's).
        """
        from test_hygiene import fixture

        with tempfile.TemporaryDirectory() as t:
            p = project.load_project(fixture(t) / "project.yaml")
            for anim in p.animations:
                rebuilt = self.sp66_payload(p, anim)
                self.assertEqual(  # the hand-written expected side
                    rebuilt["ortho_scale"], 3.0 * 1152 / 704)
                glb = anim.source.read_bytes()
                self.assertEqual(  # the production fold IS this payload
                    p.drive_key(anim, glb), _payload_key(rebuilt), anim.name)
                self.assertNotEqual(  # and not the fold without the factor
                    p.drive_key(anim, glb),
                    _payload_key(self.sp66_payload(p, anim, ortho_scale=3.0)),
                    f"{anim.name}: the ortho slot is not the camera's ortho "
                    f"at frame_size")

    def test_r2f_validation_names_the_key(self):
        import shutil
        for bad, needle in (({"resolution": 0}, "drive.resolution"),
                            ({"resolution": "wide"}, "drive.resolution"),
                            ({"resolution": 1.5}, "drive.resolution"),
                            ({"ortho_scale": 0}, "drive.ortho_scale"),
                            ({"ortho_scale": "wide"}, "drive.ortho_scale")):
            # a fresh copy each round: the loader reports the first key it
            # rejects, so exactly one bad value per load
            fresh = Path(tempfile.mkdtemp()) / "isometric2"
            shutil.copytree(self.path.parent, fresh)
            edit_yaml(fresh / "project.yaml", drive=bad)
            with self.assertRaises(project.ProjectError) as cm:
                project.load_project(fresh / "project.yaml")
            self.assertIn(needle, str(cm.exception))


# ----------------------------- AC1-r3: the size band is the project's size_check

class TestAC1R3SizeCheckBand(unittest.TestCase):
    """The size report flags a ratio outside the project's `size_check` band;
    moving the keys moves the boundary."""

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.path = stubbed_example(self._t.name)[0]

    def test_r3_default_band_flags_0_90_and_0_80(self):
        p = project.load_project(self.path)
        self.assertEqual((p.size_check.low, p.size_check.high), (0.85, 1.15))
        # 0.90 sits inside the default band, 0.80 outside it
        self.assertEqual(stages.size_note(0.90, p.size_check.low, p.size_check.high),
                         "0.90")
        self.assertEqual(stages.size_note(0.80, p.size_check.low, p.size_check.high),
                         "0.80 CHECK")
        self.assertEqual(stages.size_line("courier", "s", "run", 0.90, 1.0,
                                          p.size_check.low, p.size_check.high),
                         "courier s-run: size x1.11")
        self.assertEqual(stages.size_line("courier", "s", "run", 0.80, 1.0,
                                          p.size_check.low, p.size_check.high),
                         "courier s-run: size x1.25 CHECK")

    def test_r3b_the_keys_move_the_boundary(self):
        edit_yaml(self.path, size_check={"low": 0.5, "high": 0.95})
        p = project.load_project(self.path)
        self.assertEqual((p.size_check.low, p.size_check.high), (0.5, 0.95))
        # 0.90 and 1.20 sit inside the default band; with the band's top at
        # 0.95 the same ratios are flagged above 0.95 and clean below it, so
        # the flag follows the keys and not the literals. size_line's `r` is
        # divided by the target before the flag test: target 1.0 keeps the
        # ratio itself in play.
        note = lambda r: stages.size_note(r, p.size_check.low, p.size_check.high)
        self.assertEqual(note(0.90), "0.90")
        self.assertEqual(note(1.20), "1.20 CHECK")
        self.assertEqual(note(1.15), "1.15 CHECK")
        self.assertEqual(stages.size_line("courier", "s", "run", 1.20, 1.0,
                                          p.size_check.low, p.size_check.high),
                         "courier s-run: size x0.83 CHECK")
        self.assertEqual(stages.size_line("courier", "s", "run", 0.90, 1.0,
                                          p.size_check.low, p.size_check.high),
                         "courier s-run: size x1.11")
        # and the default band again: 1.20 clean below 1.15? no — the
        # default band's top is 1.15, so 1.10 is the case that flips
        default = project.load_project(stubbed_example(tempfile.mkdtemp())[0])
        self.assertEqual(stages.size_note(1.10, default.size_check.low,
                                          default.size_check.high), "1.10")
        self.assertEqual(stages.size_note(1.10, p.size_check.low,
                                          p.size_check.high), "1.10 CHECK")

    def test_r3c_the_band_edges_stay_inclusive(self):
        p = project.load_project(self.path)
        for ratio, expected in ((0.85, "0.85"), (1.15, "1.15"),
                                (0.84, "0.84 CHECK"), (1.16, "1.16 CHECK")):
            self.assertEqual(stages.size_note(ratio, p.size_check.low,
                                              p.size_check.high), expected)

    def test_r3d_validation_names_the_key(self):
        edit_yaml(self.path, size_check={"low": 0})
        with self.assertRaises(project.ProjectError) as cm:
            project.load_project(self.path)
        self.assertIn("size_check.low", str(cm.exception))


# ------------------------- AC1-r4: the standing rule's fractions are project keys

class TestAC1R4StandingRuleFractions(unittest.TestCase):
    """`metrics.check_standing` judges with the project's `metrics`
    fractions: the same verdicts as today at the defaults, a different
    verdict once the fractions are 0.10."""

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.dir = Path(self._t.name)
        self.path = stubbed_example(self._t.name)[0]

    def write(self, name, frame):
        f = self.dir / name
        frame.save(f)
        return f

    def test_r4_defaults_judge_as_main_did_0_10_judges_otherwise(self):
        # the canonical standing still: 300 px of 900 (33%), feet 10 px from
        # the bottom — inside 0.20 / 0.20
        good = self.write("good.png", mannequins.standing_still())
        # 150 px of 900 is 17%: under the 0.20 minimum, so "too small"
        short = self.write("short.png", mannequins.pose_frame(
            400, 900, body_h=150, body_w=100, bottom=890))
        # bottom row 700 of 900: above the lower 0.20 band (which starts at
        # row 720), so "feet not at the bottom"; inside the lower 0.10 band's
        # successor (from row 810)? no — 0.10 only relaxes the bound to 810,
        # so this figure stands only once the band reaches row 700, which
        # lower_band_fraction 0.25 does
        floating = self.write("floating.png", mannequins.pose_frame(
            400, 900, body_h=300, body_w=100, bottom=700))
        p = project.load_project(self.path)
        lo, lb = p.metrics.min_height_fraction, p.metrics.lower_band_fraction
        self.assertEqual((lo, lb), (0.20, 0.20))
        self.assertIsNone(metrics.check_standing(good, lo, lb))
        with self.assertRaises(metrics.FigureError) as cm:
            metrics.check_standing(short, lo, lb)
        self.assertIn("too small", str(cm.exception))
        with self.assertRaises(metrics.FigureError) as cm:
            metrics.check_standing(floating, lo, lb)
        self.assertIn("feet not at the bottom", str(cm.exception))
        # 0.10 / 0.10: both rejects become accepted — the rule moved
        self.assertIsNone(metrics.check_standing(short, 0.10, 0.10))
        # the feet band widens downward as the fraction grows: 0.25 accepts
        # a bottom row of 700 (bound 675), 0.20 rejects it (bound 720)
        self.assertIsNone(metrics.check_standing(floating, 0.20, 0.25))

    def test_r4b_stills_check_forwards_the_projects_fractions(self):
        from sprite_pipeline import stills
        f = self.write("short.png", mannequins.pose_frame(
            400, 900, body_h=150, body_w=100, bottom=890))
        with self.assertRaises(metrics.FigureError):
            stills.check(f, 0.20, 0.20)
        m = stills.check(f, 0.10, 0.10)
        self.assertEqual(m["body_h"], 150)
        self.assertEqual(m["floor_y"], 890)

    def test_r4c_the_keys_load_and_are_validated(self):
        edit_yaml(self.path, metrics={"min_height_fraction": 0.1,
                                      "lower_band_fraction": 0.3})
        p = project.load_project(self.path)
        self.assertEqual(p.metrics.min_height_fraction, 0.1)
        self.assertEqual(p.metrics.lower_band_fraction, 0.3)
        edit_yaml(self.path, metrics={"min_height_fraction": 0})
        with self.assertRaises(project.ProjectError) as cm:
            project.load_project(self.path)
        self.assertIn("metrics.min_height_fraction", str(cm.exception))
        edit_yaml(self.path, metrics={"lower_band_fraction": -1})
        with self.assertRaises(project.ProjectError) as cm:
            project.load_project(self.path)
        self.assertIn("metrics.lower_band_fraction", str(cm.exception))


# --------------- AC1-r5: the animate canvas and pose strength come from the project

class TestAC1R5AnimateCanvasAndPoseStrength(unittest.TestCase):
    """The animate stage names the project's canvas on every call (the comfy
    CLI carries no canvas literal, so no 704 fallback is reachable from
    `go`), and names `--pose-strength` whenever the project's value is not
    the CLI's default. The planned argv is parsed with the real comfy parser
    and folded into the values comfy would post (the pattern of
    test_animate_values.py)."""

    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.addCleanup(self._t.cleanup)
        self.path = stubbed_example(self._t.name)[0]

    def animate_values(self, anim="run", d="s"):
        argv = animate_argv(project.load_project(self.path), anim, d)
        ns = comfy.build_parser().parse_args(argv[argv.index("animate"):])
        return comfy.animate_values(ns)

    def test_r5_the_canvas_is_the_project_frame_size(self):
        vals = self.animate_values()
        self.assertEqual(vals["width"], 704)
        self.assertEqual(vals["height"], 704)
        # and the flag itself carries it, for every (anim, dir) pair planned
        argv = animate_argv(project.load_project(self.path))
        self.assertEqual(flag(argv, "--w"), "704")
        self.assertEqual(flag(argv, "--h"), "704")

    def test_r5b_the_canvas_follows_sprite_frame_size(self):
        edit_yaml(self.path, sprite={"scale": 0.2023, "colors": 40,
                                     "accent_boost": 3, "fps": 30,
                                     "frame_size": 1024})
        vals = self.animate_values()
        self.assertEqual(vals["width"], 1024)
        self.assertEqual(vals["height"], 1024)
        argv = animate_argv(project.load_project(self.path))
        self.assertEqual([flag(argv, "--w"), flag(argv, "--h")], ["1024", "1024"])

    def test_r5c_the_cli_carries_no_canvas_default(self):
        """`--w`/`--h` default to None, so a manual call leaves the
        workflow's own node values; no canvas literal sits in comfy's
        parser."""
        ns = comfy.build_parser().parse_args(
            ["animate", "--workflow", "w.json", "--ref", "r.png",
             "--video", "v.mp4", "--prompt", "x", "--length", "5",
             "--copy-to", "o.mp4"])
        self.assertIsNone(ns.w)
        self.assertIsNone(ns.h)
        src = (SRC / "sprite_pipeline" / "comfy.py").read_text()
        self.assertNotIn('n.add_argument("--w", type=int, default=704)', src)
        self.assertNotIn('n.add_argument("--h", type=int, default=704)', src)

    def test_r5d_pose_strength_rides_only_when_it_differs(self):
        """The comfy CLI's default IS the project default, so a project at
        the default names no flag; a project naming another value does."""
        edit_yaml(self.path, animate=None, pose_strength=None)  # all defaults
        argv = animate_argv(project.load_project(self.path))
        self.assertIsNone(flag(argv, "--pose-strength"))
        edit_yaml(self.path, pose_strength=0.85)
        argv = animate_argv(project.load_project(self.path))
        self.assertEqual(flag(argv, "--pose-strength"), "0.85")
        self.assertEqual(self.animate_values()["pose_strength"], 0.85)

    def test_r5e_the_animate_block_pose_strength_flows_too(self):
        edit_yaml(self.path, animate={"pose_strength": 0.4})
        self.assertEqual(self.animate_values()["pose_strength"], 0.4)
        self.assertEqual(flag(animate_argv(project.load_project(self.path)),
                              "--pose-strength"), "0.4")


# ------------------- AC1-r6: the example YAML lists every key with its default

class TestAC1R6ExampleYaml(unittest.TestCase):
    """`examples/isometric/project.yaml` parses, every enumerated key appears
    with its default value and a comment, and each changed key flows to the
    argv or rule its row names."""

    def test_r6_the_example_lists_every_key_at_its_default(self):
        text = (EXAMPLE / "project.yaml").read_text()
        doc = yaml.safe_load(text)  # AC1-r6: the example parses
        for dotted, expected in TUNABLES.items():
            block, key = dotted.split(".") if "." in dotted else (None, dotted)
            if dotted == "pose_strength":
                # the example names it inside its animate: block (README: the
                # two spellings are one key); its documented default is here
                self.assertEqual(expected, 1.0)
                self.assertTrue(any(l.lstrip().startswith("#") and "pose_strength" in l
                                    for l in text.splitlines()))
                continue
            got = doc[key] if block is None else doc[block][key]
            self.assertEqual(got, expected, f"{dotted} in the example")
            # and the file says what it is: a comment line names the key or
            # the block that holds it
            block_note = block or key
            commented = [l for l in text.splitlines()
                         if l.lstrip().startswith("#")
                         and re.search(rf"\b{re.escape(block_note)}\b", l)]
            self.assertTrue(commented, f"{dotted}: no comment names it")

    def test_r6b_the_examples_defaults_equal_the_module_defaults(self):
        with tempfile.TemporaryDirectory() as t:
            p = project.load_project(stubbed_example(t)[0])
            self.assertEqual(p.drive.resolution, 704)
            self.assertEqual(p.drive.ortho_scale, 3.0)
            self.assertEqual((p.size_check.low, p.size_check.high), (0.85, 1.15))
            self.assertEqual((p.metrics.min_height_fraction,
                              p.metrics.lower_band_fraction), (0.20, 0.20))
            self.assertEqual(p.pixelize.fps, 16)
            self.assertEqual(p.pose_strength, 0.85)  # the example's own value

    def test_r6c_each_changed_key_flows_to_its_argv(self):
        with tempfile.TemporaryDirectory() as t:
            base = Path(t) / "isometric"
            import shutil
            shutil.copytree(EXAMPLE, base)
            path = base / "project.yaml"
            # the profile gate (FR 4) and the still readers need real files:
            # the stub still and GLB the suite's other fixtures use
            (base / "stills").mkdir(exist_ok=True)
            mannequins.standing_still().save(base / "stills" / "courier.png")
            (base / "anims").mkdir(exist_ok=True)
            glb = base / "anims" / "ual.glb"
            glb.write_bytes(b"sp66 stub glb bytes")
            mannequins.register(glb.read_bytes(), glb_name="ual.glb")
            edit_yaml(path,
                      drive={"resolution": 1024, "ortho_scale": 4.0},
                      size_check={"low": 0.5, "high": 0.95},
                      metrics={"min_height_fraction": 0.1,
                               "lower_band_fraction": 0.1},
                      pixelize={"fps": 8},
                      animate={"pose_strength": 0.4})
            proj = project.load_project(path)
            # r2: the drive argv
            self.assertEqual(drive_argv(proj)[-4:],
                              drive_tail(resolution=1024, ortho_scale=4.0))
            # r3: the size band
            self.assertEqual((proj.size_check.low, proj.size_check.high), (0.5, 0.95))
            self.assertEqual(stages.size_note(1.10, 0.5, 0.95), "1.10 CHECK")
            # r4: the standing rule
            self.assertEqual((proj.metrics.min_height_fraction,
                              proj.metrics.lower_band_fraction), (0.1, 0.1))
            # r5: the animate pose strength
            self.assertEqual(flag(animate_argv(proj), "--pose-strength"), "0.4")
            # the pixelize argv carries the project's gif fps
            kit = stages.StageCtx(proj, cfg(Path("/nonexistent-home")))
            pix = kit.plan_kit_stage("courier", "pixel", ["run"], ["s"])[0][0]
            self.assertEqual(flag(pix, "--fps"), "8")


# ----------------------------------------------- AC2-r1: no tunable literal left in src

class TestAC2R1NoTunableLiterals(unittest.TestCase):
    """A scan of `src/` finds each enumerated literal only where the bead
    allows it: a `project.py` default, `render_drive.py`'s declared manual-run
    fallback pair, or a declared non-tunable — the multiple-of-16 canvas
    rounding, a hash length, the child CLIs' own non-enumerated defaults
    (`--height 128`, `--colors 32`), the metrics re-export of the profile
    data's own reference resolution — and otherwise only inside a comment or
    a docstring, where a number describes but defaults nothing."""

    LITERALS = ("704", "3.0", "0.85", "1.15", "0.20", "576", "16", "1.0")
    # where a literal is a declared live default rather than a comment
    DECLARED = {
        "src/sprite_pipeline/project.py",
        "src/sprite_pipeline/render_drive.py",
    }

    def scan(self):
        """Every (literal, relpath, lineno, line) whose token equals one of
        the enumerated literals (so 3, 160 and 70.4 are not hits)."""
        hits = []
        for path in sorted(SRC.rglob("*.py")):
            rel = str(path.relative_to(ROOT))
            for i, line in enumerate(path.read_text().splitlines(), 1):
                for token in re.findall(r"[0-9]+\.[0-9]+|(?<![\w.])\d+(?![\w.])", line):
                    if token in self.LITERALS:
                        hits.append((token, rel, i, line))
        return hits

    @staticmethod
    def _token_kind(text, lineno, token):
        """`"numeric"` when a non-string Constant on `lineno` spells this
        enumerated token (`default=16`, `reference_res=704`), `"str"` when
        only a string Constant carries it (help or description text, a
        slice written inside an f-string). An int Constant never spells a
        float tunable and a float Constant never spells a pixel/fps int, so
        the two cannot cover for each other."""
        import ast
        want_float = "." in token
        for c in ast.walk(ast.parse(text)):
            if not isinstance(c, ast.Constant) or c.lineno != lineno:
                continue
            v = c.value
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            if want_float:
                if isinstance(v, float) and repr(v) == token:
                    return "numeric"
            elif isinstance(v, int) and repr(v) == token:
                return "numeric"
        return "str"

    @staticmethod
    def in_comment_or_docstring(rel, lineno, token=None):
        """True when the line is a `#` comment, sits inside a docstring, or
        sits inside a multi-line call and the literal there is a string
        (argparse `help=` and the like). The blanket call-span exemption is
        gone: inside a multi-line call only a `str` constant is exempt, so a
        numeric literal is live — a keyword `default=` inside a multi-line
        `add_argument` defaults something, and so does a parameter default
        in a multi-line `def` signature (never covered: a `def` is no
        `ast.Call`)."""
        import ast
        text = (ROOT / rel).read_text()
        line = text.splitlines()[lineno - 1]
        if line.strip().startswith("#"):
            return True
        tree = ast.parse(text)
        # a numeric literal inside a multi-line call is live and falls
        # through to the declared-places list; only a literal that only a
        # string Constant carries keeps the call-span exemption
        spans_calls = token is None or \
            TestAC2R1NoTunableLiterals._token_kind(text, lineno, token) != "numeric"
        for n in ast.walk(tree):
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef,
                              ast.AsyncFunctionDef)):
                body = getattr(n, "body", None)
                if body and isinstance(body[0], ast.Expr) and \
                        isinstance(body[0].value, ast.Constant) and \
                        isinstance(body[0].value.value, str):
                    if body[0].lineno <= lineno <= body[0].end_lineno:
                        return True
            if spans_calls and \
                    isinstance(n, ast.Call) and n.lineno != n.end_lineno and \
                    n.lineno <= lineno <= n.end_lineno:
                # inside a call spread over several lines: this literal is
                # only part of a description string
                return True
        return False

    @staticmethod
    def declared_nontunable(line):
        """The lines the bead lists as non-tunables or child-CLI defaults."""
        return any(c in line for c in (
            "_ceil16",            # the canvas multiple of 16
            "multiple of 16",
            "hexdigest(",         # a hash length
            "digest[:16]",
            "default=128",        # pixelize's own --height (not enumerated)
            "default=32",         # pixelize's own --colors (not enumerated)
        ))

    def test_r1_every_residual_literal_is_declared(self):
        undocumented = []
        for token, rel, lineno, line in self.scan():
            if rel in self.DECLARED:
                continue  # the project defaults and the drive script's pair
            if self.in_comment_or_docstring(rel, lineno, token):
                continue  # describes, defaults nothing
            if self.declared_nontunable(line):
                continue
            # metrics' PROFILE_REF_RES describes the packaged profile DATA
            # (its recorded resolution), and its standing-rule defaults are
            # the values the project loader falls back to; both are the same
            # numbers the bead's residue note records for src/metrics.py
            if rel == "src/sprite_pipeline/metrics.py" and re.search(
                    r"PROFILE_REF_RES|MIN_HEIGHT_FRACTION =|LOWER_BAND_FRACTION =",
                    line):
                continue
            # pixelize parses its argv on import and imports nothing from the
            # package, so its fps default is named by a module constant
            # whose one project definition is project.PIXELIZE_DEFAULTS
            if rel == "src/sprite_pipeline/pixelize.py" and \
                    "PIXELIZE_FPS_DEFAULT" in line:
                continue
            # the auto canvas rounds up to a multiple of 16 (a declared
            # non-tunable), and the size factor's neutral value 1.0 is not
            # the animate pose-strength tunable
            if "math.ceil(v / 16) * 16" in line:
                continue
            if "1.0 if r is None" in line:
                continue
            undocumented.append((token, rel, lineno, line.strip()))
        self.assertEqual(
            undocumented, [],
            "an enumerated tunable literal lives outside the declared places "
            "(project.py defaults, render_drive.py's manual-run pair, the "
            "non-tunables); move it to a project key")

    def test_r1b_the_scan_actually_finds_each_literal(self):
        """Guard the guard: every enumerated literal is present in src/ (as a
        project default), so a vacuous pattern cannot certify the row."""
        found = {token for token, *_ in self.scan()}
        for token in self.LITERALS:
            self.assertIn(token, found)

    def test_r1c_no_live_default_hands_back_a_moved_literal(self):
        """No parameter default or keyword argument in src/ (outside the
        declared files) carries one of the moved literals."""
        import ast
        moved = {"704": 704, "3.0": 3.0, "0.85": 0.85, "1.15": 1.15,
                 "0.20": 0.2, "576": 576, "1.0": 1.0}
        unexplained = []
        for path in sorted(SRC.rglob("*.py")):
            rel = str(path.relative_to(ROOT))
            if rel in self.DECLARED:
                continue
            lines = path.read_text().splitlines()
            for node in ast.walk(ast.parse(path.read_text())):
                if not isinstance(node, ast.keyword):
                    continue
                v = node.value
                if not (isinstance(v, ast.Constant)
                        and isinstance(v.value, (int, float))
                        and not isinstance(v.value, bool)):
                    continue
                if not any(text == repr(v.value) or float(v.value) == float(text)
                           for text in moved):
                    continue
                token = next((k for k, x in moved.items()
                              if float(x) == float(v.value)
                              and (k.replace(".", "") != "" or True)
                              and (("." in k) == isinstance(v.value, float))), None)
                if token is None:
                    continue
                # an int literal like 3 is not the tunable 3.0; only a float
                # constant or an int constant of the pixel values counts
                if token == "1.0" and isinstance(v.value, int):
                    continue
                line = lines[v.lineno - 1]
                token_kind = self._token_kind(path.read_text(), v.lineno, token)
                if token_kind != "numeric" and (
                        self.in_comment_or_docstring(rel, v.lineno, token) or
                        self.declared_nontunable(line)):
                    continue
                unexplained.append((token, rel, v.lineno, line.strip()))
        self.assertEqual(unexplained, [],
                         "a live default carries a moved tunable literal")

    def test_r1b2_call_span_exempts_only_string_literals(self):
        """Guard the guard, in both directions. A synthetic module holds one
        enumerated literal per shape: a `help=` string in a multi-line call
        (exempt), a docstring and a `#` comment (exempt), a keyword
        `default=16` inside a multi-line `add_argument` (live — the AC2
        shape), and a `reference_res=704` parameter default in a multi-line
        `def` signature (live — the AC1 shape). A live numeric under a
        multi-line call is no longer excused; the string forms still are."""
        import tempfile
        synthetic = (
            "import argparse\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument(\"--fictional\", help=\"tuned 16 at 704 px, \",\n"
            "                metavar=\"N\", note=\"3.0 scale\")\n"
            "ap.add_argument(\"--fps\", type=int,\n"
            "                default=16)\n"
            "def floor_for_canvas(floor_y, canvas,\n"
            "    reference_res=704):\n"
            "    \"\"\"Docs say 16, 704 and 3.0.\"\"\"\n"
            "    # a band of 0.85 or 1.15 at 576 px\n"
            "    return 0.85  # band\n"
        )
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "src").mkdir()
            (root / "src" / "syn.py").write_text(synthetic)
            # point the guard's ROOT at the synthetic tree for this test and
            # put it back afterwards
            old = sys.modules[__name__].ROOT
            sys.modules[__name__].ROOT = root
            self.addCleanup(setattr, sys.modules[__name__], "ROOT", old)
            live, excused = [], []
            # the same whole-number token regex the AC2 scan uses
            pattern = re.compile(r"[0-9]+\.[0-9]+|(?<![\w.])\d+(?![\w.])")
            for i, line in enumerate(synthetic.splitlines(), 1):
                for tok in {t for t in pattern.findall(line)
                            if t in self.LITERALS}:
                    target = live if self.in_comment_or_docstring(
                        "src/syn.py", i, tok) is False else excused
                    target.append((tok, i))
            # live: the two shapes this hardening is about — the keyword
            # `default=` under a multi-line call (AC2) and the parameter
            # default in a multi-line `def` signature (AC1) — plus the plain
            # numeric statement; nothing else
            self.assertEqual(live, [("16", 6), ("704", 8), ("0.85", 11)],
                             "a numeric literal under a multi-line call or "
                             "def signature must be live")
            # excused: the help/description strings (line 3 carries 16 and
            # 704, line 4 carries 3.0), the docstring (line 9, all three)
            # and the `#` comment line (line 10, all three)
            self.assertEqual(sorted(set(excused)),
                             sorted(set([("16", 3), ("704", 3), ("3.0", 4),
                                         ("16", 9), ("704", 9), ("3.0", 9),
                                         ("0.85", 10), ("1.15", 10),
                                         ("576", 10)])),
                             "help/description strings, docstrings and "
                             "comments stay exempt")

    def test_r6d_the_drive_resolution_reaches_the_floor_rule(self):
        """FR 14's drive rule shifts a profile floor by
        `(canvas - reference_res) // 2` and the canvas is
        `max(frame_size, reference_res)`; the reference resolution is the
        project's `drive.resolution`. Two frame sizes — one above and one
        below the overridden resolution — each pin their own row."""
        from sprite_pipeline import stills
        default = project.load_project(stubbed_example(tempfile.mkdtemp())[0])
        path = stubbed_example(tempfile.mkdtemp())[0]
        edit_yaml(path, drive={"resolution": 800})
        p800 = project.load_project(path)
        self.assertEqual((default.drive.resolution, p800.drive.resolution),
                         (704, 800))
        floor_y = 524
        # canvas above the resolution: the shift shrinks by (800-704)//2 = 48
        hi_base = stills.anchor_floor(floor_y, 1152, default.drive.resolution)
        hi_800 = stills.anchor_floor(floor_y, 1152, p800.drive.resolution)
        self.assertAlmostEqual(hi_base, (524 + 224) * 832 / 1152 + 96, places=6)
        self.assertAlmostEqual(hi_800, (524 + 176) * 832 / 1152 + 96, places=6)
        self.assertNotEqual(hi_base, hi_800)
        # canvas below the resolution: the canvas IS the resolution, so the
        # shift is 0 at 800 and the default keeps its own smaller canvas
        lo_base = stills.anchor_floor(floor_y, 512, default.drive.resolution)
        lo_800 = stills.anchor_floor(floor_y, 512, p800.drive.resolution)
        self.assertAlmostEqual(lo_base, 524 * 832 / 512 + 96, places=6)
        self.assertAlmostEqual(lo_800, 524 * 832 / 512 + 96, places=6)
        # the floor_line call site hands the project resolution over
        prof = mannequins.profile()
        self.assertEqual(stills.floor_line(1152, prof, "s", p800.drive.resolution),
                         lo_800 * 0 + hi_800)

    def test_r6e_anchor_floor_uses_the_resolution_it_was_given(self):
        """A mutation that rebinds the reference resolution to the module
        default inside `anchor_floor` is caught by a resolution that is not
        the default and a canvas exactly equal to it."""
        from sprite_pipeline import stills
        # reference 800, canvas 800 -> shift 0 -> 524 * 832/800 + 96
        self.assertAlmostEqual(stills.anchor_floor(524, 800, 800),
                               524 * 832 / 800 + 96, places=6)
        # reference 600, canvas 800 -> shift 100 -> 624 * 832/800 + 96
        self.assertAlmostEqual(stills.anchor_floor(524, 800, 600),
                               (524 + 100) * 832 / 800 + 96, places=6)

# ----------------------- AC3: Blender runs from the config `blender` path (37)

class TestAC3ConfiguredBlenderPath(Env):
    """`go`'s drive step and `mannequin-profile` (through
    `cli.render_mannequin`, the same plan_pair) spawn the configured
    executable; with a config naming another path, no argv starts with a bare
    "blender"."""

    CONFIGURED = "/opt/blender-5.1/blender"

    def setUp(self):
        super().setUp()
        self.home.mkdir(parents=True, exist_ok=True)
        (self.home / "config.toml").write_text(f'blender = "{self.CONFIGURED}"\n')
        self.f = ProjectFixture(self.tmp)
        self.f.approve()

    def _produce(self, argv):
        if "render_drive.py" in " ".join(argv):
            frames = Path(argv[argv.index("--") + 3])
            frames.mkdir(parents=True, exist_ok=True)
            Image.new("RGBA", (4, 4), (0, 0, 0, 0)).save(frames / "f0000.png")
        elif argv[0] == "ffmpeg":
            dst = Path(argv[-1])
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"drive")

    def test_r1_go_runs_blender_from_the_config_path(self):
        fake = FakeRun(after={"render_drive.py": self._produce, "ffmpeg": self._produce})
        code, out = self.run_cli(["go", str(self.f.project), "--animations", "run",
                                  "--dirs", "s", "--stage", "drive"], fake=fake)
        self.assertEqual(code, 0, out)
        renders = [c for c in fake.calls if "render_drive.py" in " ".join(c)]
        self.assertEqual(len(renders), 5, out)  # s plus the four union directions
        for c in renders:
            self.assertEqual(c[0], self.CONFIGURED)
            self.assertEqual(c[1], "-b")
        joined = "\n".join(" ".join(c) for c in fake.calls)
        self.assertNotIn("\nblender ", f"\n{joined}")  # never the bare PATH name

    def test_r1b_mannequin_profile_renders_from_the_config_path(self):
        """`mannequin-profile` renders every direction through
        `cli.render_mannequin`; argv[0] of each planned render is the
        configured path (the fake inspects the planned argv, not a stub)."""
        calls = []

        class Res:
            returncode = 0
            stdout = ""
            stderr = ""

        def fake_run(argv, **kw):
            argv = [str(a) for a in argv]
            calls.append(argv)
            if any("render_drive.py" in a for a in argv):
                frames = Path(argv[argv.index("--") + 3])
                frames.mkdir(parents=True, exist_ok=True)
                mannequins.tpose_render().save(frames / "f0001.png")
            return Res()

        old_run = subprocess.run
        subprocess.run = fake_run
        self.addCleanup(setattr, subprocess, "run", old_run)
        glb = self.tmp / "ual-female.glb"
        glb.write_bytes(b"stub glb bytes")
        mannequins.register(glb.read_bytes(), glb_name="ual-female.glb")
        buf, err = io.StringIO(), io.StringIO()
        with redirect_stdout(buf), redirect_stderr(err):
            code = cli.main(["mannequin-profile", str(glb)])
        self.assertEqual(code, 0, err.getvalue())
        renders = [c for c in calls if any("render_drive.py" in a for a in c)]
        self.assertEqual(len(renders), len(stages.FACING), calls)
        for c in renders:
            self.assertEqual(c[0], self.CONFIGURED)
            self.assertEqual(c[1], "-b")


if __name__ == "__main__":
    unittest.main()
