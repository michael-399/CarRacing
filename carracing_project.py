"""CarRacing environment, video playback, agent interface and checked ONNX export."""
from __future__ import annotations
from abc import ABC, abstractmethod
from collections import deque
import copy
from dataclasses import dataclass
from functools import lru_cache, partial
import gzip
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
from inspect import getattr_static
import json
import math
import numbers
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from types import FunctionType
from typing import ClassVar
from urllib.request import Request, urlopen
import zipfile

import gymnasium as gym
from gymnasium.envs.box2d.car_racing import CarRacing, FrictionDetector, TRACK_WIDTH, ZOOM
import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from PIL import Image

MAX_FRAMES = 64
ACTION_REPEAT = 4
MAX_PARAMETERS = 2_000_000
MAX_MODEL_BYTES = 10 * 1024 * 1024
MAX_PACKAGE_BYTES = 12 * 1024 * 1024
PACKAGE_FORMAT = 'carracing-submission-v3'
PACKAGE_FILES = {'manifest.json', 'model.onnx', 'validation.json'}
PACKAGE_SCHEMAS = {
    'carracing-submission-v1': PACKAGE_FILES | {'training_reward.py'},
    'carracing-submission-v2': PACKAGE_FILES,
    PACKAGE_FORMAT: PACKAGE_FILES,
}


# BEGIN shared curve signs
CAMERA_ZOOM_OUT = 1.3

# Give this renderer its own camera scale while sharing Gymnasium's rendering code.
_render_with_project_zoom = FunctionType(
    CarRacing._render.__code__,
    {**CarRacing._render.__globals__, "ZOOM": ZOOM / CAMERA_ZOOM_OUT},
)


def _track_arc_positions(track):
    centers = np.array([tile[2:4] for tile in track])
    lengths = np.linalg.norm(np.roll(centers, -1, axis=0) - centers, axis=1)
    return np.concatenate(([0.0], np.cumsum(lengths)))


def turn_sign_placements(track, curb_tiles):
    """Return (sign tile, bend tile, left/right) for each signed approach."""
    heading = np.array([tile[1] for tile in track])
    delta = (np.roll(heading, -1) - heading + np.pi) % (2 * np.pi) - np.pi
    count = len(track)
    bends = []
    for index, change in enumerate(delta):
        direction = np.sign(change)
        if abs(change) < 0.045 or delta[index - 1] * direction >= 0.045:
            continue
        angle = 0.0
        has_curb = False
        for offset in range(count):
            tile = (index + offset) % count
            turn = delta[tile]
            if turn * direction < 0.045:
                break
            angle += abs(turn)
            has_curb |= (tile + 1) % count in curb_tiles
        if angle >= 0.35:
            bends.append((index, has_curb))

    arc = _track_arc_positions(track)
    placements = []
    for position, (bend, has_curb) in enumerate(bends):
        if not has_curb:
            continue
        sign = (bend - 8) % count
        advance = (arc[bend] - arc[sign]) % arc[-1]
        next_bend, _ = bends[(position + 1) % len(bends)]
        gap = (arc[next_bend] - arc[bend]) % arc[-1] if len(bends) > 1 else arc[-1]
        approach = delta.take(range(bend - 9, bend), mode="wrap")
        if gap + 1e-8 >= 2 * advance and np.abs(approach).sum() <= 0.24:
            placements.append((sign, bend, "left" if delta[bend] > 0 else "right"))
    return placements


_DISTANCE_SIGN_PIXELS = ("111 111", "100 101", "111 101", "001 101", "111 111")


def _distance_sign(track_tile, direction):
    """Draw the 50 marker on the side of the upcoming bend."""
    _, heading, x, y = track_tile
    right = np.array([math.cos(heading), math.sin(heading)])
    forward = np.array([-right[1], right[0]])
    half_width = 3.65
    side = -1 if direction == "left" else 1
    center = np.array([x, y]) + side * (TRACK_WIDTH + half_width + 1.0) * right
    ink = (25, 30, 30)

    def rectangle(left, right_edge, bottom, top, color):
        return ([center + across * right + along * forward for across, along in
                 [(left, bottom), (right_edge, bottom), (right_edge, top), (left, top)]], color)

    polygons = [
        rectangle(-half_width, half_width, -1.65, 1.65, ink),
        rectangle(-half_width + 0.25, half_width - 0.25, -1.4, 1.4, (255, 206, 47)),
    ]
    for row, pattern in enumerate(_DISTANCE_SIGN_PIXELS):
        for column, pixel in enumerate(pattern):
            if pixel == "1":
                left = (column - 3.5) * 0.88
                top = 1.25 - row * 0.5
                polygons.append(rectangle(left, left + 0.88, top - 0.5, top, ink))
    return center, polygons


class RoadContactDetector(FrictionDetector):
    """Track tire contacts for friction. The environment credits tiles after the step."""

    def _contact(self, contact, begin):
        first = contact.fixtureA.body.userData
        second = contact.fixtureB.body.userData
        tile, wheel = (first, second) if hasattr(first, "road_friction") else (second, first)
        if not hasattr(tile, "road_friction"):
            return
        tile.color[:] = self.env.road_color
        if hasattr(wheel, "tiles"):
            if begin:
                wheel.tiles.add(tile)
            else:
                wheel.tiles.discard(tile)


class SignedCarRacing(CarRacing):
    """CarRacing with curve warnings and rewards for forward progress."""

    signs_in_observations = True

    def _create_track(self):
        if not super()._create_track():
            return False
        listener = RoadContactDetector(self, self.lap_complete_percent)
        self.world.contactListener_bug_workaround = listener
        self.world.contactListener = listener

        # Gymnasium adds each optional red/white curb immediately after its road tile.
        curb_tiles = set()
        tile = -1
        for _, color in self.road_poly:
            if isinstance(color, tuple):
                curb_tiles.add(tile)
            else:
                tile += 1
        self.turn_signs = turn_sign_placements(self.track, curb_tiles)
        self._sign_polygons = [
            _distance_sign(self.track[sign], direction) for sign, _, direction in self.turn_signs
        ]
        self._start_line_center, self._start_line_cells = self._start_line_polygons()
        return True

    def step(self, action):
        x, y = self.car.hull.position
        image, reward, terminated, truncated, info = super().step(action)
        if action is None or (terminated and not info.get("lap_finished")):
            return image, reward, terminated, truncated, info

        next_x, next_y = self.car.hull.position
        dx, dy = next_x - x, next_y - y
        visited = []
        for tile in {tile for wheel in self.car.wheels for tile in wheel.tiles}:
            if tile.road_visited:
                continue
            heading = self.track[tile.idx][1]
            forward_distance = -math.sin(heading) * dx + math.cos(heading) * dy
            if forward_distance > 1e-4:
                tile.road_visited = True
                visited.append(tile)

        if visited:
            bonus = 1000.0 * len(visited) / len(self.track)
            reward += bonus
            self.reward += bonus
            self.prev_reward = self.reward
            self.tile_visited_count += len(visited)
            coverage = self.tile_visited_count / len(self.track)
            if coverage > self.lap_complete_percent and any(tile.idx == 0 for tile in visited):
                self.new_lap = True
            if self.new_lap or self.tile_visited_count == len(self.track):
                terminated = True
                info["lap_finished"] = True
        return image, reward, terminated, truncated, info

    def _render_road(self, zoom, translation, angle):
        super()._render_road(zoom, translation, angle)
        if not self.signs_in_observations and not getattr(self, "_spectator_markings", False):
            return
        position = np.array(self.car.hull.position)
        view_radius_squared = (max(self.surf.get_size()) / zoom) ** 2
        start_offset = self._start_line_center - position
        if start_offset @ start_offset <= view_radius_squared:
            self._draw_start_line(zoom, translation, angle)
        for center, polygons in self._sign_polygons:
            offset = center - position
            if offset @ offset <= view_radius_squared:
                for polygon, color in polygons:
                    self._draw_colored_polygon(self.surf, polygon, color, zoom, translation, angle)

    def _start_line_polygons(self):
        _, heading, x, y = self.track[0]
        center = np.array([x, y])
        normal = np.array([math.cos(heading), math.sin(heading)])
        forward = np.array([-normal[1], normal[0]])
        cell = 2 * TRACK_WIDTH / 10
        polygons = []
        for row in range(2):
            for column in range(10):
                left = -TRACK_WIDTH + column * cell
                back = (row - 1) * cell
                polygon = [center + normal * across + forward * along
                           for across, along in [(left, back), (left + cell, back),
                                                 (left + cell, back + cell), (left, back + cell)]]
                color = (245, 245, 245) if (row + column) % 2 else (20, 20, 20)
                polygons.append((polygon, color))
        return center, polygons

    def _draw_start_line(self, zoom, translation, angle):
        for polygon, color in self._start_line_cells:
            self._draw_colored_polygon(self.surf, polygon, color, zoom, translation, angle)

    def _render(self, mode):
        return _render_with_project_zoom(self, mode)
# END shared curve signs


def _input_shape(frames, batch=1, package_format=PACKAGE_FORMAT):
    if package_format == PACKAGE_FORMAT:
        return [batch, frames, 3, 96, 96]
    return [batch, frames, 64, 64]


class ExportError(ValueError):
    """The agent or submission failed a compatibility check."""


def _check_frame_count(frames, name):
    if type(frames) is not int or not 1 <= frames <= MAX_FRAMES:
        raise ExportError(f'{name} must be a Python integer between 1 and {MAX_FRAMES}.')


class CarRacingAgent(nn.Module, ABC):
    """A model that maps frame stacks to five action scores."""

    NFRAMES: ClassVar[int]

    @abstractmethod
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Map float32 [batch, NFRAMES, 3, 96, 96] RGB pixels to [batch, 5] scores."""

    def check_compatibility(self) -> dict:
        """Check the PyTorch interface on a CPU copy in evaluation mode."""
        reference, frames, parameters = _model_for_validation(self)
        for batch in (1, 2):
            _run_checked(reference, np.zeros(_input_shape(frames, batch), np.float32))
        return {"frames": frames, "parameters": parameters}


@dataclass(frozen=True)
class RewardHistory:
    env_rewards: tuple = ()
    training_rewards: tuple = ()
    actions: tuple = ()


def default_reward(env_reward, action, history):
    return env_reward


def _finite_reward(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)):
        raise ExportError('Reward must return one finite number, not a tensor, array, tuple or boolean.')
    return float(value)


class RewardShaper:
    """Call after an environment step; history contains previous steps only."""
    def __init__(self, reward=default_reward):
        self.reward = reward
        self.reset()

    def reset(self):
        self._env_rewards, self._training_rewards, self._actions = [], [], []

    @property
    def history(self):
        return RewardHistory(tuple(self._env_rewards), tuple(self._training_rewards), tuple(self._actions))

    def __call__(self, env_reward, action):
        if isinstance(action, bool) or not isinstance(action, numbers.Integral) or not 0 <= action <= 4:
            raise ExportError('Action must be an integer from 0 to 4.')
        shaped = _finite_reward(self.reward(float(env_reward), int(action), self.history))
        self._env_rewards.append(float(env_reward))
        self._training_rewards.append(shaped)
        self._actions.append(int(action))
        return shaped


class FrameStack:
    """The same fixed preprocessing as the browser host, with real-frame warmup."""
    def __init__(self, frames=4):
        _check_frame_count(frames, 'frames')
        self.frames=frames
        self.reset()

    def reset(self):
        self.history=deque(maxlen=self.frames)

    def observe(self, rgb):
        rgb=np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.shape != (96,96,3):
            raise ExportError('Expected the original uint8 [96,96,3] CarRacing observation.')
        self.history.append(rgb.transpose(2, 0, 1))
        return np.stack(self.history) if len(self.history)==self.frames else None


class RepeatAction(gym.Wrapper):
    """Run one project decision and return its last simulator observation."""

    def step(self, action):
        reward_sum = 0.0
        for count in range(1, ACTION_REPEAT + 1):
            image, reward, terminated, truncated, info = self.env.step(action)
            reward_sum += reward
            if terminated or truncated:
                break
        return image, reward_sum, terminated, truncated, {**info, "simulator_steps": count}


class CarFrames(gym.Wrapper):
    """Keep the last frames delivered by the decision wrapper."""

    def __init__(self, frames=4, *, render_mode="rgb_array"):
        self.stack = FrameStack(frames)
        environment = SignedCarRacing(continuous=False, render_mode=render_mode)
        super().__init__(RepeatAction(gym.wrappers.TimeLimit(environment, 1_000)))
        self.observation_space = gym.spaces.Box(0, 255, (frames, 3, 96, 96), dtype=np.uint8)

    def reset(self, *, seed=None, options=None):
        image, info = self.env.reset(seed=seed, options=options)
        self.stack.reset()
        state = self.stack.observe(image)
        warmup_reward, warmup_steps = 0.0, 0
        while state is None:
            state, reward, terminated, truncated, step_info = self.step(0)
            warmup_reward += reward
            warmup_steps += step_info["simulator_steps"]
            if terminated or truncated:
                raise RuntimeError("The episode ended during frame warmup.")
        return state, {**info, "warmup_reward": warmup_reward, "warmup_steps": warmup_steps}

    def step(self, action):
        image, reward, terminated, truncated, info = self.env.step(action)
        return self.stack.observe(image), reward, terminated, truncated, info


def show_video(frames, fps=50 / ACTION_REPEAT):
    """Display RGB frames as an MP4 in Jupyter or Colab.

    Each frame is a uint8 array shaped (height, width, 3) or (3, height, width).
    The default plays one frame per CarRacing decision at the simulator's pace.
    """
    from IPython.display import Video, display

    try:
        from imageio_ffmpeg import write_frames
    except ImportError as error:
        raise ImportError("Install the video encoder with %pip install imageio-ffmpeg.") from error

    if not isinstance(fps, numbers.Real) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be a positive finite number.")

    def as_rgb(frame):
        image = np.asarray(frame)
        if image.ndim == 3 and image.shape[-1] != 3 and image.shape[0] == 3:
            image = image.transpose(1, 2, 0)
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError("Each frame must be a non-empty uint8 RGB image.")
        return np.ascontiguousarray(image)

    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        raise ValueError("Provide at least one video frame.")
    first = as_rgb(first)
    height, width = first.shape[:2]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "rollout.mp4"
        writer = write_frames(str(path), (width, height), fps=float(fps), codec="libx264",
                              quality=7, macro_block_size=1,
                              output_params=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart"])
        try:
            writer.send(None)
            writer.send(first)
            for frame in frames:
                image = as_rgb(frame)
                if image.shape != first.shape:
                    raise ValueError("All video frames must have the same size.")
                writer.send(image)
        finally:
            writer.close()
        display(Video(data=path.read_bytes(), embed=True, mimetype="video/mp4"))


@lru_cache(maxsize=2)
def _validation_frames(rgb):
    env = CarFrames(1)
    env.unwrapped.signs_in_observations = rgb
    try:
        first, _ = env.reset(seed=107)
        frames = [first[0]]
        for index in range(MAX_FRAMES - 1):
            action = 3 if index < 10 else 4 if index < 14 else 0
            state, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                raise ExportError('The validation drive ended before collecting its frame samples.')
            frames.append(state[0])
    finally:
        env.close()
    if rgb:
        return np.stack(frames)
    return np.stack([np.asarray(Image.fromarray(frame.transpose(1, 2, 0)).convert('L')
                                .resize((64, 64), Image.Resampling.BOX)) for frame in frames])


def _cases(frames, package_format=PACKAGE_FORMAT):
    shape = _input_shape(frames, package_format=package_format)
    generator = np.random.default_rng(20261201)
    cases = [np.zeros(shape,np.float32),np.full(shape,255,np.float32),np.full(shape,127,np.float32)]
    checker = (np.indices(shape[-2:]).sum(axis=0)%2)*255
    cases.append(np.broadcast_to(checker,shape).astype(np.float32).copy())
    cases.extend(generator.uniform(0,255,shape).astype(np.float32) for _ in range(8))
    pool = _validation_frames(package_format == PACKAGE_FORMAT)
    last_start = len(pool) - frames
    starts = sorted({min(offset, last_start) for offset in (0, 9, 21, 32)})
    cases.extend(pool[start:start + frames][None].astype(np.float32) for start in starts)
    return cases


def _values(output, batch):
    if not isinstance(output, torch.Tensor) or output.dtype != torch.float32 or tuple(output.shape) != (batch, 5):
        raise ExportError(f'model(state) must return one float32 tensor with shape [{batch},5].')
    values = output.detach().cpu().numpy()
    if not np.isfinite(values).all():
        raise ExportError('The model returned NaN or infinity.')
    return values


def _declared_frame_count(model):
    if 'NFRAMES' in vars(model):
        raise ExportError('Declare NFRAMES on the model class, for example NFRAMES = 4.')
    try:
        frames = getattr_static(type(model), 'NFRAMES')
    except AttributeError:
        raise ExportError(
            'Your model class is missing NFRAMES. Declare a class variable in '
            'the class body, for example NFRAMES = 4.'
        ) from None
    _check_frame_count(frames, 'The NFRAMES class constant')
    return frames


def _model_for_validation(model):
    if not isinstance(model, CarRacingAgent):
        raise ExportError('Inherit from CarRacingAgent, declare NFRAMES and implement forward().')
    frames = _declared_frame_count(model)
    try:
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
    except ValueError as error:
        raise ExportError('Initialize lazy layers with an example input before checking the model.') from error
    if parameter_count > MAX_PARAMETERS:
        raise ExportError('The model exceeds the 2,000,000-parameter budget.')
    try:
        reference = copy.deepcopy(model).cpu().float().eval()
        if _declared_frame_count(reference) != frames:
            raise ExportError('NFRAMES must stay constant in training and evaluation.')
    except ExportError:
        raise
    except Exception as error:
        raise ExportError(f'Cannot create a CPU evaluation copy of the model: {error}') from error
    if any(not torch.isfinite(parameter).all() for parameter in reference.parameters()):
        raise ExportError('Model parameters contain NaN or infinity.')
    return reference, frames, parameter_count


def _run_checked(model, state):
    try:
        with torch.inference_mode():
            return _values(model(torch.from_numpy(state)), batch=state.shape[0])
    except ExportError:
        raise
    except Exception as error:
        raise ExportError(f'forward() failed for input {list(state.shape)}: {error}') from error


def _audit_graph(model):
    def tensor_size(tensor):
        if tensor.external_data or tensor.data_location == onnx.TensorProto.EXTERNAL:
            raise ExportError('External weight files are not allowed.')
        return math.prod(tensor.dims)

    def sparse_size(tensor):
        tensor_size(tensor.indices)
        tensor_size(tensor.values)
        return math.prod(tensor.dims)

    def check(graph):
        elements = sum(map(tensor_size,graph.initializer))
        elements += sum(map(sparse_size,graph.sparse_initializer))
        for node in graph.node:
            if node.domain not in ('','ai.onnx'):
                raise ExportError(f'Custom operator domain {node.domain!r} is not allowed.')
            for attribute in node.attribute:
                if attribute.type == onnx.AttributeProto.GRAPH:
                    check(attribute.g)
                elif attribute.type == onnx.AttributeProto.GRAPHS:
                    for child in attribute.graphs:
                        check(child)
                elif attribute.type == onnx.AttributeProto.TENSOR:
                    elements += tensor_size(attribute.t)
                elif attribute.type == onnx.AttributeProto.TENSORS:
                    elements += sum(map(tensor_size,attribute.tensors))
                elif attribute.type == onnx.AttributeProto.SPARSE_TENSOR:
                    elements += sparse_size(attribute.sparse_tensor)
                elif attribute.type == onnx.AttributeProto.SPARSE_TENSORS:
                    elements += sum(map(sparse_size,attribute.sparse_tensors))
        if elements>MAX_PARAMETERS:
            raise ExportError('Serialized model tensors exceed the 2,000,000-element budget.')
    check(model.graph)
    if model.functions or model.training_info:
        raise ExportError('Only a standalone inference graph is allowed.')
    onnx.checker.check_model(model,full_check=True)


def _check_onnx(path, input_shape, cases, expected):
    if path.stat().st_size > MAX_MODEL_BYTES:
        raise ExportError('The ONNX file exceeds 10 MiB.')
    graph = onnx.load(path,load_external_data=False)
    _audit_graph(graph)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    runtime = ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
    if [item.name for item in runtime.get_inputs()] != ['state'] or [item.name for item in runtime.get_outputs()] != ['q_values']:
        raise ExportError('Unexpected ONNX model interface.')
    if runtime.get_inputs()[0].shape != input_shape or runtime.get_inputs()[0].type != 'tensor(float)':
        raise ExportError(f'ONNX input must be float32 with shape {input_shape}.')
    max_error = 0.0
    actual_outputs = []
    for index, state in enumerate(cases):
        actual = runtime.run(None,{'state':state})[0]
        if actual.shape != (1,5) or actual.dtype != np.float32 or not np.isfinite(actual).all():
            raise ExportError('ONNX returned an invalid output.')
        if expected is not None:
            reference = expected[index]
            if not np.allclose(reference,actual,atol=1e-4,rtol=1e-4) or reference.argmax() != actual.argmax():
                raise ExportError(f'ONNX/PyTorch disagreement on test case {index}. Check conditional logic.')
            max_error = max(max_error,float(np.abs(reference-actual).max()))
        actual_outputs.append(actual[0].tolist())
    return actual_outputs,max_error


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self,*args):
        pass


@lru_cache(maxsize=None)
def _runtime_asset(name, size, checksum):
    request = Request(_ORT_BASE_URL + name, headers={'Accept-Encoding': 'gzip'})
    try:
        with urlopen(request, timeout=30) as response:
            if response.headers.get('Content-Encoding') == 'gzip':
                with gzip.GzipFile(fileobj=response) as decoded:
                    data = decoded.read(size + 1)
            else:
                data = response.read(size + 1)
    except (OSError, EOFError) as error:
        raise ExportError(f'Could not download ONNX Runtime Web asset {name}: {error}') from error
    if len(data) != size or hashlib.sha256(data).hexdigest() != checksum:
        raise ExportError(f'The ONNX Runtime Web asset {name} failed its checksum.')
    return data


def _check_browser(directory,manifest,cases,expected):
    if importlib.util.find_spec('playwright') is None:
        raise ExportError('Install Playwright to enable browser validation.')
    runtime = directory / 'ort'
    runtime.mkdir()
    for name, size, checksum in _ORT_FILES:
        (runtime / name).write_bytes(_runtime_asset(name, size, checksum))
    (directory/'browser_agent.js').write_text(_BROWSER_AGENT_JS, encoding='utf-8')
    (directory/'validate.js').write_text(_BROWSER_VALIDATION_JS, encoding='utf-8')
    (directory/'index.html').write_text('<!doctype html><script src="ort/ort.wasm.min.js"></script>'
        '<script src="browser_agent.js"></script><script src="validate.js"></script>')
    (directory/'manifest.json').write_text(json.dumps(manifest))
    (directory/'cases.json').write_text(json.dumps(expected))
    with (directory/'inputs.bin').open('wb') as inputs:
        for state in cases:
            state.tofile(inputs)
    server = ThreadingHTTPServer(('127.0.0.1',0),partial(_QuietHandler,directory=str(directory)))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    try:
        try:
            process=subprocess.run([sys.executable,'-c',_BROWSER_RUNNER,
                f'http://127.0.0.1:{server.server_port}/'],capture_output=True,text=True,
                encoding='utf-8',
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            result=json.loads(process.stdout)
        except (ValueError,OSError) as error:
            raise ExportError('Browser validation could not start. Install Google Chrome or run python -m playwright install chromium.') from error
        if result['status'] != 'passed':
            raise ExportError('JavaScript validation failed: '+result.get('error','unknown error'))
        return result
    finally:
        server.shutdown()
        server.server_close()


def export_agent(model: CarRacingAgent, output):
    """Read the model class's NFRAMES constant and validate before writing."""
    reference_model, frames, parameter_count = _model_for_validation(model)
    target = Path(output).expanduser().resolve()
    if not target.name.endswith('.carracing.zip'):
        raise ExportError('Use a filename ending with .carracing.zip.')
    cases = _cases(frames)
    print(f'Checking model interface on {len(cases)} inputs...')
    _run_checked(reference_model, np.zeros(_input_shape(frames, batch=2), np.float32))
    expected = [_run_checked(reference_model, state) for state in cases]
    if not np.array_equal(expected[0], _run_checked(reference_model, cases[0])):
        raise ExportError('The evaluation model is nondeterministic or modifies its state.')
    with tempfile.TemporaryDirectory(prefix='carracing-export-') as temporary:
        directory = Path(temporary)
        print('Exporting the inference graph...')
        try:
            torch.onnx.export(reference_model,torch.from_numpy(cases[0]),directory/'model.onnx',
                input_names=['state'],output_names=['q_values'],opset_version=18,
                dynamo=True,external_data=False,verbose=False)
            _,max_error = _check_onnx(directory/'model.onnx',_input_shape(frames),cases,expected)
        except ExportError:
            raise
        except Exception as error:
            raise ExportError('ONNX export/check failed. Use exportable PyTorch operations; data-dependent '
                              'Python if statements may need torch.cond. '
                              f'Exporter error: {type(error).__name__}.') from None
        files = {'model.onnx': hashlib.sha256((directory/'model.onnx').read_bytes()).hexdigest()}
        manifest = dict(format=PACKAGE_FORMAT,frames=frames,
            input=dict(name='state',shape=_input_shape(frames),dtype='float32',pixel_range=[0,255]),
            output=dict(name='q_values',shape=[1,5],selection='argmax'),
            preprocessing='96x96 RGB with curve signs; time then channel, oldest to newest',
            observation_stride=ACTION_REPEAT,physics_hz=50,initial_action=0,
            actions=['noop','right','left','gas','brake'],parameters=parameter_count,
            torch=torch.__version__,onnx_opset=18,files=files)
        print('Checking the exported graph in the JavaScript browser runtime...')
        browser_report = _check_browser(directory,manifest,cases,[value[0].tolist() for value in expected])
        validation = dict(status='passed',
            native=dict(cases=len(cases),max_abs_error=max_error),browser=browser_report)
        (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        (directory/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
        archive = directory/'submission.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
            for name in sorted(PACKAGE_FILES):
                bundle.write(directory/name,name)
        if archive.stat().st_size > MAX_PACKAGE_BYTES:
            raise ExportError('The compressed package exceeds 12 MiB.')
        target.parent.mkdir(parents=True,exist_ok=True)
        descriptor,staging_name=tempfile.mkstemp(prefix='.carracing-',suffix='.tmp',dir=target.parent)
        os.close(descriptor)
        staging=Path(staging_name)
        try:
            shutil.copyfile(archive,staging)
            staging.replace(target)
        finally:
            staging.unlink(missing_ok=True)
    print(f'Export passed: {target.name}')
    return target


def verify_package(path, *, browser=True):
    """Recheck the files and inference graph of a received archive."""
    path = Path(path)
    if path.stat().st_size > MAX_PACKAGE_BYTES:
        raise ExportError('Package exceeds 12 MiB.')
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        if len(archive.infolist()) != len(names) or names not in PACKAGE_SCHEMAS.values():
            raise ExportError('Unexpected submission files.')
        for item in archive.infolist():
            limit = MAX_MODEL_BYTES if item.filename=='model.onnx' else 256*1024
            if item.file_size>limit:
                raise ExportError(f'{item.filename} exceeds its size budget.')
        payload = {name:archive.read(name) for name in names}
    manifest = json.loads(payload['manifest.json'])
    package_format = manifest.get('format')
    if PACKAGE_SCHEMAS.get(package_format) != names:
        raise ExportError('The manifest format does not match the submission files.')
    frames = manifest.get('frames')
    _check_frame_count(frames, 'The manifest frame count')
    if manifest.get('actions') != ['noop','right','left','gas','brake']:
        raise ExportError('Wrong action ordering.')
    input_shape = _input_shape(frames, package_format=package_format)
    if manifest.get('input') != dict(name='state',shape=input_shape,dtype='float32',pixel_range=[0,255]):
        raise ExportError('Wrong input contract in manifest.')
    if manifest.get('output') != dict(name='q_values',shape=[1,5],selection='argmax'):
        raise ExportError('Wrong output contract in manifest.')
    if manifest.get('observation_stride') != ACTION_REPEAT or manifest.get('physics_hz') != 50 or manifest.get('initial_action') != 0:
        raise ExportError('The simulator cadence and initial action are fixed.')
    parameters=manifest.get('parameters')
    if isinstance(parameters,bool) or not isinstance(parameters,int) or not 0<=parameters<=MAX_PARAMETERS:
        raise ExportError('Declared parameter budget exceeded.')
    hashes = {name: hashlib.sha256(payload[name]).hexdigest()
              for name in names - {'manifest.json', 'validation.json'}}
    if manifest.get('files') != hashes:
        raise ExportError('The package checksum does not match.')
    with tempfile.TemporaryDirectory(prefix='carracing-verify-') as temporary:
        directory = Path(temporary)
        (directory/'model.onnx').write_bytes(payload['model.onnx'])
        cases = _cases(frames, package_format)
        expected,_ = _check_onnx(directory/'model.onnx',input_shape,cases,None)
        report = _check_browser(directory,manifest,cases,expected) if browser else {'status':'not requested'}
    return dict(manifest=manifest,browser=report)


_ORT_BASE_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'

_ORT_FILES = (

    ('ort.wasm.min.js', 53796,
     'b8a78c408c40da65fdc8ba0846f7b2948e92a4c6d6b23cc8e4165e428ad95443'),

    ('ort-wasm-simd-threaded.wasm', 14848852,
     '4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d'),

    ('ort-wasm-simd-threaded.mjs', 24738,
     '30ed0b5cd1182ede931fea448afb567d4dc705ec957af09f108a2be5f770dac3'),

)

# This class mirrors submission_agent.js in the race page.
_BROWSER_AGENT_JS = r"""// Inference interface for a checked CarRacing submission.
class SubmittedAgent {
  constructor(manifest,session) {
    this.frames=manifest.frames;
    this.rgb=manifest.format==='carracing-submission-v3';
    this.inputShape=manifest.input.shape;
    this.frameSize=this.rgb?3*96*96:64*64;
    this.input=new Float32Array(this.frames*this.frameSize);
    this.session=session;
    this.history=[];
    this.lastAction=0;
  }

  static async create(manifest,modelBytes) {
    if(!['carracing-submission-v1','carracing-submission-v2','carracing-submission-v3'].includes(manifest.format))
      throw new Error('Unsupported package version');
    if(!Number.isInteger(manifest.frames)||manifest.frames<1||manifest.frames>64)
      throw new Error('Frame count must be between 1 and 64');
    const shape=manifest.format==='carracing-submission-v3'?[1,manifest.frames,3,96,96]:[1,manifest.frames,64,64];
    if(manifest.input?.shape?.join(',')!==shape.join(','))
      throw new Error('Wrong model input shape');
    if(modelBytes.byteLength>10*1024*1024) throw new Error('Model exceeds 10 MiB');
    if(manifest.actions?.join(',')!=='noop,right,left,gas,brake'||manifest.observation_stride!==4||manifest.physics_hz!==50)
      throw new Error('The action ordering and simulator cadence are fixed');
    const digest=[...new Uint8Array(await crypto.subtle.digest('SHA-256',modelBytes))]
      .map(value=>value.toString(16).padStart(2,'0')).join('');
    if(digest!==manifest.files['model.onnx']) throw new Error('Model checksum mismatch');
    const session=await ort.InferenceSession.create(modelBytes,{executionProviders:['wasm']});
    const agent=new SubmittedAgent(manifest,session);
    try {
      if(session.inputNames.join(',')!=='state'||session.outputNames.join(',')!=='q_values')
        throw new Error('Wrong model inputs/outputs');
      await agent.predict(agent.input);
      return agent;
    } catch (error) {
      await agent.session.release();
      throw error;
    }
  }
  async predict(values) {
    const result=await this.session.run({state:new ort.Tensor('float32',values,this.inputShape)});
    const output=result.q_values;
    if(output.type!=='float32'||output.dims.join(',')!=='1,5'||!output.data.every(Number.isFinite))
      throw new Error('Expected finite float32 output of shape [1,5]');
    return output.data;
  }
  remember(frame) {
    if(frame.length!==this.frameSize) throw new Error('Wrong observation size');
    this.history.push(new Uint8Array(frame));
    if(this.history.length>this.frames) this.history.shift();
  }
  async observe(frame) {
    this.remember(frame);
    if(this.history.length<this.frames) return {ready:false,action:this.lastAction};
    this.history.forEach((image,index)=>this.input.set(image,index*this.frameSize));
    const q=await this.predict(this.input);
    this.lastAction=q.reduce((best,value,index)=>value>q[best]?index:best,0);
    return {ready:true,action:this.lastAction};
  }
}
"""

_BROWSER_VALIDATION_JS = r"""window.validateExport=async()=>{
  ort.env.wasm.numThreads=1;
  ort.env.wasm.wasmPaths=new URL('ort/',location.href).href;
  const manifest=await fetch('manifest.json').then(response=>response.json());
  const bytes=await fetch('model.onnx').then(response=>response.arrayBuffer());
  const agent=await SubmittedAgent.create(manifest,bytes);
  const cases=await fetch('cases.json').then(response=>response.json());
  const samples=new Float32Array(await fetch('inputs.bin').then(response=>response.arrayBuffer()));
  const size=manifest.frames*agent.frameSize;
  const times=[];
  let maxError=0,matches=0;
  for(let index=0;index<cases.length;index++) {
    const start=performance.now();
    const actual=await agent.predict(samples.subarray(index*size,(index+1)*size));
    times.push(performance.now()-start);
    const expected=cases[index];
    for(let action=0;action<5;action++) {
      const difference=Math.abs(actual[action]-expected[action]);
      maxError=Math.max(maxError,difference);
      if(difference>0.0001+0.0001*Math.abs(expected[action])) throw new Error('Browser/PyTorch output mismatch');
    }
    const argmax=values=>values.reduce((best,value,index)=>value>values[best]?index:best,0);
    if(argmax(actual)!==argmax(expected)) throw new Error('Browser/PyTorch action mismatch');
    matches++;
  }
  times.sort((a,b)=>a-b);
  const p95=times[Math.ceil(times.length*0.95)-1];
  let warmupReady=null;
  for(let index=0;index<manifest.frames;index++) {
    warmupReady=await agent.observe(new Uint8Array(agent.frameSize));
    if(warmupReady.ready!==(index===manifest.frames-1)) throw new Error('Incorrect history warmup');
  }
  return {status:'passed',backend:'onnxruntime-web 1.31.1 / wasm / one thread',
    cases:cases.length,action_matches:matches,max_abs_error:maxError,
    median_ms:times[Math.floor(times.length/2)],p95_ms:p95,warmup_frames:manifest.frames};
};
"""

_BROWSER_RUNNER = r"""import json
import sys
from playwright.sync_api import sync_playwright

try:
    with sync_playwright() as playwright:
        try:
            browser=playwright.chromium.launch(channel='chrome',headless=True,timeout=0)
        except Exception:
            browser=playwright.chromium.launch(headless=True,timeout=0)
        try:
            page=browser.new_page()
            page.goto(sys.argv[1],wait_until='domcontentloaded',timeout=0)
            result=page.evaluate('() => window.validateExport()')
            result['browser']=browser.version
        finally:
            browser.close()
except Exception as error:
    result={'status':'failed','error':str(error)}
print(json.dumps(result),flush=True)
"""
