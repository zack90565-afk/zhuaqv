"""MuJoCo 仿真视频录制工具。

输入:
- 仿真渲染帧、相机配置、输出路径和视频参数。

输出:
- 可回放的 AVI 视频文件，以及供外环调用的录制器接口。
"""

from __future__ import annotations

import io
import struct
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image


VIDEO_CAMERA_PRESETS = {
    "left_arm_closeup": {
        "type": "free",
        "lookat": (0.0, 0.30, 0.28),
        "distance": 1.00,
        "azimuth": 145.0,
        "elevation": -42.0,
    },
}


def resolve_camera_spec(camera):
    """解析相机配置。

    输入:
    - 相机名称、编号或预设描述。

    输出:
    - 可用于 MuJoCo 渲染的相机规格。
    """

    if isinstance(camera, str) and camera in VIDEO_CAMERA_PRESETS:
        return dict(VIDEO_CAMERA_PRESETS[camera])
    return camera


class MjpegAviWriter:
    """简单的 MJPEG AVI 写入器。

    输入:
    - RGB 帧、输出路径和视频尺寸信息。

    输出:
    - 按 AVI 容器格式写出的 MJPEG 视频文件。
    """


    def __init__(self, output_path, width, height, fps, jpeg_quality=90):
        self.output_path = Path(output_path).resolve()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.jpeg_quality = int(jpeg_quality)
        if self.width <= 0 or self.height <= 0:
            raise ValueError("AVI width and height must be positive.")
        if self.fps <= 0.0:
            raise ValueError("AVI fps must be positive.")

        self._file = self.output_path.open("wb")
        self._index_entries = []
        self._frame_count = 0
        self._max_chunk_size = 0
        self._closed = False

        self._riff_size_offset = 4
        self._write_fourcc(b"RIFF")
        self._write_u32(0)
        self._write_fourcc(b"AVI ")

        self._hdrl_list_size_offset = self._begin_list(b"hdrl")
        self._avih_size_offset = self._begin_chunk(b"avih")
        self._file.write(b"\x00" * 56)
        self._end_chunk(self._avih_size_offset)

        self._strl_list_size_offset = self._begin_list(b"strl")
        self._strh_size_offset = self._begin_chunk(b"strh")
        self._file.write(b"\x00" * 56)
        self._end_chunk(self._strh_size_offset)

        self._strf_size_offset = self._begin_chunk(b"strf")
        self._file.write(b"\x00" * 40)
        self._end_chunk(self._strf_size_offset)
        self._end_list(self._strl_list_size_offset)
        self._end_list(self._hdrl_list_size_offset)

        self._movi_list_size_offset = self._begin_list(b"movi")
        self._movi_data_start = self._file.tell()

    @property
    def frame_count(self):
        return self._frame_count

    @property
    def duration_seconds(self):
        if self.fps <= 0.0:
            return 0.0
        return float(self._frame_count) / self.fps

    def add_frame(self, rgb_frame):
        if self._closed:
            raise RuntimeError("Cannot append frames after AVI writer is closed.")

        frame = np.asarray(rgb_frame, dtype=np.uint8)
        if frame.shape != (self.height, self.width, 3):
            raise ValueError(
                f"Expected frame shape {(self.height, self.width, 3)}, got {frame.shape}."
            )

        with io.BytesIO() as buffer:
            Image.fromarray(frame, mode="RGB").save(
                buffer,
                format="JPEG",
                quality=self.jpeg_quality,
                optimize=False,
            )
            jpeg_bytes = buffer.getvalue()

        chunk_offset = self._file.tell() - self._movi_data_start
        self._write_fourcc(b"00dc")
        self._write_u32(len(jpeg_bytes))
        self._file.write(jpeg_bytes)
        if len(jpeg_bytes) % 2 == 1:
            self._file.write(b"\x00")

        self._index_entries.append((b"00dc", 0x10, int(chunk_offset), len(jpeg_bytes)))
        self._frame_count += 1
        self._max_chunk_size = max(self._max_chunk_size, len(jpeg_bytes))

    def close(self):
        if self._closed:
            return

        idx1_payload = bytearray()
        for chunk_id, flags, offset, size in self._index_entries:
            idx1_payload += chunk_id
            idx1_payload += struct.pack("<III", flags, offset, size)
        self._write_fourcc(b"idx1")
        self._write_u32(len(idx1_payload))
        self._file.write(idx1_payload)
        if len(idx1_payload) % 2 == 1:
            self._file.write(b"\x00")

        file_end = self._file.tell()
        self._patch_header(file_end)
        self._file.close()
        self._closed = True

    def _patch_header(self, file_end):
        microsec_per_frame = int(round(1_000_000.0 / self.fps))
        max_bytes_per_sec = int(round(self._max_chunk_size * self.fps))
        suggested_buffer_size = int(max(self._max_chunk_size, self.width * self.height * 3))

        avih_payload = struct.pack(
            "<IIIIIIIIII4I",
            microsec_per_frame,
            max_bytes_per_sec,
            0,
            0x10,
            self._frame_count,
            0,
            1,
            suggested_buffer_size,
            self.width,
            self.height,
            0,
            0,
            0,
            0,
        )
        self._patch_chunk_payload(self._avih_size_offset, avih_payload)

        strh_payload = struct.pack(
            "<4s4sIHHIIIIIIIIhhhh",
            b"vids",
            b"MJPG",
            0,
            0,
            0,
            0,
            1,
            int(round(self.fps)),
            0,
            self._frame_count,
            suggested_buffer_size,
            0xFFFFFFFF,
            0,
            0,
            0,
            self.width,
            self.height,
        )
        self._patch_chunk_payload(self._strh_size_offset, strh_payload)

        strf_payload = struct.pack(
            "<IIIHH4sIIIii",
            40,
            self.width,
            self.height,
            1,
            24,
            b"MJPG",
            self.width * self.height * 3,
            0,
            0,
            0,
            0,
        )
        self._patch_chunk_payload(self._strf_size_offset, strf_payload)

        self._patch_u32(self._movi_list_size_offset, file_end - (self._movi_list_size_offset + 4))
        self._patch_u32(self._riff_size_offset, file_end - 8)

    def _write_fourcc(self, value):
        if len(value) != 4:
            raise ValueError("FOURCC must be exactly 4 bytes.")
        self._file.write(value)

    def _write_u32(self, value):
        self._file.write(struct.pack("<I", int(value)))

    def _begin_chunk(self, fourcc):
        self._write_fourcc(fourcc)
        size_offset = self._file.tell()
        self._write_u32(0)
        return size_offset

    def _end_chunk(self, size_offset):
        current_pos = self._file.tell()
        chunk_size = current_pos - (size_offset + 4)
        self._patch_u32(size_offset, chunk_size)
        if chunk_size % 2 == 1:
            self._file.write(b"\x00")

    def _begin_list(self, list_type):
        self._write_fourcc(b"LIST")
        size_offset = self._file.tell()
        self._write_u32(0)
        self._write_fourcc(list_type)
        return size_offset

    def _end_list(self, size_offset):
        current_pos = self._file.tell()
        list_size = current_pos - (size_offset + 4)
        self._patch_u32(size_offset, list_size)
        if list_size % 2 == 1:
            self._file.write(b"\x00")

    def _patch_u32(self, offset, value):
        current_pos = self._file.tell()
        self._file.seek(offset)
        self._write_u32(value)
        self._file.seek(current_pos)

    def _patch_chunk_payload(self, size_offset, payload):
        current_pos = self._file.tell()
        self._file.seek(size_offset + 4)
        self._file.write(payload)
        self._file.seek(current_pos)


class SimulationVideoRecorder:
    """仿真视频录制器。

    输入:
    - MuJoCo 渲染器、相机配置和输出视频参数。

    输出:
    - 可在外环主流程中调用的逐帧录制接口。
    """


    def __init__(
        self,
        model,
        data,
        output_path,
        width=1280,
        height=720,
        fps=30.0,
        camera="front_camera",
        jpeg_quality=90,
    ):
        self.model = model
        self.data = data
        self.output_path = Path(output_path).resolve()
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.camera = resolve_camera_spec(camera)
        self._frame_interval = 1.0 / self.fps
        self._next_frame_time = 0.0
        self._closed = False

        self._gl_context = None
        self._scene = None
        self._camera = None
        self._option = None
        self._mjr_context = None

        if hasattr(mujoco, "Renderer"):
            self._backend = "renderer"
            self._renderer = mujoco.Renderer(model, width=self.width, height=self.height)
        else:
            self._backend = "legacy"
            self._renderer = None
            self._gl_context = mujoco.GLContext(self.width, self.height)
            self._gl_context.make_current()
            try:
                model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), self.width)
                model.vis.global_.offheight = max(int(model.vis.global_.offheight), self.height)
            except AttributeError:
                pass
            self._scene = mujoco.MjvScene(model, maxgeom=10000)
            self._camera = mujoco.MjvCamera()
            self._option = mujoco.MjvOption()
            self._mjr_context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self._mjr_context)
            self._configure_legacy_camera(model)

        self._writer = MjpegAviWriter(
            output_path=self.output_path,
            width=self.width,
            height=self.height,
            fps=self.fps,
            jpeg_quality=jpeg_quality,
        )

    @property
    def frame_count(self):
        return self._writer.frame_count

    @property
    def duration_seconds(self):
        return self._writer.duration_seconds

    def capture(self, force=False):
        if self._closed:
            return

        sim_time = float(self.data.time)
        if not force and sim_time + 1e-9 < self._next_frame_time:
            return

        frame = self._render_frame()

        if force and sim_time + 1e-9 < self._next_frame_time:
            self._writer.add_frame(frame)
            self._next_frame_time += self._frame_interval
            return

        while sim_time + 1e-9 >= self._next_frame_time:
            self._writer.add_frame(frame)
            self._next_frame_time += self._frame_interval

    def close(self):
        if self._closed:
            return
        self._writer.close()
        if self._renderer is not None:
            self._renderer.close()
        if self._mjr_context is not None:
            self._mjr_context.free()
        if self._gl_context is not None:
            self._gl_context.free()
        self._closed = True

    def _render_frame(self):
        if self._backend == "renderer":
            self._renderer.update_scene(self.data, camera=self._build_renderer_camera())
            return self._renderer.render()

        viewport = mujoco.MjrRect(0, 0, self.width, self.height)
        mujoco.mjv_updateScene(
            self.model,
            self.data,
            self._option,
            None,
            self._camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            self._scene,
        )
        mujoco.mjr_render(viewport, self._scene, self._mjr_context)
        rgb = np.empty((self.height, self.width, 3), dtype=np.uint8)
        depth = np.empty((self.height, self.width), dtype=np.float32)
        mujoco.mjr_readPixels(rgb, depth, viewport, self._mjr_context)
        return np.flipud(rgb)

    def _build_renderer_camera(self):
        if not isinstance(self.camera, dict):
            return self.camera

        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = np.asarray(self.camera["lookat"], dtype=np.float64)
        camera.distance = float(self.camera["distance"])
        camera.azimuth = float(self.camera["azimuth"])
        camera.elevation = float(self.camera["elevation"])
        return camera

    def _configure_legacy_camera(self, model):
        if isinstance(self.camera, dict):
            self._camera.type = mujoco.mjtCamera.mjCAMERA_FREE
            self._camera.lookat[:] = np.asarray(self.camera["lookat"], dtype=np.float64)
            self._camera.distance = float(self.camera["distance"])
            self._camera.azimuth = float(self.camera["azimuth"])
            self._camera.elevation = float(self.camera["elevation"])
            self._camera.fixedcamid = -1
            return

        if isinstance(self.camera, str):
            camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, self.camera)
        else:
            camera_id = int(self.camera)
        if camera_id < 0:
            raise ValueError(f"MuJoCo camera '{self.camera}' does not exist.")
        self._camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self._camera.fixedcamid = camera_id
