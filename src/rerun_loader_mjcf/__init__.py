"""Log compiled MuJoCo models and world-space body poses to Rerun."""

import argparse
import dataclasses
import pathlib
import time
from typing import Literal, Self, get_args

import mujoco
import numpy as np
import numpy.typing as npt
import rerun as rr

ColorSpace = Literal["srgb", "linear"]


@dataclasses.dataclass(frozen=True)
class MJCFLogPaths:
    """Entity paths for one robot. The prefix may contain multiple path parts."""

    root: str

    def _path(self, group: str) -> str:
        base = self.root.rstrip("/")
        return f"{base}/{group}" if base else group

    @property
    def visual_root(self) -> str:
        return self._path("visual_geometries")

    @property
    def collision_root(self) -> str:
        return self._path("collision_geometries")

    @property
    def bodies_root(self) -> str:
        return self._path("bodies")

    def body_path(self, body_name: str) -> str:
        return f"{self.bodies_root}/{rr.escape_entity_path_part(body_name)}"

    def body_frame(self, body_name: str) -> str:
        """Use the full path so two robots can have identically named bodies."""
        return f"tf#/{self.body_path(body_name).lstrip('/')}"


def quat_wxyz_to_xyzw(
    quat: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Convert scalar-first MuJoCo quaternions to Rerun's scalar-last order."""
    return quat[..., [1, 2, 3, 0]]


def _srgb(rgb: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """IEC 61966-2-1 transfer function. Alpha stays linear."""
    rgb = rgb.clip(0, 1)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)


class MJCFLogger:
    """Log geometry once, then update body poses or visual colors independently.

    color_space controls MJCF material and geom RGB. The default "srgb" passes
    values through as in the original loader. "linear" converts linear RGB to
    sRGB for Rerun. Neither changes alpha, textures, or set_body_color inputs.
    """

    def __init__(
        self,
        model_or_path: str | pathlib.Path | mujoco.MjModel,
        entity_path_prefix: str = "",
        opacity: float | None = None,
        log_collision: bool = False,
        *,
        color_space: ColorSpace = "srgb",
    ) -> None:
        if color_space not in get_args(ColorSpace):
            raise ValueError(f"Expected 'srgb' or 'linear', got {color_space!r}")
        self.color_space = color_space
        self.model = model = (
            model_or_path
            if isinstance(model_or_path, mujoco.MjModel)
            else mujoco.MjModel.from_xml_path(str(model_or_path))
        )
        self.opacity = opacity
        self.log_collision = log_collision
        self.paths = MJCFLogPaths(entity_path_prefix)
        self._body_paths: list[str] = []
        self._visuals: list[list[tuple[str, int]]] = []
        self._geometries: list[tuple[str, int, str]] = []
        for body_id in range(model.nbody):
            name = model.body(body_id).name or f"body_{body_id}"
            self._body_paths.append(self.paths.body_path(name))
            frame = self.paths.body_frame(name)
            visual, collision = [], []
            start = model.body_geomadr[body_id]
            for i in range(start, start + model.body_geomnum[body_id]):
                geom_name = model.geom(i).name or f"geom_{i}"
                suffix = f"{rr.escape_entity_path_part(name)}/{rr.escape_entity_path_part(geom_name)}"
                # why: Menagerie group 3 includes proxies with contact disabled.
                if (
                    model.geom_contype[i]
                    or model.geom_conaffinity[i]
                    or model.geom_group[i] == 3
                ):
                    collision.append((suffix, i))
                else:
                    visual.append((suffix, i))
            paths = [
                (f"{self.paths.visual_root}/{suffix}", i)
                for suffix, i in visual or collision
            ]
            self._visuals.append(paths)
            self._geometries.extend((path, i, frame) for path, i in paths)
            if log_collision:
                self._geometries.extend(
                    (f"{self.paths.collision_root}/{suffix}", i, frame)
                    for suffix, i in collision
                )

    def log_model(self, recording: rr.RecordingStream | None = None) -> None:
        """Log static shapes and local poses, then colors and the reference pose at the current time."""
        for path, i, frame in self._geometries:
            geom = self.model.geom(i)
            rr.log(
                path,
                rr.CoordinateFrame(frame),
                rr.InstancePoses3D(
                    translations=geom.pos, quaternions=quat_wxyz_to_xyzw(geom.quat)
                ),
                self._shape(i),
                static=True,
                recording=recording,
            )
            self._log_color(path, i, self._color(i), recording)

        data = mujoco.MjData(self.model)
        mujoco.mj_kinematics(self.model, data)
        self.log_data(data, recording)

    def log_data(
        self, data: mujoco.MjData, recording: rr.RecordingStream | None = None
    ) -> None:
        """Log world poses at the active time. Update MuJoCo kinematics before calling."""
        orientations = quat_wxyz_to_xyzw(data.xquat)
        for path, pos, quat in zip(
            self._body_paths, data.xpos, orientations, strict=True
        ):
            rr.log(
                path,
                rr.Transform3D(translation=pos, quaternion=quat),
                recording=recording,
            )

    def log_geom(
        self, entity_path: str, geom, recording: rr.RecordingStream | None = None
    ) -> None:
        """Log a compiled model.geom(i) in local coordinates, without a body transform."""
        rr.log(entity_path, self._shape(geom.id), static=True, recording=recording)
        self._log_color(entity_path, geom.id, self._color(geom.id), recording)

    def set_body_color(
        self,
        body_id: int,
        rgba: list[float],
        recording: rr.RecordingStream | None = None,
    ) -> None:
        """Set visual colors or mesh tints with sRGB and linear alpha in [0, 1]."""
        color = np.asarray(rgba, dtype=np.float32)
        for path, i in self._visuals[body_id]:
            self._log_color(path, i, color, recording)

    def reset_body_color(
        self,
        body_id: int,
        opacity: float | None = None,
        recording: rr.RecordingStream | None = None,
    ) -> None:
        """Restore each geom's original color and the logger's opacity unless overridden."""
        for path, i in self._visuals[body_id]:
            self._log_color(path, i, self._color(i, opacity), recording)

    def _color(self, i: int, opacity: float | None = None) -> npt.NDArray[np.float32]:
        color = self._material_color(i)
        match self.model.geom_type[i]:
            case mujoco.mjtGeom.mjGEOM_MESH | mujoco.mjtGeom.mjGEOM_BOX:
                color[:3] = (
                    1  # why: Rerun multiplies this tint by the baked vertex RGB.
                )
        alpha = self.opacity if opacity is None else opacity
        if alpha is not None:
            color[3] = alpha
        return color

    def _material_color(self, i: int) -> npt.NDArray[np.float32]:
        rgba = self.model.geom_rgba[i]
        mat = self.model.geom_matid[i]
        # why: MuJoCo's setMaterial treats the default geom RGBA as unset.
        if mat >= 0 and np.array_equal(rgba, [0.5, 0.5, 0.5, 1.0]):
            rgba = self.model.mat_rgba[mat]
        color = rgba.copy()
        if self.color_space == "linear":
            color[:3] = _srgb(rgba[:3])
        return color

    def _log_color(
        self,
        path: str,
        i: int,
        color: npt.NDArray[np.float32],
        recording: rr.RecordingStream | None,
    ) -> None:
        match self.model.geom_type[i]:
            case mujoco.mjtGeom.mjGEOM_SPHERE | mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                update = rr.Ellipsoids3D.from_fields(colors=color)
            case mujoco.mjtGeom.mjGEOM_CAPSULE:
                update = rr.Capsules3D.from_fields(colors=color)
            case mujoco.mjtGeom.mjGEOM_CYLINDER:
                update = rr.Cylinders3D.from_fields(colors=color)
            case _:
                update = rr.Mesh3D.from_fields(albedo_factor=color)
        rr.log(path, update, recording=recording)

    def _texture_id(self, i: int) -> int:
        mat = self.model.geom_matid[i]
        if mat < 0:
            return -1
        for role in (
            mujoco.mjtTextureRole.mjTEXROLE_RGB,
            mujoco.mjtTextureRole.mjTEXROLE_RGBA,
        ):
            tex = self.model.mat_texid[mat, role]
            if tex >= 0 and self.model.tex_type[tex] == mujoco.mjtTexture.mjTEXTURE_2D:
                return int(tex)
        return -1

    def _shape(self, i: int) -> rr.AsComponents:
        model = self.model
        size = model.geom_size[i]
        radius, half_length, _ = size
        solid = rr.components.FillMode.Solid
        match model.geom_type[i]:
            case mujoco.mjtGeom.mjGEOM_SPHERE:
                return rr.Ellipsoids3D(half_sizes=[radius] * 3, fill_mode=solid)
            case mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                return rr.Ellipsoids3D(half_sizes=size, fill_mode=solid)
            case mujoco.mjtGeom.mjGEOM_CAPSULE:
                return rr.Capsules3D(
                    lengths=2 * half_length,
                    radii=radius,
                    translations=[0, 0, -half_length],
                    fill_mode=solid,
                )
            case mujoco.mjtGeom.mjGEOM_CYLINDER:
                return rr.Cylinders3D(
                    lengths=2 * half_length, radii=radius, fill_mode=solid
                )
            case mujoco.mjtGeom.mjGEOM_MESH:
                return self._mesh(i)
            case mujoco.mjtGeom.mjGEOM_PLANE | mujoco.mjtGeom.mjGEOM_BOX:
                return self._planar_mesh(i)
            case _:
                raise NotImplementedError(
                    f"{mujoco.mjtGeom(model.geom_type[i]).name} on geom {model.geom(i).name!r}"
                )

    def _vertex_colors(self, i: int, count: int) -> npt.NDArray[np.uint8]:
        rgb = np.rint(255 * self._material_color(i)[:3]).astype(np.uint8)
        return np.broadcast_to(rgb, (count, 3))

    def _mesh(self, i: int) -> rr.Mesh3D:
        model = self.model
        mesh_id = model.geom_dataid[i]
        mesh = model.mesh(mesh_id)
        start = mesh.faceadr.item()
        faces = slice(start, start + mesh.facenum.item())
        # why: MuJoCo indexes normals and UVs independently at each triangle corner.
        vertices = model.mesh_face[faces].ravel()
        normals = model.mesh_facenormal[faces].ravel()
        tex = self._texture_id(i)
        texture = uvs = None
        if tex >= 0 and mesh.texcoordadr.item() >= 0:
            coords = model.mesh_facetexcoord[faces].ravel()
            uvs = model.mesh_texcoord[
                mesh.texcoordadr.item() + coords
            ] * self._uv_scale(i)
            texture = self._texture(tex)
        return rr.Mesh3D(
            vertex_positions=model.mesh_vert[mesh.vertadr.item() + vertices],
            vertex_normals=model.mesh_normal[model.mesh_normaladr[mesh_id] + normals],
            vertex_colors=self._vertex_colors(i, len(vertices)),
            vertex_texcoords=uvs,
            albedo_texture=texture,
        )

    def _texture(self, tex: int) -> npt.NDArray[np.uint8]:
        model = self.model
        if model.tex_adr[tex] < 0:
            pixels, space = mujoco.mj_loadTexture(model, tex)
        else:
            pixels, space = model.tex(tex).data, model.tex_colorspace[tex]
        if pixels.shape[-1] < 3:
            pixels = np.repeat(pixels[..., :1], 3, axis=-1)
        if space == mujoco.mjtColorSpace.mjCOLORSPACE_LINEAR:
            pixels = pixels.copy()
            pixels[..., :3] = np.rint(255 * _srgb(pixels[..., :3] / 255))
        return pixels

    def _uv_scale(self, i: int) -> npt.NDArray[np.float32]:
        mat = self.model.geom_matid[i]
        repeat = self.model.mat_texrepeat[mat]
        scale = np.where(repeat > 0, repeat, 1)
        if self.model.mat_texuniform[mat]:
            size = self.model.geom_size[i, :2]
            scale = scale * np.where(size > 0, size, 1)
        return scale

    def _planar_mesh(self, i: int) -> rr.Mesh3D:
        model = self.model
        size = model.geom_size[i]
        tex = self._texture_id(i)
        if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_PLANE:
            x, y = np.where(size[:2] > 0, size[:2], model.stat.extent)
            vertices = np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]])
            faces = [[0, 1, 2], [0, 2, 3]]
            if tex < 0:
                return rr.Mesh3D(vertex_positions=vertices, triangle_indices=faces)
            finite = size[:2] > 0
            unit = np.array([[0, 1], [1, 1], [1, 0], [0, 0]])
            uvs = np.where(finite, unit, vertices[:, :2] * [0.5, -0.5])
            uvs *= self._uv_scale(i)
            if not finite.all():
                # why: MuJoCo's settexture shifts both axes if either is infinite.
                uvs -= 0.5
            colors = normals = None
        else:
            # why: MuJoCo's makeBuiltin preserves UV axes across opposite faces.
            corners = (
                np.array(
                    [
                        [-1, -1, -1],
                        [1, -1, -1],
                        [1, 1, -1],
                        [-1, 1, -1],
                        [-1, -1, 1],
                        [1, -1, 1],
                        [1, 1, 1],
                        [-1, 1, 1],
                    ]
                )
                * size
            )
            quads = [
                [4, 5, 6, 7],
                [3, 2, 1, 0],
                [1, 2, 6, 5],
                [4, 7, 3, 0],
                [0, 1, 5, 4],
                [7, 6, 2, 3],
            ]
            vertices = corners[np.ravel(quads)]
            faces = [
                tri
                for j in range(0, len(vertices), 4)
                for tri in ([j, j + 1, j + 2], [j, j + 2, j + 3])
            ]
            colors = self._vertex_colors(i, len(vertices))
            normals = np.repeat(
                [[0, 0, 1], [0, 0, -1], [1, 0, 0], [-1, 0, 0], [0, -1, 0], [0, 1, 0]],
                4,
                axis=0,
            )
            uvs = None
            if tex >= 0:
                pair = np.array(
                    [[0, 1], [1, 1], [1, 0], [0, 0], [0, 0], [1, 0], [1, 1], [0, 1]]
                )
                uvs = np.tile(pair, (3, 1)) * self._uv_scale(i)
        return rr.Mesh3D(
            vertex_positions=vertices,
            triangle_indices=faces,
            vertex_colors=colors,
            vertex_normals=normals,
            vertex_texcoords=uvs,
            albedo_texture=self._texture(tex) if tex >= 0 else None,
        )


class MJCFRecorder:
    """Snapshot body poses and send one transform column batch per body on flush."""

    def __init__(
        self,
        logger: MJCFLogger,
        timeline_name: str = "sim_time",
        recording: rr.RecordingStream | None = None,
    ) -> None:
        self.logger = logger
        self.timeline_name = timeline_name
        self.recording = recording
        self._clock: str | None = None
        self._times: list[int | float] = []
        self._positions: list[npt.NDArray[np.float64]] = []
        self._quaternions: list[npt.NDArray[np.float64]] = []

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.flush()

    def record(
        self,
        data: mujoco.MjData,
        *,
        sequence: int | None = None,
        duration: float | None = None,
        timestamp: float | None = None,
    ) -> None:
        """Use one clock per timeline. By default record data.time as seconds."""
        if sum(t is not None for t in (sequence, duration, timestamp)) > 1:
            raise ValueError("Pass only one of sequence, duration or timestamp")
        if sequence is not None:
            clock, value = "sequence", sequence
        elif timestamp is not None:
            clock, value = "timestamp", timestamp
        else:
            clock, value = "duration", data.time if duration is None else duration
        if self._clock is not None and clock != self._clock:
            raise ValueError(
                f"Timeline {self.timeline_name!r} already uses {self._clock}"
            )
        self._clock = clock
        self._times.append(value)
        self._positions.append(data.xpos.copy())
        self._quaternions.append(quat_wxyz_to_xyzw(data.xquat))

    def flush(self) -> None:
        """Send the buffered poses without changing the stream's active time."""
        if not self._times:
            return
        match self._clock:
            case "sequence":
                index = rr.TimeColumn(
                    self.timeline_name, sequence=np.asarray(self._times)
                )
            case "timestamp":
                index = rr.TimeColumn(self.timeline_name, timestamp=self._times)
            case _:
                index = rr.TimeColumn(self.timeline_name, duration=self._times)
        positions = np.stack(self._positions, axis=1)
        orientations = np.stack(self._quaternions, axis=1)
        for path, pos, quat in zip(
            self.logger._body_paths, positions, orientations, strict=True
        ):
            rr.send_columns(
                path,
                indexes=[index],
                columns=rr.Transform3D.columns(translation=pos, quaternion=quat),
                recording=self.recording,
            )
        self._times.clear()
        self._positions.clear()
        self._quaternions.clear()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="View or simulate a compiled MuJoCo model in Rerun."
    )
    parser.add_argument("filepath", type=pathlib.Path)
    parser.add_argument("--application-id")
    parser.add_argument("--recording-id")
    parser.add_argument(
        "--color-space",
        choices=get_args(ColorSpace),
        default="srgb",
        help="Interpret material and geom RGB as sRGB (default) or linear RGB.",
    )
    parser.add_argument(
        "--simulate", action="store_true", help="run a real-time simulation"
    )
    args = parser.parse_args()
    path = args.filepath
    if not path.is_file() or path.suffix.lower() not in (".xml", ".mjcf"):
        raise SystemExit(rr.EXTERNAL_IMPORTER_INCOMPATIBLE_EXIT_CODE)

    logger = MJCFLogger(path, color_space=args.color_space)
    stream = rr.RecordingStream(
        args.application_id or str(path), recording_id=args.recording_id
    )
    stream.spawn()
    stream.set_time("sim_time", duration=0.0)
    logger.log_model(recording=stream)
    if not args.simulate:
        stream.disconnect()
        return

    data = mujoco.MjData(logger.model)
    start = time.monotonic()
    last_log_time = 0.0
    while True:
        mujoco.mj_step(logger.model, data)
        if data.time - last_log_time >= 1 / 30:
            # why: mj_step advances qpos after evaluating xpos and xquat.
            mujoco.mj_kinematics(logger.model, data)
            stream.set_time("sim_time", duration=data.time)
            logger.log_data(data, recording=stream)
            last_log_time = data.time
        time.sleep(max(0.0, data.time - (time.monotonic() - start)))


if __name__ == "__main__":
    main()
