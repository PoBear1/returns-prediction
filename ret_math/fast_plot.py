import os, time, weakref, imgui_bundle
# native window via glfw; imgui_bundle ships its own GLFW, so point pyGLFW at it to avoid loading two copies.
# has to happen before fastplotlib (and with it glfw) is imported
os.environ.setdefault("RENDERCANVAS_BACKEND", "glfw")
os.environ.setdefault("PYGLFW_LIBRARY", os.path.join(os.path.dirname(imgui_bundle.__file__), "libglfw.3.dylib"))

import numpy as np
import pandas as pd
import polars as pl
import fastplotlib as fpl
import pygfx
import wgpu
from pygfx.renderers.wgpu import register_wgpu_render_function, BaseShader, Binding
from fastplotlib.ui import ImguiWindow
from imgui_bundle import imgui
from cmap import Colormap

class XYZoomController(pygfx.PanZoomController):
	# scroll / right-drag zoom both axes as usual, hold shift to zoom only x, option (alt) to zoom only y
	_default_controls = {
		**pygfx.PanZoomController._default_controls,
		"shift+wheel": ("zoom_x_to_point", "push", -0.001),
		"alt+wheel": ("zoom_y_to_point", "push", -0.001),
		"shift+mouse2": ("zoom", "drag", (0.005, 0)),
		"alt+mouse2": ("zoom", "drag", (0, -0.005)),
	}

	def _update_zoom_x_to_point(self, delta, *, screen_pos, rect):
		self._zoom_axes_to_point(2 ** delta, 1, screen_pos, rect)

	def _update_zoom_y_to_point(self, delta, *, screen_pos, rect):
		self._zoom_axes_to_point(1, 2 ** delta, screen_pos, rect)

	def _zoom_axes_to_point(self, fx, fy, screen_pos, rect):
		# pygfx's zoom_to_point, but with separate x and y factors
		self._set_camera_state(self._zoom(fx, fy, self._get_camera_state()))
		pan_delta = self._get_panning_to_compensate_zoom(np.array([fx, fy]), screen_pos, rect)
		vecx, vecy = self._get_camera_vecs(rect)
		self._update_pan(pan_delta, vecx = vecx, vecy = vecy)

def _pixel_buffer(n: int) -> pygfx.Buffer:
	return pygfx.Buffer(nbytes = 4 * n, nitems = n, format = "u4")

class _ScatterMaterial(pygfx.Material):
	uniform_type = dict(pygfx.Material.uniform_type, size = "f4")

	def __init__(self, size: float):
		super().__init__(alpha_mode = "solid")
		self.uniform_buffer.data["size"] = size  # dot diameter in logical pixels
		self.uniform_buffer.update_full()

class _ScatterCloud(pygfx.WorldObject):
	"""
	All the scatter series of one plot_scatter() tab, drawn without a vertex per point:
	pygfx's own points draw each one as two triangles, which makes 10M of them ~15x slower than a line through 10M points.
	Instead, every frame a compute pass marks each pixel a point falls on with the last series that has a point there,
	then one pass over the viewport colours every pixel within a dot's radius of a marked one.
	"""

	def __init__(self, series: list[np.ndarray], colors: list[tuple], size: float, renderer: pygfx.WgpuRenderer):
		counts = np.array([len(points) for points in series], np.uint32)
		# per series: where its points start, how many there are, whether it's shown
		info = np.zeros((len(series), 4), np.uint32)
		info[1:, 0] = np.cumsum(counts)[:-1]
		info[:, 1] = counts
		info[:, 2] = 1
		super().__init__(
			pygfx.Geometry(
				# plus a point that's never drawn, so the buffer isn't empty if no row had both values
				points = pygfx.Buffer(np.concatenate([*series, np.full((1, 2), np.nan, np.float32)])),
				series = pygfx.Buffer(info),
				colors = pygfx.Buffer(np.array(colors, np.float32)),
				pixels = _pixel_buffer(1),  # resized to the canvas in _update_object()
			),
			_ScatterMaterial(size),
		)
		self.max_count = max(1, int(counts.max(initial = 0)))
		self.series = [_ScatterSeries(self, i) for i in range(len(series))]
		self._bounds = [(points.min(axis = 0), points.max(axis = 0)) if len(points) else None for points in series]
		self._renderer = renderer

	def _update_object(self):
		# called right before every draw: one u32 per pixel of the viewport, which is never bigger than the canvas
		super()._update_object()
		width, height = self._renderer.physical_size
		if width * height > self.geometry.pixels.nitems:
			self.geometry.pixels = _pixel_buffer(width * height)

	def get_bounding_box(self) -> np.ndarray | None:
		# of the shown series only, what auto_scale() fits the view to
		bounds = [bound for bound, (_, _, shown, _) in zip(self._bounds, self.geometry.series.data) if shown and bound is not None]
		if not bounds:
			return None
		low = np.min([low for low, _ in bounds], axis = 0)
		high = np.max([high for _, high in bounds], axis = 0)
		return np.array([[low[0], low[1], 0], [high[0], high[1], 0]], float)

class _ScatterSeries:
	# one y column of a _ScatterCloud, which the legend shows / hides like a graphic
	def __init__(self, cloud: _ScatterCloud, index: int):
		self._cloud = cloud
		self._index = index

	@property
	def visible(self) -> bool:
		return bool(self._cloud.geometry.series.data[self._index, 2])

	@visible.setter
	def visible(self, value: bool):
		series = self._cloud.geometry.series
		series.data[self._index, 2] = value
		series.update_full()
		# while none of its series are shown (e.g. while another tab is) the cloud isn't drawn at all
		self._cloud.visible = bool(series.data[:, 2].any())

_SCATTER_COMMON_WGSL = """
{$ include 'pygfx.std.wgsl' $}

// per pixel of the viewport: 1 + the index of the last series with a point on it, 0 if none has
@group(0) @binding(6) var<storage, {{ pixels_access }}> s_pixels: array<{{ pixels_type }}>;

fn to_ndc(position: vec2<f32>) -> vec4<f32> {
	let ndc = u_stdinfo.projection_transform * u_stdinfo.cam_transform * u_wobject.world_transform * vec4<f32>(position, 0.0, 1.0);
	return ndc / ndc.w;
}

fn to_pixel(ndc: vec2<f32>) -> vec2<f32> {
	return (ndc * vec2<f32>(0.5, -0.5) + 0.5) * u_stdinfo.physical_size;
}
"""

class _ScatterShader(BaseShader):
	def __init__(self, wobject: _ScatterCloud):
		super().__init__(wobject)
		if self.type == "compute":
			self["fragment_output_code"] = ""  # pygfx.std.wgsl expects it, only render passes have one
			self["pixels_access"] = "read_write"
			self["pixels_type"] = "atomic<u32>"
		else:
			self["pixels_access"] = "read"
			self["pixels_type"] = "u32"

	def get_bindings(self, wobject: _ScatterCloud, shared, scene) -> dict:
		geometry = wobject.geometry
		visibility = wgpu.ShaderStage.COMPUTE if self.type == "compute" else wgpu.ShaderStage.VERTEX | wgpu.ShaderStage.FRAGMENT
		bindings = {
			0: Binding("u_stdinfo", "buffer/uniform", shared.uniform_buffer, visibility),
			1: Binding("u_wobject", "buffer/uniform", wobject.uniform_buffer, visibility),
			2: Binding("u_material", "buffer/uniform", wobject.material.uniform_buffer, visibility),
			3: Binding("s_points", "buffer/read_only_storage", geometry.points, visibility),
			4: Binding("s_series", "buffer/read_only_storage", geometry.series, visibility),
			5: Binding("s_colors", "buffer/read_only_storage", geometry.colors, visibility),
		}
		self.define_bindings(0, bindings)
		# declared in _SCATTER_COMMON_WGSL instead, pygfx can't declare atomics
		pixels_type = "buffer/storage" if self.type == "compute" else "buffer/read_only_storage"
		bindings[6] = Binding("s_pixels", pixels_type, geometry.pixels, visibility)
		return {0: bindings}

	def get_pipeline_info(self, wobject: _ScatterCloud, shared) -> dict:
		return {}

class _ScatterClearShader(_ScatterShader):
	type = "compute"

	def get_render_info(self, wobject: _ScatterCloud, shared) -> dict:
		return {"indices": (1024, 1, 1)}

	def get_code(self) -> str:
		return _SCATTER_COMMON_WGSL + """
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
	let n = u32(u_stdinfo.physical_size.x) * u32(u_stdinfo.physical_size.y);
	for (var i = id.x; i < n; i += groups.x * 256u) {
		atomicStore(&s_pixels[i], 0u);
	}
}
"""

class _ScatterMarkShader(_ScatterShader):
	type = "compute"

	def get_render_info(self, wobject: _ScatterCloud, shared) -> dict:
		# a row of workgroups per series, each thread loops over points if a series has more than 65535 * 256
		return {"indices": (min(65535, -(-wobject.max_count // 256)), wobject.geometry.series.nitems, 1)}

	def get_code(self) -> str:
		return _SCATTER_COMMON_WGSL + """
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
	let series = s_series[id.y];
	if (series.z == 0u) {
		return;
	}
	let size = u_stdinfo.physical_size;
	let value = id.y + 1u;
	for (var i = id.x; i < series.y; i += groups.x * 256u) {
		let pixel = to_pixel(to_ndc(s_points[series.x + i]).xy);
		// also false for nan / inf
		if (pixel.x >= 0.0 && pixel.y >= 0.0 && pixel.x < size.x && pixel.y < size.y) {
			let j = u32(pixel.y) * u32(size.x) + u32(pixel.x);
			// most points land on a pixel that's already marked, reading first saves most of the atomic writes
			if (atomicLoad(&s_pixels[j]) < value) {
				atomicMax(&s_pixels[j], value);
			}
		}
	}
}
"""

class _ScatterDrawShader(_ScatterShader):
	type = "render"

	def get_pipeline_info(self, wobject: _ScatterCloud, shared) -> dict:
		return {"primitive_topology": wgpu.PrimitiveTopology.triangle_strip, "cull_mode": wgpu.CullMode.none}

	def get_render_info(self, wobject: _ScatterCloud, shared) -> dict:
		return {"indices": (4, 1)}

	def get_code(self) -> str:
		return _SCATTER_COMMON_WGSL + """
struct VertexInput {
	@builtin(vertex_index) index : u32,
};

@vertex
fn vs_main(in: VertexInput) -> Varyings {
	// covers the viewport, at the depth of the z = 0 plane that the points are on
	var corners = array<vec2<f32>, 4>(vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, 1.0));
	let corner = corners[i32(in.index)];
	var varyings: Varyings;
	varyings.position = vec4<f32>(corner, to_ndc(vec2<f32>(0.0, 0.0)).z, 1.0);
	varyings.ndc = vec2<f32>(corner);
	return varyings;
}

@fragment
fn fs_main(varyings: Varyings) -> FragmentOutput {
	let pixel = vec2<i32>(floor(to_pixel(varyings.ndc)));
	let size = vec2<i32>(u_stdinfo.physical_size);
	let radius = 0.5 * u_material.size * u_stdinfo.physical_size.x / u_stdinfo.logical_size.x;
	let reach = i32(ceil(radius - 0.5));
	// the last series with a point within a dot's radius of this pixel
	var value = 0u;
	for (var dy = -reach; dy <= reach; dy++) {
		for (var dx = -reach; dx <= reach; dx++) {
			let other = pixel + vec2<i32>(dx, dy);
			if (f32(dx * dx + dy * dy) <= radius * radius && all(other >= vec2<i32>(0)) && all(other < size)) {
				value = max(value, s_pixels[other.y * size.x + other.x]);
			}
		}
	}
	if (value == 0u) {
		discard;
	}
	var out: FragmentOutput;
	out.color = vec4<f32>(srgb2physical(s_colors[value - 1u].rgb), 1.0);
	return out;
}
"""

@register_wgpu_render_function(_ScatterCloud, _ScatterMaterial)
def _scatter_cloud_shaders(wobject: _ScatterCloud) -> list[_ScatterShader]:
	# run in this order every frame
	return [_ScatterClearShader(wobject), _ScatterMarkShader(wobject), _ScatterDrawShader(wobject)]

class _Tab:
	def __init__(self, title: str, lines: list, labels: list[str], cloud: _ScatterCloud = None):
		self.title = title
		self.lines = lines  # (graphic, rgba) per column
		self.cloud = cloud  # a scatter tab's points, the legend shows a dot for them, a line otherwise
		# legend labels are kept here, not as the graphics' names: those must be unique across all tabs, which share a subplot
		self.labels = labels
		# kept while another tab is shown: which lines the legend shows, and where the tab was zoomed / panned to
		self.shown = [True] * len(lines)
		self.camera_state = None
		# wide enough for the longest name (imgui can't measure text before the first frame), ~9px per character
		self.legend_size = max(90, 50 + 9 * max((len(label) for label in labels), default = 0))

_windows = weakref.WeakSet()  # every PlotWindow, for cmd+q to close all of them

class PlotWindow:
	"""
	One native window that shows every plot() / plot_scatter() given this window as a tab.
	All the tabs share one GPU canvas, a tab's lines are only drawn while it's selected.
	cmd+w closes the tab being shown (and the window along with its last tab), cmd+q closes every plot window.
	Plotting into a window after closing it opens a new, empty one.
	"""

	def __init__(self, size: tuple[int, int] = (1600, 900)):
		self.size = size
		self._figure = None
		self._tabs = []
		_windows.add(self)

	def __repr__(self) -> str:
		return f"PlotWindow({[tab.title for tab in self._tabs]})"

	def close(self):
		if self._figure is not None and not self._figure.canvas.get_closed():
			self._figure.canvas.close()

	def _open(self) -> fpl.Figure:
		if self._figure is None or self._figure.canvas.get_closed():
			self._figure = fpl.Figure(size = self.size, controllers = XYZoomController())
			self._tabs = []
			self._active = None  # the tab being shown
			self._select = None  # a tab added by plot(), until the tab bar has selected it too
			# imgui's own double-click detection counts frames, not seconds, and frames are only drawn on input,
			# so two slow clicks can look like a double-click to it; time the clicks ourselves instead
			self._last_click = {"line": None, "time": 0.0}
			self._legend = ImguiWindow(update_call = self._draw_legend)
			self._figure.add_imgui_window(ImguiWindow(update_call = self._draw_tabs), location = "top", size = 36)
			self._figure.add_imgui_window(self._legend, location = "right", size = 90, title = "symbol")
			# ahead of imgui's key handler (order -99), which swallows keys while one of its windows has focus
			self._figure.canvas.add_event_handler(self._on_key, "key_down", order = -100)
			self._shown = False
		return self._figure

	def _on_key(self, event):
		if "Meta" not in event["modifiers"]:  # Meta is cmd on a Mac
			return
		if event["key"].lower() == "w":
			if self._active is not None:
				self._close(self._active)
			if not self._tabs:
				self.close()
		elif event["key"].lower() == "q":
			# usually never gets here: GLFW's app menu owns cmd+q, and it cancels the quit and closes every GLFW window
			# instead, which is the same thing; this is for when that menu isn't there
			for window in list(_windows):
				window.close()

	def _add_tab(self, tab: _Tab):
		self._tabs.append(tab)
		self._switch_to(tab)
		self._select = tab
		if not self._shown:
			self._figure.show(maintain_aspect = False)
			self._shown = True

	def _switch_to(self, tab: _Tab):
		subplot = self._figure[0, 0]
		# finish any zoom / pan that is still animating, else it keeps going on the camera of the next tab
		damping, subplot.controller.damping = subplot.controller.damping, 0
		subplot.controller.tick()
		subplot.controller.damping = damping
		if self._active is not None:
			self._active.shown = [graphic.visible for graphic, _ in self._active.lines]
			self._active.camera_state = subplot.camera.get_state()
		for other in self._tabs:
			for (graphic, _), shown in zip(other.lines, other.shown):
				graphic.visible = other is tab and shown
		subplot.title = tab.title
		self._legend.size = tab.legend_size
		if tab.camera_state is None:
			subplot.auto_scale(maintain_aspect = False)
		else:
			subplot.camera.set_state(tab.camera_state)
		self._active = tab

	def _close(self, tab: _Tab):
		subplot = self._figure[0, 0]
		if tab.cloud is not None:
			# not a fastplotlib graphic; its GPU memory is freed with it, once nothing refers to it
			subplot._fpl_graphics_scene.remove(tab.cloud)
		else:
			for graphic, _ in tab.lines:
				subplot.delete_graphic(graphic)  # frees its GPU memory
		self._tabs.remove(tab)
		if tab is self._active:
			# the tab bar selects a neighbouring tab on the next frame, _draw_tabs switches to it then
			self._active = None
			subplot.title = ""

	def _draw_tabs(self):
		if not imgui.begin_tab_bar("tabs"):
			return
		for tab in list(self._tabs):
			flags = imgui.TabItemFlags_.set_selected if tab is self._select else 0
			selected, keep = imgui.begin_tab_item(f"{tab.title}###{id(tab)}", True, flags)
			if selected:
				if tab is self._select:
					self._select = None
				elif self._select is None and tab is not self._active:
					self._switch_to(tab)
				imgui.end_tab_item()
			if not keep:
				self._close(tab)
		imgui.end_tab_bar()

	def _draw_legend(self):
		# like plotly's legend: click an entry to hide / show its line, double-click to show only that line,
		# double-click it again while it's the only one shown to bring all of them back
		if self._active is None:
			return
		lines = self._active.lines
		last_click = self._last_click
		draw_list = imgui.get_window_draw_list()
		height = imgui.get_text_line_height()
		for i, (line, (r, g, b, _)) in enumerate(lines):
			pos = imgui.get_cursor_screen_pos()
			if imgui.selectable(f"##legend{i}", False, 0, imgui.ImVec2(0, height))[0]:
				now = time.perf_counter()
				if last_click["line"] is line and now - last_click["time"] < 0.3:
					# the first click of the double-click already toggled this line, so only look at the others
					others_shown = any(other.visible for other, _ in lines if other is not line)
					for other, _ in lines:
						other.visible = other is line or not others_shown
					last_click["line"] = None
				else:
					line.visible = not line.visible
					last_click.update(line = line, time = now)
			alpha = 1.0 if line.visible else 0.3
			color = imgui.color_convert_float4_to_u32(imgui.ImVec4(r, g, b, alpha))
			if self._active.cloud is not None:
				draw_list.add_circle_filled(imgui.ImVec2(pos.x + 8, pos.y + height / 2), 4, color)
			else:
				draw_list.add_line(imgui.ImVec2(pos.x, pos.y + height / 2), imgui.ImVec2(pos.x + 16, pos.y + height / 2), color, 2)
			draw_list.add_text(imgui.ImVec2(pos.x + 22, pos.y), imgui.get_color_u32(imgui.Col_.text, alpha), self._active.labels[i])

def plot(data: pd.DataFrame, columns: list[str], title: str, legend_names: dict[str, str] = None, window: PlotWindow = None) -> PlotWindow:
	"""
	Plot `columns` of `data` against its index as a new tab of `window`, or of a new window if it's None.
	Returns the window, pass it to the next plot() to add another tab to it.
	"""
	if window is None:
		window = PlotWindow()
	subplot = window._open()[0, 0]
	x = data.index.to_numpy(np.float32)
	lines = []
	for symbol, color in zip(columns, Colormap("tab20").iter_colors(len(columns))):
		line = subplot.add_line(np.column_stack([x, data[symbol].to_numpy(np.float32)]), colors = color.hex, thin = True)
		lines.append((line, color.rgba))
	labels = [legend_names[symbol] if legend_names is not None else symbol for symbol in columns]
	window._add_tab(_Tab(title, lines, labels))
	return window

def plot_scatter(data: pd.DataFrame, x: str, y: str | list[str], title: str, legend_names: dict[str, str] = None, window: PlotWindow = None) -> PlotWindow:
	"""
	Scatter plot each `y` column of `data` against its `x` column as a new tab of `window`, or of a new window if it's None.
	Returns the window, pass it to the next plot() / plot_scatter() to add another tab to it.
	"""
	if isinstance(y, str):
		y = [y]
	if window is None:
		window = PlotWindow()
	figure = window._open()
	x_values = data[x].to_numpy(np.float32)
	series = []
	for column in y:
		y_values = data[column].to_numpy(np.float32)
		# leave out rows where either value is missing
		present = np.isfinite(x_values) & np.isfinite(y_values)
		series.append(np.column_stack([x_values[present], y_values[present]]))
	colors = [color.rgba for color in Colormap("tab20").iter_colors(len(y))]
	cloud = _ScatterCloud(series, colors, size = 3, renderer = figure.renderer)
	# where fastplotlib looks for what to fit the view to (add_graphic() only takes its own graphics)
	figure[0, 0]._fpl_graphics_scene.add(cloud)
	labels = [legend_names[column] if legend_names is not None else column for column in y]
	window._add_tab(_Tab(title, list(zip(cloud.series, colors)), labels, cloud = cloud))
	return window
