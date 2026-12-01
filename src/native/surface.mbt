///|
using @wgpu {
  type Device,
  type Instance,
  type Texture,
  type TextureFormat,
  type TextureUsage,
  type WgpuError,
}

///|
#external
pub type Surface

///|
#external
pub type NativeWindow

///|
#derive(Show, Eq)
pub struct SurfaceConfiguration {
  format : TextureFormat
  width : Int32
  height : Int32
  usage : TextureUsage
  label : String?
}

///|
pub fn surface_configuration_default(
  format : TextureFormat,
  width : Int32,
  height : Int32,
) -> SurfaceConfiguration {
  {
    format,
    width,
    height,
    usage: @wgpu.texture_usage_render_attachment,
    label: None,
  }
}

///|
pub fn create_surface_from_window(
  _instance : Instance,
  _window : NativeWindow,
) -> Result[Surface, WgpuError] {
  Err(@wgpu.error_not_implemented())
}

///|
pub fn configure_surface(
  _surface : Surface,
  _device : Device,
  _config : SurfaceConfiguration,
) -> Result[Unit, WgpuError] {
  Err(@wgpu.error_not_implemented())
}

///|
pub fn get_current_texture(_surface : Surface) -> Result[Texture, WgpuError] {
  Err(@wgpu.error_not_implemented())
}

///|
pub fn present(_surface : Surface) -> Result[Unit, WgpuError] {
  Err(@wgpu.error_not_implemented())
}
