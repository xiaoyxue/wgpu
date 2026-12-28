//! Tests of [`wgpu::RenderBundle`] and related.

use wgpu_test::valid;

/// A render bundle that binds a uniform buffer and a sampled texture through two
/// bind groups, in turn at each draw. Before them, it sets a group of another
/// buffer, which it replaces before any draw.
struct Bundle {
    device: wgpu::Device,
    queue: wgpu::Queue,
    buffer: wgpu::Buffer,
    replaced: wgpu::Buffer,
    texture: wgpu::Texture,
    target: wgpu::TextureView,
    bundle: wgpu::RenderBundle,
}

impl Bundle {
    const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

    fn new() -> Self {
        let (device, queue) = wgpu::Device::noop(&wgpu::DeviceDescriptor::default());
        let uniform = |label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 16,
                usage: wgpu::BufferUsages::UNIFORM,
                mapped_at_creation: false,
            })
        };
        let buffer = uniform("uniform");
        let replaced = uniform("replaced");
        let texture_descriptor = |label, usage| wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::FORMAT,
            usage,
            view_formats: &[],
        };
        let texture = device.create_texture(&texture_descriptor(
            "sampled",
            wgpu::TextureUsages::TEXTURE_BINDING,
        ));
        let target = device
            .create_texture(&texture_descriptor(
                "target",
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ))
            .create_view(&wgpu::TextureViewDescriptor::default());

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(
                "
                @group(0) @binding(0) var<uniform> position: vec4<f32>;
                @group(0) @binding(1) var sampled: texture_2d<f32>;
                @vertex
                fn vs_main() -> @builtin(position) vec4<f32> {
                    return position;
                }
                @fragment
                fn fs_main() -> @location(0) vec4<f32> {
                    return textureLoad(sampled, vec2<i32>(0), 0);
                }
                "
                .into(),
            ),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(Self::FORMAT.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = |buffer: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                ],
            })
        };
        let bind_groups = [bind_group(&buffer), bind_group(&buffer)];
        let replaced_group = bind_group(&replaced);

        let mut encoder =
            device.create_render_bundle_encoder(&wgpu::RenderBundleEncoderDescriptor {
                label: None,
                color_formats: &[Some(Self::FORMAT)],
                depth_stencil: None,
                sample_count: 1,
                multiview: None,
            });
        encoder.set_pipeline(&pipeline);
        encoder.set_bind_group(0, &replaced_group, &[]);
        for bind_group in bind_groups.iter().cycle().take(4) {
            encoder.set_bind_group(0, bind_group, &[]);
            encoder.draw(0..1, 0..1);
        }
        let bundle = encoder.finish(&wgpu::RenderBundleDescriptor::default());

        Self {
            device,
            queue,
            buffer,
            replaced,
            texture,
            target,
            bundle,
        }
    }

    /// Executes the bundle twice in a render pass and submits it.
    fn execute(&self) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations::default(),
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            })
            .execute_bundles([&self.bundle, &self.bundle]);
        self.queue.submit([encoder.finish()]);
    }
}

/// Asserts that executing `bundle` fails at its `execute_bundle` command, which
/// then encodes none of the bundle's commands. A destroyed resource's error is
/// reported at submission either way: this checks that it comes from the bundle's
/// execution, not from the submission's own check of the command buffer.
fn assert_destroyed_at_execution(bundle: &Bundle, resource: &str) {
    let scope = bundle
        .device
        .push_error_scope(wgpu::ErrorFilter::Validation);
    bundle.execute();
    let error = pollster::block_on(scope.pop())
        .expect("expected a validation error")
        .to_string();
    let (_, cause) = error
        .split_once("In a execute_bundle command")
        .unwrap_or_else(|| panic!("not reported at execution:\n{error}"));
    assert!(
        cause.contains(&format!("{resource} has been destroyed")),
        "{error}"
    );
}

#[test]
fn render_bundle_with_live_resources_executes() {
    let bundle = Bundle::new();
    valid(&bundle.device, || bundle.execute());
}

/// A destroyed resource's bind groups keep their raw groups until a later device
/// poll, so executing a bundle must check the resources themselves.
#[test]
fn render_bundle_with_destroyed_buffer_fails() {
    let bundle = Bundle::new();
    bundle.buffer.destroy();
    assert_destroyed_at_execution(&bundle, "Buffer with 'uniform' label");
}

#[test]
fn render_bundle_with_destroyed_texture_fails() {
    let bundle = Bundle::new();
    bundle.texture.destroy();
    assert_destroyed_at_execution(&bundle, "Texture with 'sampled' label");
}

/// A replaced group is never bound, but its resources are the bundle's, which
/// executing it checks as a whole.
#[test]
fn render_bundle_with_destroyed_replaced_buffer_fails() {
    let bundle = Bundle::new();
    bundle.replaced.destroy();
    assert_destroyed_at_execution(&bundle, "Buffer with 'replaced' label");
}
